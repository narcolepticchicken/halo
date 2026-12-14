"""Contract, Order Form, DPA, and `.har` Upload Parser & Precedence Override Analyzer.

Supports `.docx`, `.pdf`, `.md`, `.txt` (and delegates `.har` / `.har.json` network captures):
1. `.docx`: Extracts both visible paragraph/table text and embedded hyperlink target URLs
   from `word/document.xml` + `word/_rels/document.xml.rels` (plus header/footer rels)
   with strict 8 MB upload and uncompressed XML size caps.
2. `.pdf`: Extracts page text and `/Annots` `/URI` link targets across all pages via `pypdf.PdfReader`.
3. `.md` / `.txt`: Clean UTF-8 text normalization and embedded URL extraction.
4. Deterministic, span-backed `override_analysis` evaluating Order-of-Precedence overrides,
   0-day Zero Data Retention, Customer Data + telemetry/feedback no-training scope, and
   subprocessor flow-down liability.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import zipfile

from carveout.schemas import sha256_text
from carveout.trackers import extract_etld_plus_one
from scripts.firecrawl_ingest import (
    EXTERNAL_LEGAL_HOST_SUFFIXES,
    SOCIAL_OR_EXCLUDED_HOSTS,
    is_safe_public_http_url,
)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB hard limit
MAX_DOCX_UNCOMPRESSED_BYTES = 24 * 1024 * 1024
MAX_PDF_PAGES = 80

SUPPORTED_CONTRACT_EXTENSIONS: frozenset[str] = frozenset({".docx", ".pdf", ".md", ".txt"})
SUPPORTED_HAR_EXTENSIONS: frozenset[str] = frozenset({".har", ".json"})

_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_REL_ATTR_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

_GENERIC_NON_VENDOR_DOMAINS: frozenset[str] = frozenset(
    {
        "notion.site",
        "notion.so",
        "safebase.io",
        "vanta.com",
        "drata.com",
        "conveyor.com",
        "github.com",
        "githubusercontent.com",
        "docusign.com",
        "docusign.net",
        "adobe.com",
        "hellosign.com",
        "dropbox.com",
        "google.com",
        "docs.google.com",
        "microsoft.com",
        "sharepoint.com",
        "w3.org",
        "openxmlformats.org",
        "schemas.microsoft.com",
        "purl.org",
        "europa.eu",
        "icann.org",
    }
    | set(SOCIAL_OR_EXCLUDED_HOSTS)
)

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
_MD_INLINE_LINK_RE = re.compile(r"(?<!!)\[([^\]]{1,180})\]\(\s*(https?://[^)\s]+)\s*\)")
_EMAIL_DOMAIN_RE = re.compile(r"\b(?:legal|privacy|security|dpo|contracts|support|notices)@([a-z0-9.-]+\.[a-z]{2,12})\b", re.IGNORECASE)

_PRECEDENCE_OVERRIDE_RE = re.compile(
    r"(?:"
    r"notwithstanding anything to the contrary|"
    r"in the event of (?:a |any )?(?:conflict|inconsistency)[^.\n]{0,140}?(?:this (?:order form|addendum|rider|dpa|agreement)|special terms)[^.\n]{0,90}?(?:govern|control|prevail|supersede)|"
    r"(?:this (?:order form|addendum|rider|dpa|clause)|special terms)[^.\n]{0,100}?(?:supersedes?|prevails? over|controls? over|governs? over|takes? precedence over)[^.\n]{0,120}?(?:online|hyperlinked|url|standard|clickwrap|terms|msa|policy)|"
    r"supersedes?\s+(?:all\s+|any\s+)?(?:online|hyperlinked|clickwrap|url)\s+(?:terms|policies|schedules)"
    r")",
    re.IGNORECASE,
)

_REVERSE_ONLINE_PREVAILS_RE = re.compile(
    r"(?:"
    r"(?:online\s+terms(?:\s+of\s+service)?|standard\s+terms|hyperlinked\s+terms|website\s+terms|privacy\s+policy)"
    r"(?:\s+(?:located\s+)?at\s+\S+)?\s+(?:shall\s+|will\s+|always\s+)?(?:prevail|control|govern|supersede)s?\b(?:\s+and\s+(?:control|prevail|govern)s?)?"
    r"(?:\s+over\s+(?:this|the|any)\s+(?:order\s+form|agreement|dpa|addendum|msa))?|"
    r"notwithstanding\s+this\s+order\s+form,\s+the\s+(?:privacy\s+policy|online\s+terms)\s+(?:prevails?|controls?|governs?)"
    r")",
    re.IGNORECASE,
)

_SCOPED_PRICING_ONLY_PRECEDENCE_RE = re.compile(
    r"\b(?:prevails?|controls?|governs?|supersedes?)\b[^.\n]{0,90}?\b(?:"
    r"for\s+pricing\s+only|"
    r"solely\s+(?:for|with\s+respect\s+to)\s+(?:pricing|fees|payment|invoicing)|"
    r"only\s+with\s+respect\s+to\s+(?:pricing|fees)|"
    r"over\s+the\s+msa\s+for\s+processing\s+of\s+personal\s+data"
    r")\b",
    re.IGNORECASE,
)

_UNILATERAL_URL_MODIFICATION_RE = re.compile(
    r"(?:"
    r"as\s+updated\s+from\s+time\s+to\s+time\s+at\s+(?:vendor|provider|company)(?:'s)?\s+sole\s+discretion|"
    r"(?<!may\snot\s)(?<!shall\snot\s)(?<!must\snot\s)(?<!will\snot\s)(?<!cannot\s)(?<!never\s)(?:modify|amend|update|revise)[^.\n]{0,120}?\b(?:at\s+(?:its|vendor's|provider's)\s+sole\s+discretion|simply\s+by\s+posting|by\s+posting\s+(?:an?\s+)?(?:updated|revised)\s+version)|"
    r"continued\s+use(?:(?!\b(?:not|never|no)\b)[^.\n]){0,55}?\bconstitutes?\s+(?:binding\s+)?acceptance"
    r")",
    re.IGNORECASE,
)

_ZDR_BINDING_RE = re.compile(
    r"(?:"
    r"zero[-\s]+(?:data[-\s]+)?retention|"
    r"(?:shall|will|must)\s+(?:erase|delete)\b[^.;]{0,130}?\b(?:immediately\s+(?:upon|after)|as\s+soon\s+as)\b[^.;]{0,50}?\b(?:response|request|delivery)|"
    r"(?:immediate\s+deletion|deleted\s+immediately)\s+(?:upon|after)\s+(?:each\s+)?(?:response|delivery)|"
    r"\bzdr\b[^.\n]{0,80}?(?:enabled|enforced|applies|binding|0[-\s]*day|volatile)|"
    r"(?:(?<![\d.])0[-\s]*day|zero\s*\(?0\)?\s*days?)\s+(?:volatile\s+)?(?:retention|memory|storage|persistence)|"
    r"retain[a-z\s]{0,30}for\s+zero\s*\(?0\)?\s*days|"
    r"exclusively\s+in\s+(?:0[-\s]*day\s+|zero[-\s]*day\s+)?volatile\s+memory|"
    r"synchronous(?:ly)?\s+delet(?:e|ed|ion)\s+upon\s+(?:http\s+)?response|"
    r"never\s+(?:persist|store|write)[^.\n]{0,80}?(?:disk|non-volatile|persistent|logs)"
    r")",
    re.IGNORECASE,
)

_ZDR_NEGATION_RE = re.compile(
    r"(?:"
    r"(?:does\s+not\s+(?:include|offer|provide|support|apply|guarantee)|excludes?|no|without)\s+zero[-\s]+(?:data[-\s]+)?retention|"
    r"zero[-\s]+(?:data[-\s]+)?retention\s+is\s+(?:not\s+available|unavailable|not\s+offered|available\s+at\s+extra\s+charge|available\s+only\s+upon)"
    r")",
    re.IGNORECASE,
)

_TELEMETRY_SCOPE_RE = re.compile(
    r"\b(?:telemetry|diagnostic(?:s)?|feedback|error\s+payloads?|crash\s+dumps?|usage\s+(?:data|metadata)|derived\s+(?:data|telemetry))\b",
    re.IGNORECASE,
)

_SUBPROCESSOR_FLOWDOWN_RE = re.compile(
    r"(?:"
    r"(?:sub-?processors?|downstream\s+(?:inference\s+)?(?:providers?|hosts?))[^.\n]{0,160}?(?:liable|liability|flow[-\s]*down|equivalent\s+(?:data\s+protection\s+)?obligations|same\s+(?:data\s+protection\s+)?obligations|no\s+less\s+protective|written\s+agreement\s+imposing)|"
    r"(?:strictly\s+liable|remains?\s+(?:fully\s+|strictly\s+)?liable|responsible\s+and\s+liable)[^.\n]{0,140}?sub-?processors?"
    r")",
    re.IGNORECASE,
)

_ONLINE_INCORPORATION_CUE_RE = re.compile(
    r"(?:governed by|subject to|incorporated by reference|online terms|terms of service at|located at https?://)",
    re.IGNORECASE,
)


@dataclass
class UploadedPaperBundle:
    filename: str
    doc_kind: str
    mounted_doc_name: str
    markdown_text: str
    sha256_short: str
    line_count: int
    word_count: int
    extracted_urls: list[str]
    inferred_vendor_domain: str | None
    override_analysis: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decode_upload_bytes(content_base64: str | bytes, *, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Decode base64 (including optional `data:...;base64,` prefix) or raw bytes within `max_bytes`."""
    if isinstance(content_base64, bytes):
        raw = content_base64
    elif isinstance(content_base64, str):
        cleaned = content_base64.strip()
        if not cleaned:
            raise ValueError("Uploaded file payload is empty.")
        if cleaned.startswith("data:") and "," in cleaned:
            cleaned = cleaned.split(",", 1)[1].strip()
        # Fast pre-check before allocating oversized buffers
        if len(cleaned) > int(max_bytes * 1.45) + 1024:
            raise ValueError(f"Uploaded file exceeds the 8 MB size limit ({max_bytes:,} bytes max).")
        try:
            raw = base64.b64decode(cleaned, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 file encoding: {exc}") from exc
    else:
        raise ValueError("content_base64 must be a base64 string or bytes.")

    if not raw:
        raise ValueError("Uploaded file contains 0 bytes.")
    if len(raw) > max_bytes:
        raise ValueError(f"Uploaded file ({len(raw):,} bytes) exceeds the 8 MB limit ({max_bytes:,} bytes max).")
    return raw


def _extract_safe_urls(candidates: list[str]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for raw in candidates:
        u = (raw or "").strip().rstrip(".,;:!?'\")>")
        if not u:
            continue
        u = u.split("#")[0]
        if u in seen:
            continue
        if is_safe_public_http_url(u):
            seen.add(u)
            kept.append(u)
    return kept


def _collect_urls_from_text(text: str) -> list[str]:
    found: list[str] = []
    for m in _MD_INLINE_LINK_RE.finditer(text or ""):
        found.append(m.group(2))
    for m in _URL_IN_TEXT_RE.finditer(text or ""):
        found.append(m.group(0))
    return found


def _parse_docx_rels(zf: zipfile.ZipFile, rels_member: str) -> dict[str, str]:
    if rels_member not in zf.namelist():
        return {}
    xml_bytes = zf.read(rels_member)
    if len(xml_bytes) > MAX_DOCX_UNCOMPRESSED_BYTES:
        raise ValueError("DOCX relationships XML exceeds safe size limit.")
    root = ET.fromstring(xml_bytes)
    mapping: dict[str, str] = {}
    for elem in root.iter():
        if elem.tag.endswith("Relationship"):
            rid = elem.attrib.get("Id") or ""
            target = (elem.attrib.get("Target") or "").strip()
            rel_type = (elem.attrib.get("Type") or "").lower()
            if rid and target and ("hyperlink" in rel_type or target.startswith(("http://", "https://"))):
                mapping[rid] = target
    return mapping


def _extract_docx_paragraph_text(p_elem: ET.Element, rels_map: dict[str, str], collected_urls: list[str]) -> str:
    w_t = f"{{{_WORD_NS}}}t"
    w_tab = f"{{{_WORD_NS}}}tab"
    w_br = f"{{{_WORD_NS}}}br"
    w_hlink = f"{{{_WORD_NS}}}hyperlink"
    r_id_attr = f"{{{_REL_ATTR_NS}}}id"

    parts: list[str] = []

    def _walk_inline(node: ET.Element) -> None:
        for child in list(node):
            if child.tag == w_hlink:
                rid = child.attrib.get(r_id_attr) or child.attrib.get("id") or ""
                target_url = rels_map.get(rid, "").strip()
                if target_url:
                    collected_urls.append(target_url)
                # Link metadata is not part of the visible contract wording.
                _walk_inline(child)
            elif child.tag == w_t:
                if child.text:
                    parts.append(child.text)
            elif child.tag == w_tab:
                parts.append("\t")
            elif child.tag == w_br:
                parts.append("\n")
            else:
                _walk_inline(child)

    _walk_inline(p_elem)
    return "".join(parts).strip()


def _parse_docx_bytes(raw_bytes: bytes) -> tuple[str, list[str]]:
    if not zipfile.is_zipfile(io.BytesIO(raw_bytes)):
        raise ValueError("Uploaded .docx is not a valid OpenXML ZIP archive.")

    urls: list[str] = []
    lines_out: list[str] = []
    total_uncompressed = 0

    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            names = set(zf.namelist())
            if "word/document.xml" not in names:
                raise ValueError("Uploaded .docx is missing word/document.xml.")

            for info in zf.infolist():
                if info.filename.startswith("word/") and info.filename.endswith((".xml", ".rels")):
                    total_uncompressed += info.file_size
                    if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                        raise ValueError("Uploaded .docx exceeds safe uncompressed XML size limit.")

            # Parse hyperlinks from document, headers, and footers
            doc_parts: list[tuple[str, str]] = [("word/document.xml", "word/_rels/document.xml.rels")]
            for name in sorted(names):
                if re.match(r"^word/(?:header|footer)\d*\.xml$", name):
                    base_n = Path(name).name
                    doc_parts.append((name, f"word/_rels/{base_n}.rels"))

            w_p = f"{{{_WORD_NS}}}p"
            w_tbl = f"{{{_WORD_NS}}}tbl"
            w_tr = f"{{{_WORD_NS}}}tr"
            w_tc = f"{{{_WORD_NS}}}tc"

            for xml_member, rel_member in doc_parts:
                rels_map = _parse_docx_rels(zf, rel_member)
                # Keep all relationship URLs even if attached to shapes/headers
                urls.extend(rels_map.values())
                root = ET.fromstring(zf.read(xml_member))
                body = root.find(f"{{{_WORD_NS}}}body") if xml_member == "word/document.xml" else root
                if body is None:
                    body = root

                def _walk_docx_blocks(container: ET.Element) -> None:
                    for block in list(container):
                        if block.tag == w_p:
                            txt = _extract_docx_paragraph_text(block, rels_map, urls)
                            if txt:
                                lines_out.append(txt)
                        elif block.tag == w_tbl:
                            for row in block.findall(w_tr):
                                cell_strs: list[str] = []
                                for cell in row.findall(w_tc):
                                    cell_paras = [
                                        _extract_docx_paragraph_text(p, rels_map, urls)
                                        for p in cell.findall(f".//{w_p}")
                                    ]
                                    cell_joined = "\n".join(x for x in cell_paras if x).strip()
                                    if cell_joined:
                                        cell_strs.append(cell_joined)
                                if cell_strs:
                                    lines_out.append("\t".join(cell_strs))
                        else:
                            # Recurse into Word content controls (<w:sdt>/<w:sdtContent>), <w:customXml>, and tracked insertions (<w:ins>)
                            local_tag = block.tag.rsplit("}", 1)[-1]
                            if local_tag not in {"del", "moveFrom"}:
                                _walk_docx_blocks(block)

                _walk_docx_blocks(body)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not parse .docx document: {exc}") from exc

    full_text = "\n".join(lines_out).strip()
    if not full_text:
        raise ValueError("Uploaded .docx contains no extractable contract text.")
    urls.extend(_collect_urls_from_text(full_text))
    return full_text, _extract_safe_urls(urls)


def _parse_pdf_bytes(raw_bytes: bytes) -> tuple[str, list[str]]:
    if not raw_bytes.lstrip().startswith(b"%PDF"):
        raise ValueError("Uploaded .pdf does not carry a valid %PDF header.")
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("PDF parsing requires pypdf in the Python environment.") from exc

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ValueError("Uploaded .pdf is password-encrypted; upload an unencrypted draft.") from exc

        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(
                f"Uploaded .pdf has {len(reader.pages)} pages (maximum {MAX_PDF_PAGES} pages supported; extract the relevant contract or addendum)."
            )

        page_texts: list[str] = []
        urls: list[str] = []

        for page_idx, page in enumerate(reader.pages[:MAX_PDF_PAGES], start=1):
            raw_page_txt = (page.extract_text() or "").strip()
            if raw_page_txt:
                page_texts.append(f"## Page {page_idx}\n{raw_page_txt}")

            annots = page.get("/Annots")
            if annots:
                annot_list = annots.get_object() if hasattr(annots, "get_object") else annots
                if isinstance(annot_list, list):
                    for annot_ref in annot_list:
                        try:
                            annot_obj = annot_ref.get_object() if hasattr(annot_ref, "get_object") else annot_ref
                            if not isinstance(annot_obj, dict):
                                continue
                            direct_uri = annot_obj.get("/URI")
                            if direct_uri:
                                urls.append(str(direct_uri))
                            action = annot_obj.get("/A")
                            if action is not None:
                                act_obj = action.get_object() if hasattr(action, "get_object") else action
                                if isinstance(act_obj, dict) and act_obj.get("/URI"):
                                    urls.append(str(act_obj.get("/URI")))
                        except Exception:
                            continue
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not parse .pdf document: {exc}") from exc

    full_text = "\n\n".join(page_texts).strip()
    if not full_text and not urls:
        raise ValueError("Uploaded .pdf contains no extractable text Layer (scanned image PDFs require OCR text).")
    if not full_text and urls:
        full_text = "Embedded PDF Links:\n" + "\n".join(urls)
    urls.extend(_collect_urls_from_text(full_text))
    return full_text, _extract_safe_urls(urls)


def _parse_text_or_markdown_bytes(raw_bytes: bytes) -> tuple[str, list[str]]:
    if b"\x00" in raw_bytes[:4096]:
        raise ValueError("Binary file detected; upload a .pdf, .docx, .md, .txt, or .har file.")
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            decoded = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Text upload must be valid UTF-8 (.txt or .md).") from exc

    if not decoded.strip():
        raise ValueError("Uploaded text document is empty.")
    return decoded, _extract_safe_urls(_collect_urls_from_text(decoded))


def infer_contract_doc_kind(filename: str, text: str) -> str:
    """Infer `"ORDER_FORM" | "DPA" | "MSA" | "AI_ADDENDUM" | "OTHER_CONTRACT"`."""
    fname_l = (filename or "").lower()
    head_l = "\n".join((text or "").splitlines()[:45]).lower()
    probe = f"{fname_l}\n{head_l}"

    if any(
        k in probe
        for k in (
            "ai addendum",
            "artificial intelligence addendum",
            "zero data retention addendum",
            "zdr addendum",
            "ai terms",
            "model training addendum",
        )
    ):
        return "AI_ADDENDUM"
    if any(
        k in probe
        for k in (
            "order form",
            "service order",
            "sales order",
            "subscription order",
            "enterprise order",
            "order schedule",
        )
    ):
        return "ORDER_FORM"
    if any(
        k in probe
        for k in (
            "data processing addendum",
            "data processing agreement",
            "subprocessor addendum",
            "dpa",
        )
    ):
        return "DPA"
    if any(
        k in probe
        for k in (
            "master subscription agreement",
            "master services agreement",
            "enterprise terms",
            "terms of service",
            "msa",
        )
    ):
        return "MSA"
    return "OTHER_CONTRACT"


def infer_vendor_domain_from_paper(extracted_urls: list[str], text: str) -> str | None:
    """Infer canonical vendor root domain (`eTLD+1`) from embedded contract URLs or notice emails."""
    for u in extracted_urls:
        host = (urlparse(u).hostname or "").lower().strip(".").removeprefix("www.")
        if not host:
            continue
        if host.endswith(EXTERNAL_LEGAL_HOST_SUFFIXES):
            continue
        etld1 = extract_etld_plus_one(host)
        if etld1 and etld1 not in _GENERIC_NON_VENDOR_DOMAINS:
            return etld1

    for m in _EMAIL_DOMAIN_RE.finditer(text or ""):
        etld1 = extract_etld_plus_one(m.group(1))
        if etld1 and etld1 not in _GENERIC_NON_VENDOR_DOMAINS:
            return etld1
    return None


def _find_line_span_for_regex(lines: list[str], pattern: re.Pattern[str], *, reject_re: re.Pattern[str] | None = None) -> dict[str, str] | None:
    """Quote the matching sentence rather than the first 320 characters of its paragraph."""
    for width in (1, 2, 3):
        for idx in range(len(lines) - width + 1):
            window = "".join(lines[idx:idx + width]).strip()
            # Preserve offsets even when the PDF wraps a phrase across lines.
            searchable = re.sub(r"[\r\n\t]", " ", window)
            if not window or (reject_re and reject_re.search(searchable)):
                continue
            match = pattern.search(searchable)
            if not match:
                continue
            start = searchable.rfind(". ", 0, match.start())
            end = searchable.find(". ", match.end())
            quote = window[start + 2 if start >= 0 else 0:end + 1 if end >= 0 else None].strip()
            return {
                "doc": "00-uploaded-paper.md",
                "lines": f"L{idx + 1:04d}–L{idx + width:04d}",
                "quote": quote,
                "sha256_short": sha256_text(quote)[:16],
            }
    return None


def _sentence_citation(source: str, sentence: str | None) -> dict[str, str] | None:
    """Cite the actual matching words even if a long paragraph precedes them."""
    if not sentence:
        return None
    start = source.index(sentence)
    first = len(re.findall(r"\r\n?|\n", source[:start])) + 1
    last = first + len(re.findall(r"\r\n?|\n", sentence))
    return {
        "doc": "00-uploaded-paper.md",
        "lines": f"L{first:04d}–L{last:04d}",
        "quote": sentence,
        "sha256_short": sha256_text(sentence)[:16],
    }


def analyze_uploaded_paper_overrides(markdown_text: str, extracted_urls: list[str]) -> dict[str, Any]:
    """Deterministically evaluate the 4 precedence & data-custody override checks on uploaded paper."""
    from carveout.clause_engine import (
        _SYNTHETIC_HEADER_LINE_RE,
        defined_term_conflict,
        normalize_legal_numbers,
        training_prohibition_span,
    )
    from carveout.redline_scope import has_adverse_clause_escape

    # Preserve mounted line numbers without treating an uploaded filename as contract prose.
    lines = ["\n" if _SYNTHETIC_HEADER_LINE_RE.match(line) else line
             for line in (markdown_text or "").splitlines(keepends=True)]
    markdown_text = "".join(lines)
    norm_md = normalize_legal_numbers(markdown_text)

    reverse_online = bool(_REVERSE_ONLINE_PREVAILS_RE.search(norm_md))
    unilateral_mod = bool(_UNILATERAL_URL_MODIFICATION_RE.search(norm_md))
    scoped_only = bool(_SCOPED_PRICING_ONLY_PRECEDENCE_RE.search(norm_md))
    has_overflow = bool(
        re.search(
            r"\b(?:fail\s+open|overflow\s+hosts?\b[^.\n]{0,80}?\b(?:without\s+zdr|unattested|logging)|without\s+zdr\s+attestations?)\b",
            norm_md,
            re.I,
        )
    )
    linked = defined_term_conflict(markdown_text)
    has_def_exclusion = bool(
        linked or re.search(
            r"\"?customer\s+data\"?\s+(?:expressly\s+)?(?:excludes?|does\s+not\s+include)\s+\"?(?:service\s+data|usage\s+data|telemetry)",
            norm_md,
            re.I,
        )
    )

    adverse_conflict = bool(
        has_adverse_clause_escape(norm_md)
        or reverse_online
        or unilateral_mod
        or has_overflow
        or has_def_exclusion
        or re.search(
            r"\b(?:"
            r"(?:may|can|permitted\s+to|reserves?\s+the\s+right\s+to|grants?\s+[^.\n]{0,55}?\blicense\s+to)\s+(?:use\s+[^.\n]{0,80}?\s+to\s+)?(?:sell|store|retain)|"
            r"(?:retain|store|keep|log)[^.\n]{0,65}?\bfor\s+(?:up\s+to\s+)?[1-9]\d*\s+(?:calendar\s+|business\s+)?(?:days?|weeks?|months?|years?)|"
            r"[1-9]\d*[-\s]+(?:day|week|month|year)s?\s+(?:log|storage|retention)"
            r")\b",
            norm_md,
            re.I,
        )
    )

    prec_reject_re = re.compile(
        f"(?:{_REVERSE_ONLINE_PREVAILS_RE.pattern}|{_SCOPED_PRICING_ONLY_PRECEDENCE_RE.pattern})",
        re.IGNORECASE,
    )
    prec_span = _find_line_span_for_regex(lines, _PRECEDENCE_OVERRIDE_RE, reject_re=prec_reject_re)
    has_precedence = (
        prec_span is not None
        and not reverse_online
        and not unilateral_mod
        and not (linked and linked["override"])
    )

    zdr_span = _find_line_span_for_regex(lines, _ZDR_BINDING_RE, reject_re=_ZDR_NEGATION_RE)
    has_zdr = zdr_span is not None and not adverse_conflict

    prohibition = training_prohibition_span(markdown_text)
    no_train_prompt_span = _sentence_citation(markdown_text, prohibition)
    has_no_train_prompts = no_train_prompt_span is not None and not adverse_conflict

    # An adjacent deletion promise mentioning feedback does not extend the training ban.
    definition = re.search(
        r'["“]?(customer\s+(?:data|content))["”]?\s+(?:includes?|means)\b[^.;]{1,220}', markdown_text, re.I,
    )
    includes_telemetry = bool(
        definition and _TELEMETRY_SCOPE_RE.search(definition[0])
        and definition[1].lower() in (prohibition or "").lower()
    )
    has_no_train_telemetry = bool(
        has_no_train_prompts and (includes_telemetry or _TELEMETRY_SCOPE_RE.search(prohibition or ""))
    )

    has_full_no_training = bool(has_no_train_prompts and has_no_train_telemetry and not adverse_conflict)
    subproc_span = _find_line_span_for_regex(lines, _SUBPROCESSOR_FLOWDOWN_RE)
    has_subproc_flowdown = subproc_span is not None and not adverse_conflict

    incorporates_online = bool(extracted_urls) or bool(_ONLINE_INCORPORATION_CUE_RE.search(markdown_text))

    closed_gaps: list[str] = []
    remaining_carveouts: list[str] = []

    if has_precedence and prec_span:
        closed_gaps.append(f"The text gives this provision priority over conflicting terms ({prec_span['lines']}).")
    elif linked and linked["override"]:
        remaining_carveouts.append(f"{linked['sections']['override']} gives the {linked['term']} exception priority over the DPA.")
    elif reverse_online:
        remaining_carveouts.append(
            "The text gives online terms or linked policies priority over this agreement."
        )
    elif unilateral_mod:
        remaining_carveouts.append(
            "Unilateral modification clause permits vendor to update incorporated online policies at sole discretion upon continued use."
        )
    elif scoped_only:
        remaining_carveouts.append(
            "Precedence clause is restricted to pricing or a narrow subject and leaves online data-retention and training terms in control."
        )
    else:
        remaining_carveouts.append(
            "No order-of-precedence clause stating that this agreement controls over conflicting online terms, linked policies, or unilateral updates."
        )

    if has_zdr and zdr_span:
        closed_gaps.append(f"The text requires zero retention or immediate deletion ({zdr_span['lines']}).")
    elif linked and zdr_span:
        remaining_carveouts.append(f"{linked['sections']['grant']} permits retention or training on {linked['term']} despite the deletion rule.")
    else:
        remaining_carveouts.append(
            "No zero data retention commitment restricting requests and responses to volatile memory and overriding default online log retention."
        )

    if has_full_no_training and no_train_prompt_span:
        closed_gaps.append(
            f"Model-training prohibition covers both customer data and diagnostic/feedback telemetry ({no_train_prompt_span['lines']})."
        )
    elif has_no_train_prompts and no_train_prompt_span:
        remaining_carveouts.append(
            f"Training on customer content is prohibited ({no_train_prompt_span['lines']}). The ban does not explicitly cover diagnostic data or feedback."
        )
    elif no_train_prompt_span:
        remaining_carveouts.append(
            f"The training ban at {no_train_prompt_span['lines']} does not resolve the conflicting terms elsewhere in the text."
        )
    else:
        remaining_carveouts.append(
            "No prohibition on model training or distillation using customer data or operational telemetry."
        )

    if has_subproc_flowdown and subproc_span:
        closed_gaps.append(f"Subprocessor zero data retention flow-down and vendor liability verified ({subproc_span['lines']}).")
    else:
        remaining_carveouts.append(
            "No subprocessor clause requiring both zero data retention flow-downs to inference hosts and vendor liability for subprocessor breaches."
        )

    if has_precedence and has_zdr and has_full_no_training and has_subproc_flowdown:
        verdict = "OVERRIDES_ONLINE_CARVEOUTS"
    elif not has_precedence and (incorporates_online or len(closed_gaps) <= 1):
        verdict = "INCORPORATES_ONLINE_TERMS_WITHOUT_OVERRIDE"
    else:
        verdict = "PARTIAL_OVERRIDE_GAPS_REMAIN"

    return {
        "verdict": verdict,
        "incorporates_online_terms": incorporates_online,
        "has_order_of_precedence": has_precedence,
        "reverse_online_prevails": reverse_online,
        "scoped_precedence_only": scoped_only,
        "unilateral_url_amendment": unilateral_mod,
        "checks": {
            "order_of_precedence_override": {
                "passed": has_precedence,
                "citation": prec_span if has_precedence else None,
            },
            "binding_zero_data_retention": {
                "passed": has_zdr,
                "citation": zdr_span if has_zdr else None,
                "promise_citation": zdr_span,
            },
            "no_training_customer_data_and_telemetry": {
                "passed": has_full_no_training,
                "prompts_covered": has_no_train_prompts,
                "telemetry_and_feedback_covered": has_no_train_telemetry,
                "citation": no_train_prompt_span if has_no_train_prompts else None,
                "promise_citation": no_train_prompt_span,
                "scope_citation": _sentence_citation(markdown_text, definition[0]) if includes_telemetry else None,
            },
            "subprocessor_flowdown_liability": {
                "passed": has_subproc_flowdown,
                "citation": subproc_span if has_subproc_flowdown else None,
            },
        },
        "closed_gaps": closed_gaps,
        "remaining_online_carveouts": remaining_carveouts,
    }


def is_har_upload(filename: str, raw_bytes: bytes) -> bool:
    """Return True if the uploaded file is a JSON `.har` / `.har.json` network capture."""
    fname_l = (filename or "").strip().lower()
    if fname_l.endswith(".har") or fname_l.endswith(".har.json"):
        return True
    if fname_l.endswith(".json"):
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
            return isinstance(parsed, dict) and isinstance(parsed.get("log"), dict) and isinstance(parsed["log"].get("entries"), list)
        except Exception:
            return False
    return False


def parse_har_upload_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Parse and validate a `.har` or `.har.json` upload into a dict for `audit_uploaded_har`."""
    try:
        obj = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Uploaded .har file is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("log"), dict) or not isinstance(obj["log"].get("entries"), list):
        raise ValueError("Uploaded .har JSON is missing `log.entries`.")
    return obj


def parse_uploaded_paper(
    filename: str,
    content_base64_or_bytes: str | bytes,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> UploadedPaperBundle:
    """Parse `.docx`, `.pdf`, `.md`, or `.txt` contract bytes into a normalized `UploadedPaperBundle`."""
    clean_name = Path((filename or "uploaded-contract.txt").strip()).name
    if not clean_name:
        raise ValueError("Missing filename for uploaded document.")

    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_CONTRACT_EXTENSIONS:
        raise ValueError(
            f"Unsupported document extension {ext or '(none)'!r}; attach a .pdf, .docx, .md, .txt, or .har file."
        )

    raw_bytes = decode_upload_bytes(content_base64_or_bytes, max_bytes=max_bytes)

    if ext == ".docx":
        extracted_text, extracted_urls = _parse_docx_bytes(raw_bytes)
    elif ext == ".pdf":
        extracted_text, extracted_urls = _parse_pdf_bytes(raw_bytes)
    else:
        extracted_text, extracted_urls = _parse_text_or_markdown_bytes(raw_bytes)

    doc_kind = infer_contract_doc_kind(clean_name, extracted_text)
    inferred_domain = infer_vendor_domain_from_paper(extracted_urls, extracted_text)

    header_lines = [
        f"# Uploaded Negotiable Paper: {clean_name} ({doc_kind})",
        f"Source: uploaded://{clean_name}",
    ]
    if extracted_urls:
        header_lines.append("Referenced Online URLs: " + ", ".join(extracted_urls[:12]))
    header_lines.append("")

    # Web-scrape cleanup removes lines, inserts spaces and rewrites Markdown.
    # Keep the contract verbatim so a private preview and its citations agree.
    mounted_md = "\n".join(header_lines) + "\n" + extracted_text
    if not mounted_md.endswith("\n"):
        mounted_md += "\n"
    override_analysis = analyze_uploaded_paper_overrides(mounted_md, extracted_urls)
    words = re.findall(r"\S+", extracted_text)

    return UploadedPaperBundle(
        filename=clean_name,
        doc_kind=doc_kind,
        mounted_doc_name="00-uploaded-paper.md",
        markdown_text=mounted_md,
        sha256_short=sha256_text(mounted_md)[:16],
        line_count=len(mounted_md.splitlines()),
        word_count=len(words),
        extracted_urls=extracted_urls,
        inferred_vendor_domain=inferred_domain,
        override_analysis=override_analysis,
    )


__all__ = [
    "MAX_UPLOAD_BYTES",
    "SUPPORTED_CONTRACT_EXTENSIONS",
    "SUPPORTED_HAR_EXTENSIONS",
    "UploadedPaperBundle",
    "analyze_uploaded_paper_overrides",
    "decode_upload_bytes",
    "infer_contract_doc_kind",
    "infer_vendor_domain_from_paper",
    "is_har_upload",
    "parse_har_upload_bytes",
    "parse_uploaded_paper",
]
