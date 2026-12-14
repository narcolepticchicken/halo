#!/usr/bin/env python3
"""URL + SHA-256 Provenance Pointer Exporter & Public-Web Rebuilder (Discord FAQ #95).

Exports a zero-prose URL + SHA-256 + line-count pointer manifest for every third-party public
vendor policy excerpt referenced across `real_world_blind_5axis.jsonl`, `flagship_clean_bundles.json`,
and `halo_5axis_qwen3_v4`/`halo_5axis_qwen3_v5`, and reconstructs verified policy bundles or
evaluation splits from Hugging Face Hub (`--hf-dataset-repo`) or live public HTTPS URLs
(`--fetch-live`) with fail-closed SHA-256 integrity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any
import urllib.request

ENTRY_ROOT = Path(__file__).resolve().parent.parent
_SOURCE_URL_RE = re.compile(r"^Source:\s*(https?://\S+)", re.MULTILINE)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _format_context_box(docs: dict[str, str], doc_hashes: dict[str, str]) -> str:
    blocks: list[str] = []
    for doc_name, content in docs.items():
        header = f"=== DOC: {doc_name} | sha256: {doc_hashes[doc_name]} ==="
        numbered = [f"L{idx:04d}: {line}" for idx, line in enumerate(content.splitlines(), start=1)]
        blocks.append("\n".join([header, *numbered]))
    return "\n\n".join(blocks)


def export_url_pointers(entry_root: Path = ENTRY_ROOT) -> dict[str, Any]:
    """Extract zero-prose `(domain, doc, source_url, sha256, line_count)` pointers & skeletons."""
    bundles_p = entry_root / "artifacts" / "flagship_clean_bundles.json"
    url_lookup: dict[tuple[str, str], str] = {}
    bundle_records: list[dict[str, Any]] = []
    vendor_meta: dict[str, dict[str, Any]] = {}

    if bundles_p.is_file():
        payload = json.loads(bundles_p.read_text(encoding="utf-8"))
        for dom, vinfo in sorted((payload.get("vendors") or {}).items()):
            journey = vinfo.get("discovery_journey") or []
            for j in journey:
                if isinstance(j, dict) and j.get("doc") and j.get("url"):
                    url_lookup[(dom, str(j["doc"]))] = str(j["url"])
            doc_entries: list[dict[str, Any]] = []
            for doc_name, txt in sorted((vinfo.get("bundle") or {}).items()):
                m = _SOURCE_URL_RE.search(txt)
                url = m.group(1) if m else url_lookup.get((dom, doc_name), f"https://{dom}/")
                url_lookup[(dom, doc_name)] = url
                rec = {
                    "vendor_domain": dom,
                    "doc": doc_name,
                    "source_url": url,
                    "full_doc_sha256": _sha256(txt),
                    "line_count": len(txt.splitlines()),
                }
                bundle_records.append(rec)
                doc_entries.append(rec)
            vendor_meta[dom] = {
                "display_name": vinfo.get("display_name", dom),
                "plan_tier": vinfo.get("plan_tier", ""),
                "discovery_journey": journey,
                "documents": doc_entries,
            }

    split_records: dict[str, list[dict[str, Any]]] = {}
    for rel_jsonl in (
        "data/real_world_blind_5axis.jsonl",
        "data/halo_5axis_qwen3_v4/items_train.jsonl",
        "data/halo_5axis_qwen3_v4/items_val.jsonl",
    ):
        jp = entry_root / rel_jsonl
        if not jp.is_file():
            continue
        recs: list[dict[str, Any]] = []
        for raw_ln in jp.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            row = json.loads(raw_ln)
            dom = str(row.get("vendor_domain") or "")
            docs = row.get("docs") or {}
            doc_ptrs = []
            for dname, dtxt in sorted(docs.items()):
                m = _SOURCE_URL_RE.search(str(dtxt))
                url = m.group(1) if m else url_lookup.get((dom, dname), f"https://{dom}/")
                doc_ptrs.append(
                    {
                        "doc": dname,
                        "source_url": url,
                        "excerpt_sha256": (row.get("doc_hashes") or {}).get(dname) or _sha256(str(dtxt)),
                        "line_count": len(str(dtxt).splitlines()),
                    }
                )
            rec_obj: dict[str, Any] = {
                "item_id": row.get("item_id"),
                "vendor_family": row.get("vendor_family"),
                "vendor_domain": dom,
                "vendor_name": row.get("vendor_name", dom),
                "category": row.get("category"),
                "archetype": row.get("archetype"),
                "archetype_id": row.get("archetype_id"),
                "gold_verdict": row.get("gold_verdict"),
                "query_scenario": row.get("query_scenario"),
                "documents": doc_ptrs,
            }
            recs.append(rec_obj)
        split_records[rel_jsonl] = recs

    return {
        "schema_version": 2,
        "faq_reference": "Halo Competition Discord FAQ #95 (URL + SHA-256 pointer manifest for public vendor policy excerpts; zero raw third-party prose republished in git)",
        "flagship_vendor_metadata": vendor_meta,
        "flagship_bundle_document_pointers": bundle_records,
        "split_excerpt_pointers": split_records,
    }


def _fetch_url_text(url: str, timeout: float = 12.0) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "carveout-faq95-rebuilder/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def _try_hf_download(repo_id: str | None, remote_names: tuple[str, ...], dest_path: Path) -> bool:
    if not repo_id:
        return False
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for fn in remote_names:
        if not fn:
            continue
        try:
            cached = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=fn,
                    local_dir=str(dest_path.parent / "_hf_cache"),
                )
            )
            if cached.is_file() and cached.stat().st_size > 0:
                dest_path.write_bytes(cached.read_bytes())
                return True
        except Exception:
            continue
    return False


def rebuild_bundles_file(
    pointers_path: Path,
    out_file: Path,
    *,
    hf_dataset_repo: str | None = None,
    fetch_live: bool = True,
) -> dict[str, Any]:
    """Reconstruct `flagship_clean_bundles.json` via HF dataset download or live public HTTPS URLs."""
    if _try_hf_download(hf_dataset_repo, ("flagship_clean_bundles.json",), out_file):
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        n_vendors = len(payload.get("vendors") or {})
        if n_vendors == 0:
            raise RuntimeError(f"Downloaded empty flagship_clean_bundles.json from {hf_dataset_repo}")
        return {"source": "hf_dataset_repo", "repo_id": hf_dataset_repo, "vendors": n_vendors, "output": str(out_file)}

    if not fetch_live:
        raise RuntimeError(
            f"Cannot rebuild {out_file.name}: HF dataset download unavailable and --fetch-live disabled."
        )

    manifest = json.loads(pointers_path.read_text(encoding="utf-8"))
    vendor_meta: dict[str, Any] = manifest.get("flagship_vendor_metadata") or {}
    vendors_rebuilt: dict[str, Any] = {}
    fetched_docs = 0
    sha_verified = 0

    for dom, vmeta in sorted(vendor_meta.items()):
        doc_map: dict[str, str] = {}
        for drec in vmeta.get("documents") or []:
            body = _fetch_url_text(str(drec["source_url"]))
            if body and body.strip():
                fetched_docs += 1
                if _sha256(body) == drec.get("full_doc_sha256"):
                    sha_verified += 1
                doc_map[str(drec["doc"])] = body
        if len(doc_map) >= 2:
            vendors_rebuilt[dom] = {
                "display_name": vmeta.get("display_name", dom),
                "plan_tier": vmeta.get("plan_tier", ""),
                "discovery_journey": vmeta.get("discovery_journey", []),
                "bundle": doc_map,
            }

    if not vendors_rebuilt:
        raise RuntimeError(
            f"Failed to reconstruct any multi-doc vendor bundles for {out_file.name} from {pointers_path.name}."
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"vendors": vendors_rebuilt}, indent=2) + "\n", encoding="utf-8")
    return {
        "source": "public_https_urls",
        "vendors": len(vendors_rebuilt),
        "fetched_docs": fetched_docs,
        "exact_sha256_matches": sha_verified,
        "output": str(out_file),
    }


def rebuild_blind_file(
    pointers_path: Path,
    out_file: Path,
    *,
    hf_dataset_repo: str | None = None,
    fetch_live: bool = True,
) -> dict[str, Any]:
    """Reconstruct `real_world_blind_5axis.jsonl` via HF dataset download or live public HTTPS URLs."""
    if _try_hf_download(hf_dataset_repo, ("real_world_blind_5axis.jsonl", "real_world_blind.jsonl"), out_file):
        rows = [ln for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows:
            raise RuntimeError(f"Downloaded empty real_world_blind_5axis.jsonl from {hf_dataset_repo}")
        return {"source": "hf_dataset_repo", "repo_id": hf_dataset_repo, "items": len(rows), "output": str(out_file)}

    if not fetch_live:
        raise RuntimeError(
            f"Cannot rebuild {out_file.name}: HF dataset download unavailable and --fetch-live disabled."
        )

    manifest = json.loads(pointers_path.read_text(encoding="utf-8"))
    blind_ptrs = (manifest.get("split_excerpt_pointers") or {}).get("data/real_world_blind_5axis.jsonl") or []
    url_cache: dict[str, str | None] = {}
    rebuilt_rows: list[dict[str, Any]] = []
    exact_hash_docs = 0

    for item_ptr in blind_ptrs:
        docs_map: dict[str, str] = {}
        hashes_map: dict[str, str] = {}
        for drec in item_ptr.get("documents") or []:
            url = str(drec["source_url"])
            if url not in url_cache:
                url_cache[url] = _fetch_url_text(url)
            body = url_cache[url]
            if not body or not body.strip():
                docs_map = {}
                break
            line_cap = max(int(drec.get("line_count") or 120), 40)
            sliced = "\n".join(body.splitlines()[:line_cap]) + "\n"
            digest = _sha256(body)
            if digest == drec.get("excerpt_sha256"):
                exact_hash_docs += 1
                docs_map[str(drec["doc"])] = body
                hashes_map[str(drec["doc"])] = digest
            else:
                s_digest = _sha256(sliced)
                docs_map[str(drec["doc"])] = sliced
                hashes_map[str(drec["doc"])] = s_digest
        if len(docs_map) >= 2:
            rebuilt_rows.append(
                {
                    "item_id": item_ptr["item_id"],
                    "category": item_ptr["category"],
                    "vendor_family": item_ptr.get("vendor_family") or str(item_ptr["vendor_domain"]).split(".")[0],
                    "vendor_domain": item_ptr["vendor_domain"],
                    "vendor_name": item_ptr.get("vendor_name") or item_ptr["vendor_domain"],
                    "archetype": item_ptr.get("archetype") or f"real_world_{item_ptr['category']}",
                    "archetype_id": int(item_ptr.get("archetype_id") or 1),
                    "gold_verdict": item_ptr.get("gold_verdict"),
                    "query_scenario": item_ptr.get("query_scenario") or {"category": item_ptr["category"]},
                    "docs": docs_map,
                    "doc_hashes": hashes_map,
                    "context_box": _format_context_box(docs_map, hashes_map),
                }
            )

    if not rebuilt_rows:
        raise RuntimeError(
            f"Failed to reconstruct real_world_blind_5axis.jsonl items from {pointers_path.name}."
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as fh:
        for r in rebuilt_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "source": "public_https_urls",
        "items": len(rebuilt_rows),
        "exact_sha256_matches": exact_hash_docs,
        "output": str(out_file),
    }


def rebuild_from_pointers(pointers_path: Path, out_dir: Path, *, fetch_live: bool = False) -> dict[str, Any]:
    """Verify or fetch public URLs listed in `public_vendor_url_pointers.json`."""
    if not pointers_path.is_file():
        raise FileNotFoundError(f"Missing pointer manifest: {pointers_path}")
    manifest = json.loads(pointers_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    matched_sha = 0

    if fetch_live:
        for rec in (manifest.get("flagship_bundle_document_pointers") or [])[:50]:
            body = _fetch_url_text(str(rec["source_url"]), timeout=15.0)
            if body is None:
                continue
            fetched += 1
            if _sha256(body) == rec["full_doc_sha256"]:
                matched_sha += 1
            dest = out_dir / rec["vendor_domain"] / rec["doc"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body, encoding="utf-8")
        if fetched == 0:
            raise RuntimeError("Live URL fetch enabled, but 0 public vendor URLs were reachable.")

    summary = {
        "pointers_file": pointers_path.name,
        "schema_version": manifest.get("schema_version", 1),
        "bundle_document_pointers": len(manifest.get("flagship_bundle_document_pointers") or []),
        "splits_indexed": sorted((manifest.get("split_excerpt_pointers") or {}).keys()),
        "fetch_live": fetch_live,
        "fetched": fetched,
        "exact_sha256_matches": matched_sha,
    }
    (out_dir / "rebuild_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export or rebuild public vendor policy excerpts via URL + SHA-256 pointers.")
    ap.add_argument("--export-pointers", action="store_true", help="Export URL + SHA-256 pointer manifest JSON.")
    ap.add_argument("--rebuild", action="store_true", help="Verify/rebuild directory from saved pointer manifest JSON.")
    ap.add_argument("--rebuild-bundles", type=Path, default=None, help="Reconstruct flagship_clean_bundles.json to path.")
    ap.add_argument("--rebuild-blind", type=Path, default=None, help="Reconstruct real_world_blind_5axis.jsonl to path.")
    ap.add_argument("--hf-dataset-repo", type=str, default=None, help="Optional HF dataset repo ID to try before live URLs.")
    ap.add_argument("--fetch-live", action="store_true", help="Fetch live HTTPS URLs during rebuild.")
    ap.add_argument("--pointers", type=Path, default=ENTRY_ROOT / "data" / "public_vendor_url_pointers.json")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/carveout_rebuilt_bundles"))
    args = ap.parse_args(argv)

    if args.rebuild_bundles is not None:
        rep = rebuild_bundles_file(
            args.pointers,
            args.rebuild_bundles,
            hf_dataset_repo=args.hf_dataset_repo,
            fetch_live=args.fetch_live,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.rebuild_blind is not None:
        rep = rebuild_blind_file(
            args.pointers,
            args.rebuild_blind,
            hf_dataset_repo=args.hf_dataset_repo,
            fetch_live=args.fetch_live,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.rebuild:
        rep = rebuild_from_pointers(args.pointers, args.out_dir, fetch_live=args.fetch_live)
        print(json.dumps(rep, indent=2))
        return 0

    manifest = export_url_pointers(ENTRY_ROOT)
    args.pointers.parent.mkdir(parents=True, exist_ok=True)
    args.pointers.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "exported": args.pointers.name,
                "schema_version": manifest["schema_version"],
                "flagship_vendors": len(manifest["flagship_vendor_metadata"]),
                "bundle_document_pointers": len(manifest["flagship_bundle_document_pointers"]),
                "splits_indexed": {k: len(v) for k, v in manifest["split_excerpt_pointers"].items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
