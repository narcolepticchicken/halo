"""Conservative obligation polarity, adverse qualifier, and anchor checks for clause redlining."""

from __future__ import annotations

import re

from carveout.clause_engine import (
    adverse_dpa_priority,
    benchmark_restriction_span,
    customer_data_exclusion,
    normalize_legal_numbers,
    training_grant_span,
    training_prohibition_span,
)


def changed_terms(original: str, candidate: str) -> bool:
    """Return True if leading section header, monetary amounts/currencies, or governing law changed."""
    for pattern in (
        r"^section\s+\d+(?:\.\d+)*",
        r"(?<!§)§\s*\d+(?:\.\d+)*(?=\.\s)",
        r"(?:[$€£]|\b(?:usd|eur|gbp|cad)\b)\s*\d+(?:[.,]\d+)*",
        r"\bgoverned by [^.,;\n]+",
    ):
        orig_hits = [h.strip().lower() for h in re.findall(pattern, original, re.I)]
        cand_hits = [h.strip().lower() for h in re.findall(pattern, candidate, re.I)]
        if orig_hits != cand_hits:
            return True
    return False


_BUYER_PROHIBITION_ON_RIGHTS_RE = re.compile(
    r"(?:"
    r"\b(?:customer|client|buyer|user|controller|discloser)\b[^.;]{0,75}?"
    r"\b(?:"
    r"is\s+forbidden\s+(?:to|from)|are\s+forbidden\s+(?:to|from)|"
    r"is\s+prohibited\s+from|are\s+prohibited\s+from|"
    r"is\s+barred\s+from|are\s+barred\s+from|"
    r"shall\s+refrain\s+from|must\s+refrain\s+from|agrees?\s+to\s+refrain\s+from|"
    r"has\s+no\s+right\s+to|have\s+no\s+right\s+to|"
    r"waives?\s+(?:any|all|its)\s+right\s+to|"
    r"shall\s+not|may\s+not|cannot|can\s+not|must\s+not"
    r")\b[^.;]{0,75}?\b(?:publish\w*|benchmark\w*|object\w*|terminat\w*|audit\w*|receiv\w*\s+(?:a\s+)?refund)"
    r"|"
    r"\b(?:disclosure|publication|publishing|distribution|sharing|release)\s+of\s+[^.;]{0,85}?\b(?:benchmark\w*|performance\s+test|latency\s+comparison)\b[^.;]{0,85}?"
    r"\b(?:is\s+prohibited|are\s+prohibited|is\s+barred|is\s+forbidden|is\s+restricted|is\s+not\s+permitted|shall\s+not\s+be\s+permitted)"
    r")",
    re.I,
)

_PRIOR_VENDOR_APPROVAL_ON_BUYER_RE = re.compile(
    r"\b(?:customer|client|buyer|user)\b[^.;]{0,110}?\b(?:benchmark\w*|audit\w*)\b[^.;]{0,90}?"
    r"(?<!without\s)(?<!without\sany\s)"
    r"\b(?:subject\s+to|contingent\s+on|conditioned\s+on|only\s+with|requiring|with)\s+"
    r"(?:(?:the\s+)?(?:provider|vendor|company)(?:'s)?\s+)?(?:prior\s+)?(?:written\s+)?(?:approval|consent|authorization|permission)\b",
    re.I,
)

_ILLUSORY_REMEDY_OR_ESCAPE_RE = re.compile(
    r"(?:"
    r"\bexcept\s+as\s+(?:set\s+forth|provided|permitted|described)\s+in\s+(?:(?:provider|vendor)(?:'s)?\s+)?privacy\s+policy\b|"
    r"\bunless\s+(?:required|needed|used)\s+for\s+(?:internal\s+)?(?:service\s+)?(?:analytics|improvement|model\s+improvement|evaluation|research)\b|"
    r"\bshall\s+not\s+apply\s+to\s+(?:data|inputs?|prompts?|telemetry|logs?)\s+used\s+for\b|"
    r"\b(?:except|or)\s+to\s+(?:fine[-\s]?tune|train|distill)\s+(?:internal\s+|routing\s+|safety\s+)?(?:classifiers?|routers?|heuristics?|filters?|models?)\b|"
    r"\b(?:for\s+production\s+traffic\s+only|only\s+for\s+production\s+traffic|excluding\s+(?:staging|development|evaluation|sandbox|diagnostic|telemetry))\b|"
    r"\bin\s+(?:service\s+|account\s+|platform\s+)?credits?\s+(?:that\s+)?expir(?:e|ing)\s+(?:upon|on|at)\s+termination\b|"
    r"\bin\s+non[-\s]?transferable\s+(?:service\s+)?credits\b|"
    r"\b(?:minus|less)\s+(?:a|an|any)\s+(?:early\s+)?(?:termination|cancellation|exit|administrative)\s+fee\b|"
    r"\beffective\s+(?:in|starting|after)\s+20[3-9]\d\b|"
    r"\bafter\s+(?:the\s+)?embargo\s+expires\s+in\s+20[3-9]\d\b|"
    r"\b(?:during\s+scheduled\s+demonstrations?\s+only|only\s+during\s+scheduled\s+demonstrations?)\b|"
    r"\b(?:confirming|confirmation\s+of|determining)\s+materiality\b|"
    r"\b(?:concluding|completing|completion\s+of)\s+(?:its\s+)?(?:internal\s+)?forensics?\b|"
    r"\bdiscovery\s+by\s+(?:the\s+)?(?:board\s+of\s+directors|chief\s+executive|general\s+counsel)\b|"
    r"\bcounting\s+only\s+fees\s+for\s+add[-\s]?ons\b|"
    r"\bexcluding\s+(?:base\s+|core\s+|annual\s+)?subscription\s+fees\b|"
    r"\b(?:online|standard|published|website)\s+terms(?:\s+of\s+service)?\s+(?:shall\s+)?(?:prevail|govern|control|supersede)s?\b|"
    r"\bnotwithstanding\s+this\s+order\s+form,\s+the\s+(?:privacy\s+policy|online\s+terms)\s+(?:prevails?|controls?|governs?)\b|"
    r"\bas\s+updated\s+from\s+time\s+to\s+time\s+at\s+(?:vendor|provider|company)(?:'s)?\s+sole\s+discretion\b|"
    r"\bcontinued\s+use(?:(?!\b(?:not|never|no)\b)[^.;]){0,45}?\bconstitutes?\s+(?:binding\s+)?acceptance\b|"
    r"(?<!shall\snever\s)(?<!must\snever\s)(?<!will\snever\s)(?<!never\s)(?<!shall\snot\s)(?<!may\snot\s)\bfail\s+open\b|"
    r"\boverflow\s+hosts?\s+without\s+zdr\b|"
    r"(?<!never\sforward\srequests\sto\supstream\sproviders\s)\bwithout\s+zdr\s+attestations?\b|"
    r"\"?customer\s+data\"?\s+(?:expressly\s+)?excludes?\s+\"?(?:service\s+data|usage\s+data)\"?"
    r")",
    re.I,
)


_BENCHMARK_RIGHT = re.compile(
    r"\b(?:may|can|right\s+to|permitted\s+to|free\s+to)\s+(?:freely\s+)?(?:publish|disclose|share|report|conduct)\w*"
    r"[^.;]{0,90}\b(?:benchmark\w*|comparative\s+performance|performance\s+comparisons?)\b|"
    r"\b(?:unrestricted|unlimited|full)\s+(?:public\s+)?benchmark\w*|"
    r"\bbenchmark(?:ing)?\s+(?:publication\s+)?rights\b",
    re.I,
)
_IMMEDIATE = re.compile(
    r"\b(?:zero(?:\s+data)?\s+retention|(?:zero|0)[ -](?:days?|hours?)|immediate(?:ly)?\s+delet\w*|"
    r"delet\w*\s+immediately|(?:erase|delete)\b[^.;]{0,90}?\b(?:immediately|as\s+soon\s+as|upon\s+delivery)|"
    r"volatile\s+memory\s+only|retain\s+no\s+copies|shall\s+not\s+retain|without\s+retention)\b", re.I,
)
_RETENTION = re.compile(
    r"\b(?:retain\w*|retention|keep\w*|stored?|archiv\w*|logs?)\b[^.;]{0,120}?"
    r"\b(?P<duration>[1-9]\d*[ -](?:business\s+|calendar\s+)?(?:days?|hours?|months?|years?)|indefinitely)\b", re.I,
)


def retention_clock_text(text: str) -> str:
    """Remove deadlines for supplying evidence or giving notice, preserving any actual storage grant."""
    proof = r"(?:certificate\s+of\s+deletion|deletion\s+certificate|(?:written\s+)?(?:confirmation|proof)\s+of\s+deletion|(?:written\s+)?notice|invoices?)"
    clock = r"(?:within|in|no\s+later\s+than)\s+(?:\w+(?:-\w+)?\s+)?(?:\(\d+\)\s+)?(?:business\s+|calendar\s+)?(?:days?|hours?)"
    return re.sub(
        rf"\b{proof}\s+{clock}\b|\b{clock}\s*,?\s*(?:(?:the\s+)?provider\s+(?:shall|must|will)\s+)?"
        rf"(?:provide|supply|send|deliver|give|issue|pay)\s+(?:an?\s+)?{proof}\b",
        "", text, flags=re.I,
    )


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def publication_right_span(text: str) -> str | None:
    return next((s for s in _sentences(text) if _BENCHMARK_RIGHT.search(s)
                 and not benchmark_restriction_span(s)), None)


def ownership_in_scope(text: str) -> bool:
    """A permission to publish results need not transfer ownership of the results."""
    return bool(re.search(r"\b(?:outputs?|weights?|adapters?|ownership|owns?|title)\b", text, re.I))


def customer_owns_outputs(text: str) -> bool:
    owner = r"\b(?:customer|client|buyer)\s+(?:(?:exclusively\s+)?owns|retains?\s+(?:sole\s+ownership|all\s+right))\b"
    assigned = re.search(owner + r"[^.;]{0,95}?\boutputs?\b", text, re.I)
    competing = re.search(r"\b(?:provider|vendor|company)\s+(?:(?:exclusively\s+)?owns|retains?\s+(?:joint\s+)?ownership)[^.;]{0,60}\boutputs?\b", text, re.I)
    return bool(assigned and not competing)


def deletion_span(text: str) -> str | None:
    return next((s for s in _sentences(text) if _IMMEDIATE.search(s)), None)


def conflicting_spans(candidate: str, original: str = "") -> list[dict[str, str]]:
    """Keep the verbatim promise and adverse wording separate from the solver explanation."""
    conflicts = []
    for sentence in _sentences(candidate):
        exclusion = customer_data_exclusion(sentence)
        if exclusion or adverse_dpa_priority(sentence):
            conflicts.append({
                "category": "data_retention_and_training",
                "kind": "exclusion" if exclusion else "priority",
                "promise": training_prohibition_span(candidate) or training_prohibition_span(original) or "",
                "conflict": sentence,
                "reason": (f"Blocked: the definition still excludes {exclusion['term']} from {exclusion['protected']}."
                           if exclusion else "Blocked: a conflicting provision still overrides the DPA."),
            })
    restriction = benchmark_restriction_span(candidate)
    if restriction:
        promise = publication_right_span(candidate) or publication_right_span(original)
        conflicts.append({
            "category": "output_and_ip_rights", "kind": "publication", "promise": promise or "", "conflict": restriction,
            "reason": "Blocked: the draft restricts benchmark publication"
                      + (" by requiring vendor permission" if re.search(r"consent|permission|approval|authorization", restriction, re.I) else "")
                      + (", contradicting the right to publish without approval." if promise else "."),
        })
    grant = training_grant_span(candidate)
    if grant:
        promise = training_prohibition_span(candidate) or training_prohibition_span(original)
        conflicts.append({
            "category": "data_retention_and_training", "kind": "training", "promise": promise or "", "conflict": grant,
            "reason": "Blocked: this wording allows model training"
                      + (", contradicting the training ban." if promise else "."),
        })
    for sentence in _sentences(candidate):
        if not re.search(r"\b(?:days?|hours?|months?|years?|indefinitely)\b", sentence, re.I):
            continue
        match = _RETENTION.search(retention_clock_text(normalize_legal_numbers(sentence)))
        if not match or re.search(r"\b(?:shall|may|must|will)\s+not\s+(?:retain|keep|store)\b", match.string[:match.start()+10], re.I):
            continue
        if re.search(r"\b(?:invoices?|notice|certificate)\b", match.group(), re.I):
            continue
        promise = deletion_span(candidate) or deletion_span(original)
        noun = "prompts and outputs" if re.search("prompts and outputs", sentence, re.I) else "data"
        conflicts.append({
            "category": "data_retention_and_training", "kind": "retention", "duration": match["duration"],
            "promise": promise or "", "conflict": sentence,
            "reason": f"Blocked: the draft allows retaining {noun} for {match['duration']}, contradicting zero-day deletion.",
        })
        break
    return conflicts


def has_adverse_clause_escape(text: str) -> bool:
    """Detect adverse escape hatches, reversed precedence, illusory remedies, and buyer right prohibitions."""
    norm = " ".join((text or "").replace("’", "'").split())
    if not norm:
        return False
    if benchmark_restriction_span(norm) or training_grant_span(norm):
        return True
    # This is also a Z3 scope_supported fact. Test the negative wording
    # independently of the positive cure, even if the other siblings are gone.
    if adverse_dpa_priority(norm) or any(customer_data_exclusion(s) for s in _sentences(norm)):
        return True
    if _BUYER_PROHIBITION_ON_RIGHTS_RE.search(norm):
        return True
    if _PRIOR_VENDOR_APPROVAL_ON_BUYER_RE.search(norm):
        return True
    if _ILLUSORY_REMEDY_OR_ESCAPE_RE.search(norm):
        return True
    return False


def unresolved_scope(family: str, text: str) -> bool:
    """Return True if the candidate redline leaves adverse qualifiers, missing actors, or scope traps open."""
    raw_norm = " ".join((text or "").replace("’", "'").split())
    if has_adverse_clause_escape(raw_norm):
        return True

    norm = raw_norm.lower()
    # Normalize paired word-and-parenthetical numbers such as "twelve (12) months" -> "12 months"
    norm = re.sub(
        r"\b(?:zero|one|two|three|five|ten|twelve|fifteen|twenty[-\s]?four|thirty|thirty[-\s]?six|forty[-\s]?eight|sixty|seventy[-\s]?two|ninety)\s*\((\d+)\)(?=\s*(?:months?|days?|hours?|%|\s*percent)\b)",
        r"\1",
        norm,
    )
    norm = re.sub(r"\((\d+)\)(?=\s+(?:months?|days?|hours?)\b)", r"\1", norm)

    def hit(pattern: str) -> bool:
        return bool(re.search(pattern, norm))

    if family == "UNSUPPORTED_OUT_OF_SCOPE":
        return True

    ai = family == "AI_ZDR_AND_WEIGHTS_LICENSE"

    # Cross-family smuggling check: non-AI clause must not smuggle prompt retention or model training rights
    if not ai and hit(
        r"\b(?:retain(?:s|ed|ing)?\s+(?:all\s+|customer\s+|client\s+)?(?:data|prompts?|inputs?|outputs?)(?:\s+indefinitely|\s+for\s+[1-9])|"
        r"indefinite\s+prompt\s+storage|prompt\s+retention)"
    ):
        return True

    if ai:
        # Strip benign isolated abuse/security log carveout (posture bounds check 0 vs <=30d separately)
        stripped = re.sub(
            r",?\s*\bexcept\s+(?:for\s+)?isolated\s+(?:abuse|security)(?:[-\s]monitoring)?\s+logs?\s+"
            r"(?:retained\s+)?(?:for\s+)?(?:up\s+to\s+)?\d+\s+(?:hours?|days?)(?=[.,;]|$)",
            "",
            norm,
        )
        stripped = re.sub(
            r"\b(?:may|can)\s+retain\s+(?:customer\s+)?(?:data|logs?|prompts?)\s+for\s+(?:up\s+to\s+)?(?:[1-9]|[12]\d|30)\s+days\s+solely\s+for\s+(?:abuse|security)(?:[-\s]monitoring)?\b",
            "retains isolated abuse logs",
            stripped,
        )
        # Strip benign buyer-protective opt-in / statutory requirements
        stripped = re.sub(
            r"\bunless\s+(?:expressly\s+)?(?:approved|consented\s+to|authorized)\s+in\s+writing\s+by\s+(?:the\s+)?customer\b",
            "",
            stripped,
        )
        stripped = re.sub(
            r"\bexcept\s+as\s+(?:expressly\s+)?required\s+by\s+(?:non[-\s]?waivable\s+|applicable\s+)?law\b",
            "",
            stripped,
        )
        # Strip benign routing requirement ("must be routed exclusively to ZDR endpoints")
        stripped = re.sub(r"\bmust\s+be\s+routed\s+exclusively\s+to\s+zdr\s+endpoints\b", "", stripped)
        if re.search(
            r"\b(?:unless|except|provided\s+(?:that\s+)?(?:provider|vendor)\s+may|no\s+duty|not\s+required|"
            r"subject\s+to|weeks?|months?|years?|for\s+pricing\s+only|their\s+own\s+logging\s+policies)\b"
            r"|\b(?:may|can)\s+(?:retain|log\s+and\s+retain|fall\s+back\s+to\s+upstream)\b"
            r"|\b(?:provider|vendor)\s+(?:exclusively\s+)?owns\s+(?:all\s+)?(?:model\s+)?outputs\b",
            stripped,
        ):
            return True
        return False

    if family == "PRECEDENCE_AND_UNILATERAL_MODIFICATION":
        bad_prec = hit(
            r"\b(?:sole\s+discretion|simply\s+by\s+posting|by\s+posting\s+(?:an?\s+)?(?:updated|revised)\s+version|"
            r"continued\s+use(?:(?!\b(?:not|never|no)\b)[^.;]){0,45}?\bconstitutes?\s+(?:binding\s+)?acceptance|"
            r"for\s+pricing\s+only|online\s+terms(?:\s+of\s+service)?\s+(?:shall\s+)?(?:prevail|control|govern|supersede))\b"
        )
        good_amend = hit(
            r"\b(?:mutually\s+signed\s+written\s+amendment|signed\s+written\s+amendment|mutual\s+written\s+agreement|"
            r"signed\s+amendment|written\s+agreement\s+signed\s+by\s+both\s+parties|effective\s+date)\b"
        )
        return bad_prec or (not good_amend)

    if family == "DPA_SUBPROCESSOR_AND_BREACH":
        breach_ok = hit(
            r"\b(?:provider|vendor|processor)\s+(?:shall|must|will)\s+notify\s+(?:the\s+)?(?:customer|client|controller)\b"
            r"[^.;]{0,110}?\bwithin\s+(?:[1-9]|[1-3]\d|4[0-8])\s+hours\s+of\s+(?:first\s+)?(?:discovery|awareness|becoming\s+aware)\b"
        )
        subproc_ok = (
            hit(r"\b(?:3[0-9]|[4-9]\d|\d{3,})\s+days(?:'|\s+prior)?\s+(?:prior\s+)?written\s+notice\b[^.;]*?\bsubprocessor")
            or hit(r"\bsubprocessors?\b[^.;]*?\b(?:3[0-9]|[4-9]\d|\d{3,})\s+days(?:'|\s+prior)?\s+(?:prior\s+)?written\s+notice\b")
        ) and hit(r"\b(?:customer|client|controller)\s+may\s+object\b|\bright\s+to\s+object\b|\bobjection\s+rights?\b")
        deletion_ok = hit(
            r"\b(?:shall|must|will)\s+(?:permanently\s+)?(?:delete|return)\b[^.;]*?\bwithin\s+(?:[1-9]|[12]\d|30)\s+days(?:\s+(?:of|after)\s+(?:termination|expiration))?\b"
        ) and not hit(r"\bmay\s+(?:permanently\s+)?delete\b")
        # Reject conflicting longer deletion or shorter subprocessor clocks
        bad_clocks = hit(r"\bwithin\s+(?:[4-9]\d|\d{3,})\s+days\s+(?:of|after)\s+(?:termination|expiration)\b") or hit(
            r"\b(?:[1-9]|1\d|2[0-9])\s+days(?:'|\s+prior)?\s+(?:prior\s+)?(?:written\s+|public\s+)?notice\b[^.;]*?\bsubprocessor"
        )
        return not (breach_ok and subproc_ok and deletion_ok) or bad_clocks

    if family == "LIABILITY_CAP_AND_SUPERCAP":
        mutual_cap_ok = hit(
            r"\beach\s+party(?:'s)?\s+aggregate\s+(?:cumulative\s+)?liability\b[^.;]+?\b(?:12\s+months|one\s+\(?1\)?\s+year|full\s+year)\b"
        )
        narrow_window_or_bad = hit(
            r"\b(?:fees\s+paid\s+(?:by\s+customer\s+)?(?:in|during)\s+the\s+\d+\s+days|"
            r"each\s+party\s+shall\s+be\s+liable\s+for\s+consequential|"
            r"not\s+excluded|remain\s+capped|subject\s+to\s+the\s+cap|"
            r"(?:provider|vendor)(?:'s)?\s+aggregate\s+(?:cumulative\s+)?liability)\b"
        )
        # Supercap sentence must actually exclude confidentiality/data/IP from the cap, without a later recapture
        recapture = hit(r"\b(?:cap\s+(?:shall\s+)?(?:still\s+|nevertheless\s+|also\s+)?(?:apply|applies|govern|governs)\s+to)\b")
        return (not mutual_cap_ok) or narrow_window_or_bad or recapture

    if family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        bad_offset = hit(
            r"\b(?:no\s+pro[-\s]?rata\s+refund|issue\s+no\s+refund|strictly\s+non[-\s]?refundable|"
            r"not\s+capped|without\s+cap|without\s+limit|in\s+its\s+sole\s+discretion|at\s+its\s+discretion|"
            r"then[-\s]?current\s+list\s+(?:prices?|rates?)|withhold\s+export|"
            r"(?:termination|cancellation)\s+fee|less\s+(?:a|an|any)|minus\s+(?:a|an|any)|"
            r"entire\s+refund\s+equals\s+zero)\b"
        )
        refund_to_customer = hit(
            r"\b(?:"
            r"(?:provider|vendor)\s+(?:shall|must|will)\s+(?:issue|pay|provide|remit)\s+a\s+pro[-\s]?rata\s+refund[^.;]*?\bto\s+(?:the\s+)?customer\b|"
            r"customer\s+(?:shall|must|will)\s+receive\s+a\s+pro[-\s]?rata\s+refund\b[^.;]*?\b(?:upon|for|on)\s+(?:provider|vendor)(?:'s)?\s+uncured\s+material\s+breach|"
            r"pro[-\s]?rata\s+refund\s+of\s+prepaid\s+(?:unused\s+)?fees\s+(?:upon|on)\s+(?:provider(?:'s)?\s+)?uncured\s+material\s+breach"
            r")"
        )
        mentions_refund_or_prepaid = hit(r"\b(?:refund\w*|prepaid|material\s+breach|withhold\s+export)\b")
        reversed_payer = hit(r"\bcustomer\s+(?:shall|must|will)\s+(?:issue|pay|provide|remit)\s+a\s+pro[-\s]?rata\s+refund\s+to\s+(?:provider|vendor)\b")
        return bad_offset or (mentions_refund_or_prepaid and not refund_to_customer) or reversed_payer

    if family == "NDA_RESIDUALS_AND_SURVIVAL":
        bad_nda = hit(
            r"\b(?:may\s+(?:nevertheless\s+|freely\s+|still\s+)?(?:use\s+and\s+)?commercialize|"
            r"without\s+prior\s+(?:written\s+)?notice|optional\s+prior\s+(?:written\s+)?notice|"
            r"may\s+elect\s+whether\s+to\s+notify)\b"
        )
        # Reject artificial cap tacked onto trade secret protection ("so long as they remain trade secrets, up to a maximum of three years")
        capped_ts = hit(
            r"\btrade\s+secrets?\b[^.;]{0,90}?\b(?:up\s+to\s+a\s+maximum\s+of|not\s+to\s+exceed|for\s+at\s+most|expire\s+after)\s+(?:\w+\s+){0,2}(?:months?|years?)\b"
        )
        ongoing_ts = hit(
            r"\b(?:so\s+long\s+as|as\s+long\s+as|while)\s+(?:they\s+remain|it\s+remains|such\s+information\s+remains|trade\s+secrets?\s+remain)\s+(?:a\s+)?trade\s+secrets?\b"
        )
        return bad_nda or capped_ts or (not ongoing_ts)

    if family == "SLA_AND_UPTIME_CREDITS":
        bad_sla = hit(
            r"\b(?:does\s+not\s+guarantee|endeavors?\s+to\s+provide|aspires?\s+to|commercially\s+reasonable\s+efforts\s+to\s+maintain|"
            r"target\s+of\s+90%|90%\s+monthly\s+uptime|"
            r"capped\s+at\s+(?:10|15)%|within\s+(?:[1-9]|1[0-4])\s+(?:business\s+|calendar\s+)?days[^.;]{0,75}?\bforfeit\w*|"
            r"sole\s+and\s+exclusive\s+remedy[^.;]{0,70}?\bbarring\s+termination)\b"
        )
        good_sla = hit(
            r"\b(?:provider|vendor)\s+(?:guarantees|commits\s+to|shall\s+maintain|shall\s+provide)\s+(?:a\s+)?(?:at\s+least\s+)?(?:99\.9\d*|100)\s*%\s+monthly\s+(?:uptime|availability)\b"
        ) or hit(r"\bbacked\s+by\s+a\s+(?:99\.9\d*|100)\s*%\s+monthly\s+uptime\s+sla\b") or hit(
            r"\bsubject\s+to\s+a\s+(?:99\.9\d*|100)\s*%\s+monthly\s+uptime\s+sla\b"
        )
        return bad_sla or (not good_sla)

    if family == "OUTPUT_AND_BENCHMARK_RIGHTS":
        # Whether the original required an assignment is checked separately
        # against both spans in Gate 3. Never infer an ownership requirement
        # solely from a buyer's right to report comparative measurements.
        return not publication_right_span(text) or (ownership_in_scope(text) and not customer_owns_outputs(text))

    return True
