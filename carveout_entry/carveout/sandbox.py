"""Isolated 3-tool stateful audit sandbox (`list_bundle`, `read_span`, `run_python`).

Security & Evaluation Invariants:
1. Bundle documents live strictly in parent-process memory (`dict[str, str]`).
2. `run_python` executes in an empty temporary directory under `python -I` with
   stripped environment variables, blocked network sockets, and filesystem `open`
   jailed strictly inside the empty scratch directory — so Python code can do
   exact `Decimal` / `datetime` / `fractions` / set math, yet CANNOT bypass
   `read_span` or inspect host files/credentials.
3. Every `read_span` call logs exact `(doc, start_line, end_line)` intervals so
   `carveout.verifier` proves the policy actually read every span it cites.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from carveout.schemas import sha256_text


MAX_SANDBOX_TURNS = 16
MAX_LINES_PER_READ = 200
PYTHON_TIMEOUT_SECONDS = 4.0
MAX_STDOUT_CHARS = 8192

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_bundle",
            "description": (
                "List all documents in the policy & wire bundle with line counts, "
                "short SHA-256 digests, and section line ranges (or JSON/HAR metadata)."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_span",
            "description": (
                "Read 1-indexed inclusive line range [start_line, end_line] from a "
                "bundle document (up to 160 lines per call). Every cited quote in your "
                "final audit MUST come from lines read with read_span."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc": {"type": "string", "description": "Exact document filename from list_bundle()."},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["doc", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute isolated Python 3 code for exact Decimal SLA payout math, "
                "ISO calendar renewal/clawback arithmetic, or tracker set diffs. "
                "Standard math/date/json libraries are available; bundle files and "
                "network are not accessible inside run_python."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Self-contained Python snippet printing results to stdout."}
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
]


# Jail prelude executed inside `python -I -c` before `exec(user_code)`:
# blocks sockets, subprocess spawning, and any path access outside `SCRATCH_ROOT`.
_JAILED_RUNNER_PRELUDE = r"""
import builtins
import io
import os
import pathlib
import socket
import sys

_SCRATCH_ROOT = os.path.realpath(os.getcwd())

def _blocked_net(*_a, **_kw):
    raise RuntimeError("CarveoutSandbox: network access is disabled inside run_python.")

socket.socket = _blocked_net
socket.create_connection = _blocked_net
socket.getaddrinfo = _blocked_net

_orig_open = builtins.open

def _safe_open(file, mode="r", *args, **kwargs):
    if isinstance(file, int):
        raise PermissionError("CarveoutSandbox: raw file descriptor open is disabled.")
    target = os.path.realpath(os.fspath(file))
    if target != _SCRATCH_ROOT and not target.startswith(_SCRATCH_ROOT + os.sep):
        raise PermissionError(
            "CarveoutSandbox: filesystem access outside isolated scratch dir is forbidden; use read_span()."
        )
    return _orig_open(file, mode, *args, **kwargs)

builtins.open = _safe_open
io.open = _safe_open

def _blocked_os(*_a, **_kw):
    raise PermissionError("CarveoutSandbox: process/filesystem escape calls are disabled.")

for _fn in ("system", "popen", "fork", "forkpty", "kill", "killpg", "listdir", "scandir", "walk", "chdir", "chroot"):
    if hasattr(os, _fn):
        setattr(os, _fn, _blocked_os)

_user_code = sys.stdin.read()
_ns = {"__name__": "__main__"}
exec(compile(_user_code, "<run_python>", "exec"), _ns, _ns)
"""


@dataclass(frozen=True)
class ReadSpanRecord:
    turn: int
    doc: str
    start_line: int
    end_line: int


@dataclass
class CarveoutSandbox:
    """Stateful per-episode 3-tool environment with turn accounting and read provenance."""

    bundle: dict[str, str]
    max_turns: int = MAX_SANDBOX_TURNS
    max_lines_per_read: int = MAX_LINES_PER_READ
    python_timeout_s: float = PYTHON_TIMEOUT_SECONDS
    turns_used: int = 0
    read_records: list[ReadSpanRecord] = field(default_factory=list)
    tool_history: list[dict[str, Any]] = field(default_factory=list)

    def _check_turn_budget(self) -> str | None:
        if self.turns_used >= self.max_turns:
            return json.dumps(
                {
                    "error": f"Turn budget exhausted ({self.max_turns} max tool turns). Emit final JSON audit now."
                }
            )
        return None

    def step_tool(self, name: str, arguments: dict[str, Any] | str) -> str:
        """Dispatch a tool call, incrementing `turns_used` and recording provenance."""
        err = self._check_turn_budget()
        if err is not None:
            return err

        self.turns_used += 1
        if isinstance(arguments, str):
            try:
                parsed_args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                out = json.dumps({"error": f"Invalid JSON tool arguments: {exc}"})
                self.tool_history.append({"turn": self.turns_used, "tool": name, "args": arguments, "output": out})
                return out
        elif isinstance(arguments, dict):
            parsed_args = arguments
        else:
            parsed_args = {}

        if name == "list_bundle":
            out = self.list_bundle()
        elif name == "read_span":
            out = self.read_span(
                doc=str(parsed_args.get("doc", "")),
                start_line=int(parsed_args.get("start_line", 1)),
                end_line=int(parsed_args.get("end_line", 1)),
            )
        elif name == "run_python":
            out = self.run_python(code=str(parsed_args.get("code", "")))
        else:
            out = json.dumps({"error": f"Unknown tool {name!r}; allowed: list_bundle, read_span, run_python"})

        self.tool_history.append({"turn": self.turns_used, "tool": name, "args": parsed_args, "output": out})
        return out

    def list_bundle(self) -> str:
        docs_meta: list[dict[str, Any]] = []
        for doc_name in sorted(self.bundle):
            content = self.bundle[doc_name]
            lines = content.splitlines()
            total_lines = max(len(lines), 1)
            entry: dict[str, Any] = {
                "doc": doc_name,
                "lines": total_lines,
                "sha256": sha256_text(content)[:16],
            }
            if doc_name.endswith(".json"):
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict):
                        overview: dict[str, Any] = {}
                        if "consent_click_ts_ms" in parsed:
                            overview["consent_click_ts_ms"] = parsed["consent_click_ts_ms"]
                        har_entries = parsed.get("log", {}).get("entries")
                        if isinstance(har_entries, list):
                            overview["har_entries"] = len(har_entries)
                        entry["json"] = overview
                except json.JSONDecodeError:
                    pass
            else:
                raw_hits: list[tuple[int, int, str]] = []
                for idx, line in enumerate(lines, start=1):
                    m = _HEADING_RE.match(line)
                    if m and len(m.group(1)) <= 2:
                        raw_hits.append((idx, len(m.group(1)), m.group(2)))
                sections: list[str] = []
                for i, (line_no, _level, title) in enumerate(raw_hits[:14]):
                    end_no = raw_hits[i + 1][0] - 1 if i + 1 < len(raw_hits) else total_lines
                    sections.append(f"L{line_no}-{max(line_no, end_no)}: {title[:60]}")
                entry["sections"] = sections
            docs_meta.append(entry)
        return json.dumps({"docs": docs_meta}, ensure_ascii=False, separators=(",", ":"))

    def read_span(self, doc: str, start_line: int, end_line: int) -> str:
        if doc not in self.bundle:
            return json.dumps(
                {
                    "error": f"Document {doc!r} not in bundle. Available: {sorted(self.bundle)}"
                }
            )
        lines = self.bundle[doc].splitlines()
        total = len(lines)
        if total == 0:
            return json.dumps({"doc": doc, "start_line": 1, "end_line": 1, "content": ""})

        try:
            s = max(1, int(start_line))
            e = max(s, int(end_line))
        except (TypeError, ValueError):
            return json.dumps({"error": "start_line and end_line must be positive integers"})

        if s > total:
            return json.dumps({"error": f"start_line {s} exceeds document length ({total} lines)."})

        truncated = False
        if e - s + 1 > self.max_lines_per_read:
            e = s + self.max_lines_per_read - 1
            truncated = True
        e = min(e, total)

        self.read_records.append(
            ReadSpanRecord(turn=self.turns_used, doc=doc, start_line=s, end_line=e)
        )
        numbered = "\n".join(f"L{ln:04d}: {lines[ln - 1]}" for ln in range(s, e + 1))
        payload: dict[str, Any] = {
            "doc": doc,
            "start_line": s,
            "end_line": e,
            "total_lines": total,
            "content": numbered,
        }
        if truncated:
            payload["note"] = f"Clamped to {self.max_lines_per_read} lines; call read_span again for lines > {e}."
        return json.dumps(payload, ensure_ascii=False)

    def run_python(self, code: str) -> str:
        if not code or not code.strip():
            return json.dumps({"returncode": 0, "stdout": "", "stderr": ""})

        with tempfile.TemporaryDirectory(prefix="carveout_py_") as tmpdir:
            clean_env = {
                "PATH": "/usr/bin:/bin",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "NO_PROXY": "*",
                "LANG": "C.UTF-8",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", _JAILED_RUNNER_PRELUDE],
                    input=code,
                    capture_output=True,
                    text=True,
                    cwd=Path(tmpdir),
                    env=clean_env,
                    timeout=self.python_timeout_s,
                    check=False,
                )
                stdout = proc.stdout[:MAX_STDOUT_CHARS]
                stderr = proc.stderr[:MAX_STDOUT_CHARS]
                return json.dumps(
                    {
                        "returncode": proc.returncode,
                        "stdout": stdout,
                        "stderr": stderr,
                    },
                    ensure_ascii=False,
                )
            except subprocess.TimeoutExpired:
                return json.dumps(
                    {
                        "returncode": 124,
                        "stdout": "",
                        "stderr": f"Execution timed out after {self.python_timeout_s}s.",
                    }
                )

    def has_read_overlap(self, doc: str, start_line: int, end_line: int, *, min_overlap_lines: int = 1) -> bool:
        """Return True iff `read_records` read at least `min_overlap_lines` of `[start_line, end_line]`."""
        overlap = 0
        covered: set[int] = set()
        for rec in self.read_records:
            if rec.doc != doc:
                continue
            lo = max(start_line, rec.start_line)
            hi = min(end_line, rec.end_line)
            if lo <= hi:
                covered.update(range(lo, hi + 1))
        overlap = len(covered)
        return overlap >= min_overlap_lines


_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FUNC_TAG_RE = re.compile(r"<function_call>\s*(\{.*?\})\s*</function_call>", re.DOTALL)
_INKLING2_NATIVE_CALL_RE = re.compile(
    r"<\|content_invoke_tool_json\|>\s*(\{.*?\})\s*<\|end_message\|>",
    re.DOTALL,
)
_INKLING_XML_CALL_RE = re.compile(
    r"<(?:invoke|tool_use|call)\s+name=[\"'](list_bundle|read_span|run_python)[\"'][^>]*>(.*?)</(?:invoke|tool_use|call)>",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(r"<(?:parameter|arg|param)\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</(?:parameter|arg|param)>", re.DOTALL)
_INKLING2_TEXT_SEG_RE = re.compile(r"<\|content_text\|>(.*?)<\|end_message\|>", re.DOTALL)
_INKLING2_THINK_SEG_RE = re.compile(r"<\|content_thinking\|>(.*?)<\|end_message\|>", re.DOTALL)
_ALLOWED_TOOL_NAMES = frozenset({"list_bundle", "read_span", "run_python"})


_DRIFTED_TOOL_HEAD_RE = re.compile(r"^\s*(list_bundle|read_span|run_python)\b(.*)$", re.DOTALL)


def _try_parse_drifted_tool_segment(seg_body: str, call_idx: int) -> dict[str, Any] | None:
    """Recover `<|message_model|>list_bundle()}` or `read_span({...})` when `<|content_invoke_tool_json|>` is omitted."""
    m = _DRIFTED_TOOL_HEAD_RE.match(seg_body.strip())
    if not m:
        return None
    name, rest = m.group(1), m.group(2).strip()
    if name == "list_bundle":
        return {
            "id": f"call_{call_idx}",
            "type": "function",
            "function": {"name": "list_bundle", "arguments": {}},
        }
    brace_start = rest.find("{")
    brace_end = rest.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        try:
            obj = json.loads(rest[brace_start : brace_end + 1])
            if isinstance(obj, dict):
                args_obj = obj.get("args", obj.get("arguments", obj))
                if isinstance(args_obj, str):
                    args_obj = json.loads(args_obj) if args_obj.strip() else {}
                if isinstance(args_obj, dict):
                    args_clean = {k: v for k, v in args_obj.items() if k != "name"}
                    return {
                        "id": f"call_{call_idx}",
                        "type": "function",
                        "function": {"name": name, "arguments": args_clean},
                    }
        except json.JSONDecodeError:
            pass
    return None


def parse_inkling2_raw_turn(raw_text: str) -> dict[str, Any]:
    """Parse raw (`skip_special_tokens=False`) Inkling-2 output into structured assistant turn.

    Handles all `<|message_model|>` segment variants observed in live B200 rollouts:
    - `<|content_thinking|>...` (closed by `<|end_message|>` or truncated)
    - `tool_name<|content_invoke_tool_json|>{"name": ..., "args": ...}`
    - `<|message_model|>list_bundle()}` / `read_span({...})` (omitted `<|content_invoke_tool_json|>`)
    - `<|content_text|>...` (closed by `<|end_message|>` or truncated at `max_new_tokens`)
    - `<|message_model|>```json...```<|end_message|>` (omitted `<|content_text|>` alongside non-empty thinking)
    """
    clean = raw_text.replace("<|content_model_end_sampling|>", "").strip()
    if "<|message_model|>" not in clean and "<|content_" not in clean:
        return {"role": "assistant", "content": clean}

    thoughts: list[str] = []
    texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    raw_segments = clean.split("<|message_model|>") if "<|message_model|>" in clean else [clean]
    for raw_seg in raw_segments:
        seg = raw_seg.split("<|end_message|>", 1)[0].strip()
        if not seg:
            continue

        if "<|content_invoke_tool_json|>" in seg:
            json_part = seg.split("<|content_invoke_tool_json|>", 1)[1].strip()
            b_start, b_end = json_part.find("{"), json_part.rfind("}")
            if b_start != -1 and b_end > b_start:
                payload: Any = None
                try:
                    payload = json.loads(json_part[b_start : b_end + 1])
                except json.JSONDecodeError:
                    # Recover when `<|content_invoke_tool_json|>{"name":"json","args":{"axis":...}`
                    # omits the outer tool-envelope closing brace while inner audit JSON is complete:
                    decoder = json.JSONDecoder()
                    scan_pos = b_start
                    while scan_pos != -1:
                        try:
                            cand_obj, _ = decoder.raw_decode(json_part[scan_pos:])
                            if isinstance(cand_obj, dict) and ("status" in cand_obj or "witness" in cand_obj):
                                payload = cand_obj
                                break
                        except json.JSONDecodeError:
                            pass
                        scan_pos = json_part.find("{", scan_pos + 1)

                if isinstance(payload, dict):
                    if "status" in payload or "witness" in payload:
                        texts.append(json.dumps(payload))
                        continue
                    raw_args = payload.get("args", payload.get("arguments", {}))
                    if isinstance(raw_args, str) and raw_args.strip().startswith("{"):
                        try:
                            raw_args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            pass
                    if isinstance(raw_args, dict) and ("status" in raw_args or "witness" in raw_args):
                        texts.append(json.dumps(raw_args))
                        continue
                    if isinstance(payload.get("name"), str) and payload["name"].strip():
                        tool_calls.append(
                            {
                                "id": f"call_{len(tool_calls) + 1}",
                                "type": "function",
                                "function": {
                                    "name": str(payload["name"]).strip(),
                                    "arguments": raw_args if isinstance(raw_args, dict) else {},
                                },
                            }
                        )
                        continue

        if seg.startswith("<|content_thinking|>"):
            t_body = seg[len("<|content_thinking|>") :].strip()
            if t_body:
                thoughts.append(t_body)
            continue

        if seg.startswith("<|content_text|>"):
            c_body = seg[len("<|content_text|>") :].strip()
            if c_body:
                drifted = _try_parse_drifted_tool_segment(c_body, len(tool_calls) + 1)
                if drifted is not None and "```json" not in c_body and '"witness"' not in c_body:
                    tool_calls.append(drifted)
                else:
                    texts.append(c_body)
            continue

        # Bare `<|message_model|>...` segment with no `<|content_*|>` tag:
        stripped = re.sub(r"<\|[^|>]+\|>", " ", seg).strip()
        if not stripped:
            continue
        drifted = _try_parse_drifted_tool_segment(stripped, len(tool_calls) + 1)
        if drifted is not None and "```json" not in stripped and '"witness"' not in stripped:
            tool_calls.append(drifted)
        else:
            texts.append(stripped)

    if not texts and not tool_calls and thoughts:
        # Recover when Inkling-2 emits its final fenced or raw JSON audit payload at the tail of
        # `<|content_thinking|>` without opening a separate `<|message_model|><|content_text|>` segment:
        joined_thought = "\n".join(thoughts)
        if "```" in joined_thought:
            texts.append(joined_thought)
        elif '"status"' in joined_thought or '"witness"' in joined_thought:
            decoder = json.JSONDecoder()
            pos = joined_thought.rfind("{")
            while pos != -1:
                try:
                    cand_obj, _ = decoder.raw_decode(joined_thought[pos:])
                    if isinstance(cand_obj, dict) and ("status" in cand_obj or "witness" in cand_obj):
                        texts.append(json.dumps(cand_obj))
                        break
                except json.JSONDecodeError:
                    pass
                pos = joined_thought.rfind("{", 0, pos)

    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(texts) if texts else "",
    }
    if thoughts:
        msg["reasoning_content"] = "\n".join(thoughts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


_MINISTRAL3_TC_RE = re.compile(
    r"\[TOOL_CALLS\]\s*([A-Za-z0-9_]+)\s*\[ARGS\]\s*(\{.*?\})(?=\s*(?:\[TOOL_CALLS\]|</s>|$))",
    re.DOTALL,
)


def parse_ministral3_raw_turn(raw_text: str) -> dict[str, Any]:
    """Parse Ministral-3 Tekken `[TOOL_CALLS]name[ARGS]{...}` output with 9-char alphanumeric call IDs."""
    prefix = raw_text.split("[TOOL_CALLS]", 1)[0]
    clean_prefix = re.sub(r"</?s>|<pad>|\[/?INST\]", "", prefix).strip()
    tool_calls: list[dict[str, Any]] = []
    for idx, m in enumerate(_MINISTRAL3_TC_RE.finditer(raw_text)):
        try:
            args_obj = json.loads(m.group(2))
        except json.JSONDecodeError:
            args_obj = {}
        tool_calls.append(
            {
                "id": f"m3call{idx + 1:03d}",
                "type": "function",
                "function": {
                    "name": m.group(1).strip(),
                    "arguments": args_obj if isinstance(args_obj, dict) else {},
                },
            }
        )
    msg: dict[str, Any] = {"role": "assistant", "content": clean_prefix}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def extract_tool_calls_from_message(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Support OpenAI `tool_calls`, Inkling-2 `<|content_invoke_tool_json|>`, and `<tool_call>` tags."""
    native = message.get("tool_calls") or []
    extracted: list[dict[str, Any]] = []
    for idx, tc in enumerate(native):
        fn = tc.get("function", tc)
        extracted.append(
            {
                "id": tc.get("id") or f"call_{idx}",
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", fn.get("args", {})),
            }
        )
    if extracted:
        return extracted

    content = message.get("content") or ""
    if not isinstance(content, str) or not content.strip():
        return extracted

    for idx, m in enumerate(_INKLING2_NATIVE_CALL_RE.finditer(content)):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                extracted.append(
                    {
                        "id": f"ink_call_{idx}",
                        "name": str(obj["name"]),
                        "arguments": obj.get("args", obj.get("arguments", {})),
                    }
                )
        except json.JSONDecodeError:
            continue
    if extracted:
        return extracted

    for pattern in (_TOOL_TAG_RE, _FUNC_TAG_RE):
        for idx, m in enumerate(pattern.finditer(content)):
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and "name" in obj:
                    extracted.append(
                        {
                            "id": f"tag_call_{idx}",
                            "name": str(obj["name"]),
                            "arguments": obj.get("arguments", {}),
                        }
                    )
            except json.JSONDecodeError:
                continue
    if extracted:
        return extracted

    # Native Inkling-2 XML parameter blocks (so Base Inkling-2-Mini gets fair tool execution):
    for idx, m in enumerate(_INKLING_XML_CALL_RE.finditer(content)):
        t_name = m.group(1)
        body = m.group(2).strip()
        args_dict: dict[str, Any] = {}
        if body.startswith("{") and body.endswith("}"):
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    args_dict = parsed
            except json.JSONDecodeError:
                pass
        if not args_dict:
            for pm in _XML_PARAM_RE.finditer(body):
                k, raw_v = pm.group(1), pm.group(2).strip()
                if k in {"start_line", "end_line"} and raw_v.isdigit():
                    args_dict[k] = int(raw_v)
                else:
                    args_dict[k] = raw_v
        extracted.append({"id": f"xml_call_{idx}", "name": t_name, "arguments": args_dict})
    if extracted:
        return extracted

    # Bare or `<|content_xml|>` JSON tool call emitted by base models (`{"name": "list_bundle", "arguments": {}}`):
    if "<|content_" in content or '"name"' in content:
        for idx, cand in enumerate(re.finditer(r"\{[^{}]*\"name\"\s*:\s*\"(list_bundle|read_span|run_python)\".*\}", content, re.DOTALL)):
            raw_json = cand.group(0)
            try:
                obj = json.loads(raw_json)
                if isinstance(obj, dict) and obj.get("name") in _ALLOWED_TOOL_NAMES and "witness" not in obj:
                    extracted.append(
                        {
                            "id": f"json_call_{idx}",
                            "name": str(obj["name"]),
                            "arguments": obj.get("arguments", obj.get("parameters", {})),
                        }
                    )
                    break
            except json.JSONDecodeError:
                continue

    return extracted
