#!/usr/bin/env python3
"""Render clean, artifact-free 1080p ElevenLabs-narrated founder walkthrough video.

Features:
- 8-scene narrative arc combining bespoke 1920x1080 HTML/SVG motion graphics
  (Scenes 1, 2, 3, 6, 7, 8) and live Playwright Chrome UI captures against an
  isolated local carveout.web_api server on an ephemeral port (Scenes 4, 5).
- Zero fake cursors, zero lower-third banners, zero synthetic mux.com overlays.
- ElevenLabs voice synthesis cached by SHA-256 in system temp cache dir,
  two-pass -16 LUFS loudnorm, 0.25s lead-in + 0.55s tail breath per scene,
  and sentence-synced WebVTT captions from character-level alignment timestamps.
- Supports `--refresh-speedups` to refresh live manifests + speedup_metrics.json,
  update Scene 7 narration/bars, and re-render in < 30 seconds via scene caching.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request
import uuid
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from playwright.sync_api import Page, sync_playwright  # noqa: E402

from scripts.halo_metrics_loader import DEFAULT_SPEEDUPS_PATH, write_speedup_metrics  # noqa: E402
from scripts.outbound_security_audit import _load_live_env_secret_values, scan_text_blob  # noqa: E402

VIDEO_DIR = REPO_ROOT / "artifacts" / "demo_video"
AUDITED_COPY_PATH = VIDEO_DIR / "audited_copy_bundle.json"
LEGACY_MASTER_MP4_PATH = VIDEO_DIR / "litil_clause_check_founder_walkthrough_1080p_master.mp4"
GITSAFE_MP4_PATH = VIDEO_DIR / "litil_clause_check_walkthrough_1080p.mp4"
VTT_PATH = VIDEO_DIR / "litil_clause_check_walkthrough_1080p.vtt"
POSTER_PATH = VIDEO_DIR / "litil_clause_check_poster_1080p.png"
RECEIPT_PATH = VIDEO_DIR / "founder_walkthrough_receipt.json"

MAX_GITSAFE_BYTES = 9_000_000
FPS = 30
LEAD_IN_S = 0.25
TAIL_BREATH_S = 0.55

DEFAULT_VOICE_ID = "TX3LPaxmHKxFdv7VOQHJ"  # Liam - confident American founder
DEFAULT_MODEL_ID = "eleven_multilingual_v2"
VOICE_SETTINGS = {
    "stability": 0.52,
    "similarity_boost": 0.78,
    "style": 0.15,
    "use_speaker_boost": True,
}

TEMPLATE_VERSION = "founder_walkthrough_v4"

LITIL_MARK_SVG = """<svg width="34" height="34" viewBox="0 0 486 487" fill="currentColor" aria-hidden="true">
  <path d="M0 0H486V57H272V487H213V57H0V0Z" />
  <rect x="0" y="108" width="59" height="379" />
  <rect x="106" y="108" width="59" height="79" />
  <rect x="106" y="229" width="59" height="258" />
  <rect x="320" y="108" width="59" height="79" />
  <rect x="320" y="229" width="59" height="258" />
  <rect x="427" y="108" width="59" height="379" />
</svg>"""


def _resolve_bin(name: str, fallback: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    if Path(fallback).exists():
        return fallback
    raise RuntimeError(f"Required binary {name!r} not found")


def _load_elevenlabs_key() -> str:
    val = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if val:
        return val
    for env_file in (
        Path.home() / ".config" / "litil-bench" / "elevenlabs.env",
        REPO_ROOT / ".env",
    ):
        if env_file.is_file():
            for raw in env_file.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if line.startswith("export "):
                    line = line[7:].strip()
                if line.startswith("ELEVENLABS_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("'\"")
    raise RuntimeError("ELEVENLABS_API_KEY not found in env or ~/.config/litil-bench/elevenlabs.env")


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    p = -2.0 * t + 2.0
    return 1.0 - (p * p * p) / 2.0


def _fmt_vtt_ts(seconds: float) -> str:
    s = max(0.0, seconds)
    hh = int(s // 3600)
    mm = int((s % 3600) // 60)
    rem = s - hh * 3600 - mm * 60
    whole = int(rem)
    ms = int(round((rem - whole) * 1000.0))
    if ms >= 1000:
        whole += 1
        ms -= 1000
    return f"{hh:02d}:{mm:02d}:{whole:02d}.{ms:03d}"


def _probe_duration(ffprobe_bin: str, media_path: Path) -> float:
    out = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return float(out)


def _split_caption_sentences(text: str, max_chars: int = 104) -> list[tuple[int, int, str]]:
    """Split narration text into balanced, readable (start_idx, end_idx, substring) caption spans without orphan words or split numbers."""
    spans: list[tuple[int, int, str]] = []
    for m in re.finditer(r"(?:[^.!?]|[.!?](?!\s|$))+(?:[.!?]+(?=\s|$)|$)", text):
        raw = m.group(0)
        s0 = m.start()
        stripped = raw.strip()
        if not stripped:
            continue
        lead_ws = len(raw) - len(raw.lstrip())
        base_idx = s0 + lead_ws
        if len(stripped) <= max_chars:
            spans.append((base_idx, base_idx + len(stripped), stripped))
            continue

        # Balanced multi-way split at spaces/commas without breaking number+unit pairs or leaving <3-word orphans
        n_parts = max(2, math.ceil(len(stripped) / 86.0))
        space_positions = [sm.start() for sm in re.finditer(r" ", stripped)]
        cuts: list[int] = [0]
        for p_idx in range(1, n_parts):
            ideal = int(round((p_idx / n_parts) * len(stripped)))
            best_pos = None
            best_score = 1e9
            for sp in space_positions:
                if sp - cuts[-1] < 22 or len(stripped) - (sp + 1) < 22:
                    continue
                left_seg = stripped[cuts[-1] : sp]
                right_rem = stripped[sp + 1 :]
                if len(left_seg.split()) < 3 or len(right_rem.split()) < 3:
                    continue
                # Never split right after a bare number (e.g. "198.5" | "million", "66.30" | "times")
                last_tok = left_seg.rsplit(" ", 1)[-1]
                if re.fullmatch(r"\d+(?:\.\d+)?", last_tok):
                    continue
                dist = abs(sp - ideal)
                punct_bonus = -14 if left_seg.endswith((",", ";", ":")) else 0
                score = dist + punct_bonus
                if score < best_score:
                    best_score = score
                    best_pos = sp
            if best_pos is not None:
                cuts.append(best_pos + 1)
        cuts.append(len(stripped))
        for a, b in zip(cuts, cuts[1:]):
            seg = stripped[a:b].strip()
            if seg:
                off_a = a + (len(stripped[a:b]) - len(stripped[a:b].lstrip()))
                spans.append((base_idx + off_a, base_idx + off_a + len(seg), seg))
    return spans


def synthesize_elevenlabs_scene(
    *,
    el_api_key: str,
    voice_id: str,
    model_id: str,
    text: str,
    cache_dir: Path,
) -> tuple[Path, dict[str, Any] | None, int, bool]:
    """Synthesize or load cached ElevenLabs MP3 + character alignment timestamps."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_payload = json.dumps(
        {
            "voice_id": voice_id,
            "model_id": model_id,
            "voice_settings": VOICE_SETTINGS,
            "text": text,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
    mp3_path = cache_dir / f"{digest}.mp3"
    align_path = cache_dir / f"{digest}.align.json"

    if mp3_path.is_file() and mp3_path.stat().st_size > 1000 and align_path.is_file():
        align_data = json.loads(align_path.read_text(encoding="utf-8"))
        return mp3_path, align_data, 0, True

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps"
    body = {
        "text": text,
        "model_id": model_id,
        "voice_settings": VOICE_SETTINGS,
        "output_format": "mp3_44100_192",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "xi-api-key": el_api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        res = json.loads(resp.read().decode("utf-8"))

    audio_b64 = res.get("audio_base64")
    if not audio_b64:
        raise RuntimeError(f"ElevenLabs missing audio_base64 in response keys={list(res.keys())}")
    mp3_path.write_bytes(base64.b64decode(audio_b64))
    align_data = res.get("alignment") or res.get("normalized_alignment")
    align_path.write_text(json.dumps(align_data or {}), encoding="utf-8")
    return mp3_path, align_data, len(text), False


def transcribe_mp3_scribe_v1(
    *,
    el_api_key: str,
    mp3_path: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    """Run or load cached ElevenLabs scribe_v1 word-timestamp transcription on a synthesized scene MP3."""
    scribe_path = cache_dir / f"{mp3_path.stem}.scribe.json"
    if scribe_path.is_file() and scribe_path.stat().st_size > 100:
        return json.loads(scribe_path.read_text(encoding="utf-8"))

    boundary = f"----LitilSceneScribe{uuid.uuid4().hex}"
    audio_bytes = mp3_path.read_bytes()
    parts: list[bytes] = []
    for k, v in (("model_id", "scribe_v1"), ("language_code", "eng"), ("timestamps_granularity", "word")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{mp3_path.name}"\r\nContent-Type: audio/mpeg\r\n\r\n'.encode("utf-8")
        + audio_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    req = urllib.request.Request(
        "https://api.elevenlabs.io/v1/speech-to-text",
        data=b"".join(parts),
        headers={
            "xi-api-key": el_api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        stt = json.loads(resp.read().decode("utf-8"))
    scribe_path.write_text(json.dumps(stt, indent=2), encoding="utf-8")
    return stt


_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

_ONES_TEENS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_TENS_WORDS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _int_to_words(n: int) -> str:
    if n < 0 or n >= 1000:
        return str(n)
    if n < 20:
        return _ONES_TEENS[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS_WORDS[t] if r == 0 else f"{_TENS_WORDS[t]}-{_ONES_TEENS[r]}"
    h, rem = divmod(n, 100)
    return f"{_ONES_TEENS[h]} hundred" if rem == 0 else f"{_ONES_TEENS[h]} hundred {_int_to_words(rem)}"


def _decimal_to_spoken(raw_num: str) -> str:
    if "." not in raw_num:
        return _int_to_words(int(raw_num)) if raw_num.isdigit() else raw_num
    whole_s, frac = raw_num.split(".", 1)
    whole_w = _int_to_words(int(whole_s)) if whole_s.isdigit() else whole_s
    frac_w = " ".join(_DIGIT_WORDS.get(ch, ch) for ch in frac)
    return f"{whole_w} point {frac_w}"


def _build_tts_text(voiceover: str) -> str:
    """Convert display/caption voiceover text into natural ElevenLabs phonetic TTS text without altering sentence count."""
    s = str(voiceover).strip()
    s = re.sub(r"\bLitil\b", "Little", s, flags=re.IGNORECASE)
    s = re.sub(r"\bBaseten\b", "Base-ten", s)
    s = re.sub(r"\bQwen3-8B\b", "Qwen Three eight-billion", s)
    s = re.sub(r"\bQwen3-4B\b", "Qwen Three four-billion", s)
    s = re.sub(r"\bMinistral-3-8B\b", "Min-iss-trahl 3, 8 B", s)
    s = re.sub(r"\bMistral\b", "Miss-trahl", s)
    s = re.sub(r"\bMuse-Glimmer-30B\b", "Muse Glimmer thirty-billion", s)
    s = re.sub(r"\bMuse-30B\b", "Muse Glimmer thirty-billion", s)
    s = re.sub(r"\bInkling-2-Mini\b", "Inkling Two-Mini", s)
    s = re.sub(r"\bGPT-OSS\b", "G P T O S S", s)
    s = re.sub(r"\b3-GPU\b", "three-GPU", s)
    s = re.sub(r"\bH200\b", "H two-hundred", s)
    s = re.sub(r"carveout\.lovable\.app", "carve-out, dot lovable, dot app", s, flags=re.IGNORECASE)

    def _repl_mult(m: re.Match[str]) -> str:
        raw_num = m.group(1)
        if "." in raw_num:
            return f"{_decimal_to_spoken(raw_num)} times"
        return f"{raw_num} times"

    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:x\b|times\b)", _repl_mult, s)

    def _repl_dec_unit(m: re.Match[str]) -> str:
        return _decimal_to_spoken(f"{m.group(1)}.{m.group(2)}")

    s = re.sub(r"\b(\d+)\.(\d+)(?=\s+(?:to|percent|million)\b)", _repl_dec_unit, s)
    return s


def _split_raw_sentences(text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for m in re.finditer(r"(?:[^.!?]|[.!?](?!\s|$))+(?:[.!?]+(?=\s|$)|$)", text):
        raw = m.group(0)
        stripped = raw.strip()
        if not stripped:
            continue
        lead_ws = len(raw) - len(raw.lstrip())
        b0 = m.start() + lead_ws
        out.append((b0, b0 + len(stripped), stripped))
    return out


def _merge_short_vtt_cues(cues: list[tuple[float, float, str]], min_dur_s: float = 0.72) -> list[tuple[float, float, str]]:
    """Merge any sub-720ms or <3-word orphan cues with adjacent cues in the same scene."""
    out = list(cues)
    changed = True
    while changed and len(out) > 1:
        changed = False
        for idx, (t0, t1, txt) in enumerate(out):
            if (t1 - t0) < min_dur_s or len(txt.split()) < 3:
                if idx > 0:
                    pt0, _, ptxt = out[idx - 1]
                    out[idx - 1] = (pt0, t1, f"{ptxt} {txt}".strip())
                    out.pop(idx)
                else:
                    _, nt1, ntxt = out[idx + 1]
                    out[idx + 1] = (t0, nt1, f"{txt} {ntxt}".strip())
                    out.pop(idx)
                changed = True
                break
    return out


def build_scene_vtt_cues(
    *,
    text: str,
    tts_text: str,
    align_data: dict[str, Any] | None,
    spoken_dur: float,
    scene_start_s: float,
    scene_end_s: float,
) -> list[tuple[float, float, str]]:
    """Map clean display voiceover sentences to ElevenLabs character timestamps computed on tts_text."""
    disp_sents = _split_raw_sentences(text)
    tts_sents = _split_raw_sentences(tts_text)
    if not disp_sents:
        return [(scene_start_s + LEAD_IN_S, scene_start_s + LEAD_IN_S + spoken_dur, text)]

    chars = (align_data or {}).get("characters") or []
    starts = (align_data or {}).get("character_start_times_seconds") or []
    ends = (align_data or {}).get("character_end_times_seconds") or []

    cues: list[tuple[float, float, str]] = []
    if len(chars) == len(tts_text) and len(starts) == len(tts_text) and len(ends) == len(tts_text) and len(disp_sents) == len(tts_sents):
        for (_, _, disp_s), (ts0, ts1, _) in zip(disp_sents, tts_sents):
            i0 = max(0, min(len(starts) - 1, ts0))
            i1 = max(i0, min(len(ends) - 1, ts1 - 1))
            sent_t0 = scene_start_s + LEAD_IN_S + float(starts[i0])
            sent_t1 = min(scene_end_s - 0.06, scene_start_s + LEAD_IN_S + float(ends[i1]) + 0.06)
            if sent_t1 <= sent_t0:
                sent_t1 = min(scene_end_s - 0.05, sent_t0 + 0.8)
            sub_chunks = _split_caption_sentences(disp_s)
            tot_c = max(1, len(disp_s))
            tts_sent_slice = tts_text[ts0:ts1]
            search_off = 0
            chunk_starts: list[float] = []
            for cs0, _, chunk in sub_chunks:
                tts_chunk = _build_tts_text(chunk)
                rel_pos = tts_sent_slice.find(tts_chunk, search_off)
                if rel_pos >= 0:
                    abs_pos = max(0, min(len(starts) - 1, ts0 + rel_pos))
                    chunk_starts.append(scene_start_s + LEAD_IN_S + float(starts[abs_pos]))
                    search_off = rel_pos + len(tts_chunk)
                else:
                    chunk_starts.append(sent_t0 + (cs0 / tot_c) * (sent_t1 - sent_t0))
            for c_i, (_, cs1, chunk) in enumerate(sub_chunks):
                ct0 = chunk_starts[c_i]
                if c_i + 1 < len(chunk_starts):
                    ct1 = max(ct0 + 0.35, chunk_starts[c_i + 1] - 0.093)
                else:
                    ct1 = sent_t1
                if ct1 <= ct0:
                    ct1 = min(scene_end_s - 0.05, ct0 + 0.75)
                cues.append((ct0, ct1, chunk))
        return _merge_short_vtt_cues(cues)

    spans = _split_caption_sentences(text)
    total_len = max(1, len(text))
    for s_idx, e_idx, chunk in spans:
        t0 = scene_start_s + LEAD_IN_S + (s_idx / total_len) * spoken_dur
        t1 = min(scene_end_s - 0.06, scene_start_s + LEAD_IN_S + (e_idx / total_len) * spoken_dur)
        if t1 <= t0:
            t1 = min(scene_end_s - 0.05, t0 + 0.75)
        cues.append((t0, t1, chunk))
    return _merge_short_vtt_cues(cues)


def _trunc2(val: Any) -> float:
    return math.floor(float(val) * 100.0 + 1e-9) / 100.0


def build_dynamic_scene7_copy(speedups: dict[str, Any]) -> dict[str, Any]:
    """Generate plain-English Scene 7 voiceover and slide copy strictly from certified repeats=3 speedup_metrics.json."""
    tracks = speedups["tracks"]
    gemma = tracks["opt-gemma"]
    gpt = tracks["opt-gpt-oss"]
    mis = tracks["opt-mistral"]
    nem = tracks["opt-nemotron"]
    ink = tracks["opt-inkling"]
    hf = tracks["opt-hf"]
    meta = tracks["opt-meta"]

    gemma_tok_x = _trunc2(gemma["certified"]["speedup"])
    gemma_tok_m = math.floor(float(gemma["certified"].get("value") or 198547602.9) / 1e5 + 1e-9) / 10.0
    gpt_cpu_x = _trunc2(gpt["certified"]["speedup"])
    gpt_sync_x = _trunc2(gpt["certified_gpu"]["speedup"])
    mis_cpu_x = _trunc2(mis["certified"]["speedup"])
    ink_gpu_x = _trunc2(ink["certified"]["speedup"])
    hf_gpu_x = _trunc2(hf["certified"]["speedup"])
    meta_gpu_x = _trunc2(meta["certified"]["speedup"])
    nem_gpu_x = _trunc2(nem["certified"]["speedup"])
    single_gpu_peak_x = max(hf_gpu_x, ink_gpu_x, nem_gpu_x, meta_gpu_x)
    single_gpu_min_x = min(hf_gpu_x, ink_gpu_x, nem_gpu_x, meta_gpu_x)

    return {
        "voiceover": (
            "Training AI models to read whole fifty-page contracts at once normally runs out of GPU memory "
            "and stalls on slow data loading, so we sped up White Circle Halo across all seven optimization tracks. "
            f"Across certified three-run benchmarks, 16-core CPU tokenization runs {gemma_tok_x:.2f} times faster "
            f"at {gemma_tok_m:.1f} million tokens per second on Gemma-4, and CPU data loading runs {gpt_cpu_x:.2f} times faster "
            f"on GPT-OSS and {mis_cpu_x:.2f} times faster on Mistral. "
            f"GPU training runs {ink_gpu_x:.2f} times faster on Inkling-2-Mini, {hf_gpu_x:.2f} times faster on Qwen3-4B, "
            f"{meta_gpu_x:.2f} times faster on Muse-Glimmer-30B, and {nem_gpu_x:.2f} times faster on Nemotron, "
            f"and 3-GPU weight sync runs {gpt_sync_x:.2f} times faster on GPT-OSS, "
            "fitting full fifty-page contracts on a single GPU without running out of memory."
        ),
        "slide": {
            "eyebrow": "WHY MAKING HALO FASTER MATTERS  |  ALL 7 TRACKS CERTIFIED",
            "headline": (
                f"Faster 16-core tokenization & data loading ({mis_cpu_x:.2f}x to {gemma_tok_x:.2f}x), "
                f"{single_gpu_min_x:.2f}x to {single_gpu_peak_x:.2f}x single-GPU training, and {gpt_sync_x:.2f}x 3-GPU weight sync"
            ),
            "unlock_pills": [
                f"{mis_cpu_x:.2f}x to {gemma_tok_x:.2f}x faster 16-core CPU tokenization & data loading",
                f"{single_gpu_min_x:.2f}x to {single_gpu_peak_x:.2f}x faster single-GPU training & {gpt_sync_x:.2f}x faster 3-GPU weight sync",
                "Whole 50-page vendor contracts (32,768 tokens) now fit on a single GPU without running out of memory",
            ],
            "hero_banner": "Whole 50-page vendor contracts (32,768 tokens) now fit on a single GPU without running out of memory",
        },
    }


def _anchor_scene_sec(tts_text: str, starts: list[float], substring: str, start_from: int = 0) -> tuple[float, int]:
    idx = tts_text.find(substring, start_from)
    if idx < 0:
        raise RuntimeError(f"Anchor {substring!r} not found in tts_text from {start_from}: {tts_text!r}")
    return round(LEAD_IN_S + float(starts[idx]), 3), idx + len(substring)


def _scribe_words_summary(scribe_data: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for w in scribe_data.get("words") or []:
        if w.get("type") == "word" and w.get("start") is not None:
            out.append({"word": str(w.get("text") or ""), "scene_t": round(LEAD_IN_S + float(w["start"]), 3)})
    return out


def _extract_scene6_highlight_cues(
    *,
    tts_text: str,
    align_data: dict[str, Any] | None,
    scribe_data: dict[str, Any],
    ch_dur_s: float,
) -> dict[str, Any]:
    starts = (align_data or {}).get("character_start_times_seconds") or []
    if len(starts) != len(tts_text):
        raise RuntimeError(f"Scene 6 alignment mismatch: {len(starts)} != {len(tts_text)}")

    t_ink_clause, p = _anchor_scene_sec(tts_text, starts, "On held-out contract checks", 0)
    t_ink_name, p = _anchor_scene_sec(tts_text, starts, "Inkling Two-Mini", p - 10)
    t_qwen_name, p = _anchor_scene_sec(tts_text, starts, "Qwen Three", p)
    t_muse1_clause, p = _anchor_scene_sec(tts_text, starts, "For surgical edits", p)
    t_muse1_name, p = _anchor_scene_sec(tts_text, starts, "Muse Glimmer", p - 5)
    t_min1_clause, p = _anchor_scene_sec(tts_text, starts, "and Min-iss-trahl", p)
    t_min1_name, _ = _anchor_scene_sec(tts_text, starts, "Min-iss-trahl", p - len("and Min-iss-trahl"))
    t_muse2_name, p = _anchor_scene_sec(tts_text, starts, "Muse Glimmer thirty-billion kept", p)
    t_min2_clause, p = _anchor_scene_sec(tts_text, starts, "and every passing", p)
    t_min2_name, _ = _anchor_scene_sec(tts_text, starts, "Min-iss-trahl", p - 5)

    return {
        "bar_starts_s": [t_ink_clause, t_qwen_name, t_muse1_clause, t_min1_clause],
        "card_windows_s": [
            [[t_ink_clause, t_qwen_name]],
            [[t_qwen_name, t_muse1_clause]],
            [[t_muse1_clause, t_min1_clause], [t_muse2_name, t_min2_clause]],
            [[t_min1_clause, t_muse2_name], [t_min2_clause, round(ch_dur_s, 3)]],
        ],
        "spoken_model_starts_s": {
            "Inkling-2-Mini": t_ink_name,
            "Qwen3-8B": t_qwen_name,
            "Muse-Glimmer-30B_1": t_muse1_name,
            "Ministral-3-8B_1": t_min1_name,
            "Muse-Glimmer-30B_2": t_muse2_name,
            "Ministral-3-8B_2": t_min2_name,
        },
        "scribe_text": str(scribe_data.get("text") or "").strip(),
        "scribe_word_count": len(_scribe_words_summary(scribe_data)),
    }


def _extract_scene7_highlight_cues(
    *,
    tts_text: str,
    align_data: dict[str, Any] | None,
    scribe_data: dict[str, Any],
    ch_dur_s: float,
) -> dict[str, Any]:
    starts = (align_data or {}).get("character_start_times_seconds") or []
    if len(starts) != len(tts_text):
        raise RuntimeError(f"Scene 7 alignment mismatch: {len(starts)} != {len(tts_text)}")

    t_cpu0, p = _anchor_scene_sec(tts_text, starts, "Across certified", 0)
    t_gemma_name, p = _anchor_scene_sec(tts_text, starts, "Gemma-4", p)
    t_cpu1, p = _anchor_scene_sec(tts_text, starts, "and CPU data loading", p)
    t_gpt_cpu_name, p = _anchor_scene_sec(tts_text, starts, "G P T O S S", p)
    t_cpu2, p = _anchor_scene_sec(tts_text, starts, "and thirty-one point three four", p)
    t_mistral_name, p = _anchor_scene_sec(tts_text, starts, "Miss-trahl", p)

    t_gpu0, p = _anchor_scene_sec(tts_text, starts, "GPU training runs", p)
    t_ink_name, p = _anchor_scene_sec(tts_text, starts, "Inkling Two-Mini", p)
    t_gpu1, p = _anchor_scene_sec(tts_text, starts, "three point four six", p)
    t_qwen_name, p = _anchor_scene_sec(tts_text, starts, "Qwen Three", p)
    t_gpu2, p = _anchor_scene_sec(tts_text, starts, "two point eight one", p)
    t_muse_name, p = _anchor_scene_sec(tts_text, starts, "Muse Glimmer", p)
    t_gpu3, p = _anchor_scene_sec(tts_text, starts, "and two point two zero", p)
    t_nem_name, p = _anchor_scene_sec(tts_text, starts, "Nemotron", p)
    t_gpu4, p = _anchor_scene_sec(tts_text, starts, "and three-GPU weight sync", p)
    t_gpt_gpu_name, p = _anchor_scene_sec(tts_text, starts, "G P T O S S", p)
    t_banner, _ = _anchor_scene_sec(tts_text, starts, "fitting full fifty-page contracts", p)

    return {
        "cpu_panel_window_s": [t_cpu0, t_gpu0],
        "gpu_panel_window_s": [t_gpu0, t_banner],
        "cpu_windows_s": [
            [t_cpu0, t_cpu1],
            [t_cpu1, t_cpu2],
            [t_cpu2, t_gpu0],
        ],
        "gpu_windows_s": [
            [t_gpu0, t_gpu1],
            [t_gpu1, t_gpu2],
            [t_gpu2, t_gpu3],
            [t_gpu3, t_gpu4],
            [t_gpu4, t_banner],
        ],
        "banner_start_s": t_banner,
        "end_s": round(ch_dur_s, 3),
        "spoken_model_starts_s": {
            "Gemma-4_CPU": t_gemma_name,
            "GPT-OSS_CPU": t_gpt_cpu_name,
            "Mistral_CPU": t_mistral_name,
            "Inkling-2-Mini_GPU": t_ink_name,
            "Qwen3-4B_GPU": t_qwen_name,
            "Muse-Glimmer-30B_GPU": t_muse_name,
            "Nemotron-3.5_GPU": t_nem_name,
            "GPT-OSS_3GPU_Sync": t_gpt_gpu_name,
        },
        "scribe_text": str(scribe_data.get("text") or "").strip(),
        "scribe_word_count": len(_scribe_words_summary(scribe_data)),
    }


def _ensure_normalized_chapter_wav(
    *,
    ffmpeg_bin: str,
    mp3_path: Path,
    ch_dur_s: float,
    cache_dir: Path,
) -> Path:
    """Cache per-chapter 2-pass -16 LUFS loudnorm + lead/tail padded stereo 48kHz WAV."""
    wav_key = hashlib.sha256(f"v3:{mp3_path.stem}:{LEAD_IN_S}:{TAIL_BREATH_S}:{ch_dur_s:.4f}".encode()).hexdigest()[:20]
    cached_wav = cache_dir / f"{mp3_path.stem}_{wav_key}_norm.wav"
    if cached_wav.is_file() and cached_wav.stat().st_size > 10_000:
        return cached_wav

    p1 = subprocess.run(
        [ffmpeg_bin, "-i", str(mp3_path), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, flags=re.DOTALL)
    if m:
        stats = json.loads(m.group(0))
        norm_f = (
            f"loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={stats['input_i']}:"
            f"measured_TP={stats['input_tp']}:measured_LRA={stats['input_lra']}:"
            f"measured_thresh={stats['input_thresh']}:offset={stats['target_offset']}:linear=true"
        )
    else:
        norm_f = "loudnorm=I=-16:TP=-1.5:LRA=11"

    delay_ms = int(round(LEAD_IN_S * 1000))
    raw_tmp = cache_dir / f"{mp3_path.stem}_{wav_key}_raw.tmp.wav"
    tmp_wav = cache_dir / f"{mp3_path.stem}_{wav_key}_norm.tmp.wav"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(mp3_path),
            "-af",
            f"{norm_f},aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo,adelay={delay_ms}|{delay_ms}",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(raw_tmp),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    target_samples = int(round(ch_dur_s * 48000))
    with wave.open(str(raw_tmp), "rb") as w_in:
        frames_bytes = w_in.readframes(w_in.getnframes())
    bytes_per_sample = 4  # 16-bit stereo
    target_bytes = target_samples * bytes_per_sample
    if len(frames_bytes) < target_bytes:
        frames_bytes += b"\x00" * (target_bytes - len(frames_bytes))
    else:
        frames_bytes = frames_bytes[:target_bytes]
    with wave.open(str(tmp_wav), "wb") as w_out:
        w_out.setnchannels(2)
        w_out.setsampwidth(2)
        w_out.setframerate(48000)
        w_out.writeframes(frames_bytes)
    raw_tmp.unlink(missing_ok=True)
    tmp_wav.replace(cached_wav)
    return cached_wav


def _detect_aac_encoder(ffmpeg_bin: str) -> str:
    res = subprocess.run([ffmpeg_bin, "-encoders"], capture_output=True, text=True)
    if " aac_at " in res.stdout:
        return "aac_at"
    return "aac"


def synthesize_all_audio(
    *,
    scenes: list[dict[str, Any]],
    el_api_key: str,
    voice_id: str,
    model_id: str,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    work_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    """Synthesize/load all 8 ElevenLabs tracks, build synced WebVTT, normalize -16 LUFS per chapter, and encode M4As."""
    chapters_meta: list[dict[str, Any]] = []
    padded_wavs: list[Path] = []
    vtt_lines: list[str] = ["WEBVTT", ""]
    cue_idx = 1
    cursor_s = 0.0
    total_live_chars = 0
    total_cached_chars = 0

    for sc in scenes:
        num = int(sc["scene"])
        text = str(sc["voiceover"]).strip()
        tts_text = _build_tts_text(text)
        mp3_path, align_data, live_chars, from_cache = synthesize_elevenlabs_scene(
            el_api_key=el_api_key,
            voice_id=voice_id,
            model_id=model_id,
            text=tts_text,
            cache_dir=cache_dir,
        )
        if from_cache:
            total_cached_chars += len(tts_text)
        else:
            total_live_chars += live_chars

        spoken_dur = _probe_duration(ffprobe_bin, mp3_path)
        ch_frames = max(90, int(round((LEAD_IN_S + spoken_dur + TAIL_BREATH_S) * FPS)))
        ch_dur_s = ch_frames / float(FPS)

        for t0, t1, chunk in build_scene_vtt_cues(
            text=text,
            tts_text=tts_text,
            align_data=align_data,
            spoken_dur=spoken_dur,
            scene_start_s=cursor_s,
            scene_end_s=cursor_s + ch_dur_s,
        ):
            assert (t1 - t0) >= 0.55, f"Short VTT cue ({t1 - t0:.3f}s) in scene {num}: {chunk!r}"
            vtt_lines.extend([str(cue_idx), f"{_fmt_vtt_ts(t0)} --> {_fmt_vtt_ts(t1)}", chunk, ""])
            cue_idx += 1

        highlight_cues: dict[str, Any] | None = None
        if num == 6:
            scribe_6 = transcribe_mp3_scribe_v1(el_api_key=el_api_key, mp3_path=mp3_path, cache_dir=cache_dir)
            highlight_cues = _extract_scene6_highlight_cues(
                tts_text=tts_text,
                align_data=align_data,
                scribe_data=scribe_6,
                ch_dur_s=ch_dur_s,
            )
        elif num == 7:
            scribe_7 = transcribe_mp3_scribe_v1(el_api_key=el_api_key, mp3_path=mp3_path, cache_dir=cache_dir)
            highlight_cues = _extract_scene7_highlight_cues(
                tts_text=tts_text,
                align_data=align_data,
                scribe_data=scribe_7,
                ch_dur_s=ch_dur_s,
            )

        seg_wav = _ensure_normalized_chapter_wav(
            ffmpeg_bin=ffmpeg_bin,
            mp3_path=mp3_path,
            ch_dur_s=ch_dur_s,
            cache_dir=cache_dir,
        )
        padded_wavs.append(seg_wav)
        ch_entry: dict[str, Any] = {
            "scene": num,
            "id": sc["id"],
            "title": sc["title"],
            "voice_id": voice_id,
            "cached": from_cache,
            "chars": len(text),
            "tts_chars": len(tts_text),
            "spoken_duration_s": round(spoken_dur, 3),
            "frames": ch_frames,
            "duration_s": round(ch_dur_s, 3),
            "start_s": round(cursor_s, 3),
            "end_s": round(cursor_s + ch_dur_s, 3),
            "voiceover": text,
            "tts_text": tts_text,
        }
        if highlight_cues is not None:
            ch_entry["highlight_cues"] = highlight_cues
        chapters_meta.append(ch_entry)
        cursor_s += ch_dur_s

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    VTT_PATH.write_text("\n".join(vtt_lines).rstrip() + "\n", encoding="utf-8")

    bundle_key = hashlib.sha256("|".join(w.name for w in padded_wavs).encode()).hexdigest()[:20]
    master_m4a = cache_dir / f"bundle_{bundle_key}_192k.m4a"
    gitsafe_m4a = cache_dir / f"bundle_{bundle_key}_96k.m4a"
    norm_wav = work_dir / "master_loudnorm.wav"

    if not (master_m4a.is_file() and gitsafe_m4a.is_file()):
        concat_txt = work_dir / "audio_concat.txt"
        concat_txt.write_text("".join(f"file '{w.as_posix()}'\n" for w in padded_wavs), encoding="utf-8")
        subprocess.run(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(norm_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        aac_enc = _detect_aac_encoder(ffmpeg_bin)
        tmp_192 = cache_dir / f"bundle_{bundle_key}_192k.tmp.m4a"
        tmp_96 = cache_dir / f"bundle_{bundle_key}_96k.tmp.m4a"
        p192 = subprocess.Popen(
            [ffmpeg_bin, "-y", "-i", str(norm_wav), "-c:a", aac_enc, "-b:a", "192k", "-ar", "48000", "-ac", "2", str(tmp_192)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        p96 = subprocess.Popen(
            [ffmpeg_bin, "-y", "-i", str(norm_wav), "-c:a", aac_enc, "-b:a", "96k", "-ar", "48000", "-ac", "2", str(tmp_96)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert p192.wait() == 0 and p96.wait() == 0
        tmp_192.replace(master_m4a)
        tmp_96.replace(gitsafe_m4a)

    return {
        "master_m4a": master_m4a,
        "gitsafe_m4a": gitsafe_m4a,
        "chapters": chapters_meta,
        "total_frames": sum(c["frames"] for c in chapters_meta),
        "total_duration_s": round(cursor_s, 3),
        "elevenlabs_chars_live": total_live_chars,
        "elevenlabs_chars_cached": total_cached_chars,
    }


MOTION_BASE_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1920px;
    height: 1080px;
    overflow: hidden;
    background: #0B0D0C;
    color: #F4F1EA;
    font-family: "Source Sans 3", "Helvetica Neue", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stage {
    position: relative;
    width: 1920px;
    height: 1080px;
    padding: 52px 76px 48px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background:
      radial-gradient(960px 520px at 88% 10%, rgba(255, 90, 54, 0.12), transparent 65%),
      radial-gradient(860px 480px at 12% 90%, rgba(74, 222, 128, 0.08), transparent 65%),
      linear-gradient(180deg, #0D100E 0%, #090B0A 100%);
  }
  .grid-bg {
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(to right, rgba(255,255,255,0.025) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(255,255,255,0.025) 1px, transparent 1px);
    background-size: 64px 64px;
    pointer-events: none;
  }
  .header-row {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 18px;
    border-bottom: 1px solid #2A302B;
  }
  .brand-left {
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .brand-label {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 17px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #F4F1EA;
  }
  .eyebrow {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 16px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #FF6E4A;
  }
  .right-pill {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 15px;
    font-weight: 600;
    color: #A9EFC2;
    background: rgba(20, 99, 58, 0.25);
    border: 1px solid #2A6F48;
    padding: 8px 16px;
  }
  .footer-row {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-top: 14px;
    border-top: 1px solid #252A26;
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 15px;
    color: #928D83;
  }
  .footer-url {
    color: #F4F1EA;
    background: #1A201B;
    border: 1px solid #353D36;
    padding: 6px 14px;
    font-weight: 600;
  }
  .h1-hero {
    font-family: "Archivo Narrow", "Helvetica Neue", sans-serif;
    font-size: 86px;
    font-weight: 700;
    line-height: 1.03;
    letter-spacing: -0.02em;
    color: #F8F6F0;
  }
  .h1-slide {
    font-family: "Archivo Narrow", "Helvetica Neue", sans-serif;
    font-size: 52px;
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -0.015em;
    color: #F8F6F0;
  }
  .subhead {
    font-size: 26px;
    color: #B4AFA4;
    line-height: 1.38;
  }
"""


def _motion_scene1_html(scene: dict[str, Any]) -> str:
    sl = scene["slide"]
    kicker = sl.get("kicker") or sl.get("eyebrow") or "BUILT BY LITIL LABS ON WHITE CIRCLE HALO"
    pillars_html = "".join(
        f"""
        <div class="pillar-card" id="p-{i}" style="opacity:0;transform:translateY(24px);">
          <div class="pillar-num">0{i+1}</div>
          <div class="pillar-title">{escape(str(p["title"]))}</div>
          <div class="pillar-detail">{escape(str(p["detail"]))}</div>
        </div>
        """
        for i, p in enumerate(sl["pillars"])
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet" />
<style>
{MOTION_BASE_CSS}
.center-hero {{
  position: relative;
  z-index: 2;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 38px;
}}
.hero-kicker {{
  font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
  font-size: 20px;
  font-weight: 600;
  letter-spacing: 0.08em;
  color: #FF6E4A;
}}
.pillars-grid {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 22px;
  margin-top: 12px;
}}
.pillar-card {{
  background: #141815;
  border: 1px solid #2B312C;
  border-top: 3px solid #FF5A36;
  padding: 26px 26px 28px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}}
.pillar-card.is-focus {{
  border-color: #4ADE80;
  border-top-color: #4ADE80;
  background: #16201A;
}}
.pillar-num {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 16px;
  color: #8F8A80;
}}
.pillar-card.is-focus .pillar-num {{
  color: #4ADE80;
}}
.pillar-title {{
  font-family: "Archivo Narrow", sans-serif;
  font-size: 32px;
  font-weight: 700;
  color: #F8F6F0;
}}
.pillar-detail {{
  font-size: 20px;
  color: #B4AFA4;
  line-height: 1.35;
}}
.progress-rail {{
  height: 4px;
  background: #1F2520;
  width: 100%;
  margin-top: 4px;
}}
.progress-fill {{
  height: 100%;
  width: 0%;
  background: linear-gradient(90deg, #FF5A36 0%, #4ADE80 100%);
}}
</style></head><body>
<div class="stage">
  <div class="grid-bg"></div>
  <header class="header-row">
    <div class="brand-left">
      <span style="color:#F4F1EA;display:flex;">{LITIL_MARK_SVG}</span>
      <span class="brand-label">LITIL CLAUSE CHECK</span>
      <span style="color:#555D56;">|</span>
      <span class="eyebrow">{escape(str(sl["eyebrow"]))}</span>
    </div>
    <div class="right-pill">WHITE CIRCLE HALO COMPETITION</div>
  </header>

  <main class="center-hero">
    <div id="hero-block" style="opacity:0;transform:translateY(22px);">
      <div class="hero-kicker">{escape(str(kicker))}</div>
      <h1 class="h1-hero" style="margin-top:12px;">{escape(str(sl["headline"]))}</h1>
      <p class="subhead" style="margin-top:16px;font-size:30px;max-width:1460px;">{escape(str(sl["subhead"]))}</p>
    </div>
    <div class="pillars-grid">{pillars_html}</div>
    <div class="progress-rail"><div class="progress-fill" id="s1-prog"></div></div>
  </main>

  <footer class="footer-row">
    <span>Built by Litil Labs on White Circle Halo</span>
    <span class="footer-url">carveout.lovable.app</span>
  </footer>
</div>
<script>
const easeOut = t => 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);
window.__setSceneProgress = (tSec, tNorm) => {{
  const h = easeOut(tNorm / 0.14);
  const hb = document.getElementById('hero-block');
  hb.style.opacity = h.toFixed(3);
  hb.style.transform = `translateY(${{((1 - h) * 22).toFixed(1)}}px)`;
  const starts = [0.14, 0.34, 0.54, 0.74];
  for (let i = 0; i < 4; i++) {{
    const p = easeOut((tNorm - starts[i]) / 0.14);
    const el = document.getElementById(`p-${{i}}`);
    if (el) {{
      const nextS = i < 3 ? starts[i + 1] : 1.01;
      const focused = tNorm >= starts[i] && tNorm < nextS;
      el.style.opacity = p.toFixed(3);
      el.style.transform = `translateY(${{((1 - p) * 24 - (focused ? 4 : 0)).toFixed(1)}}px)`;
      el.classList.toggle('is-focus', focused || tNorm >= 0.90);
    }}
  }}
  document.getElementById('s1-prog').style.width = `${{(tNorm * 100).toFixed(2)}}%`;
}};
</script></body></html>"""


def _motion_scene2_html(scene: dict[str, Any]) -> str:
    sl = scene["slide"]
    left_html = "".join(
        f'<div class="trap-item is-ok" id="l-{i}"><span class="dot-ok"></span><span>{escape(str(x))}</span></div>'
        for i, x in enumerate(sl["left_items"])
    )
    right_html = "".join(
        f'<div class="trap-item is-bad" id="r-{i}" style="opacity:0;transform:translateX(20px);"><span class="dot-bad"></span><span>{escape(str(x))}</span></div>'
        for i, x in enumerate(sl["right_items"])
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet" />
<style>
{MOTION_BASE_CSS}
.body-wrap {{
  position: relative;
  z-index: 2;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 28px 0 22px;
  gap: 24px;
}}
.split-grid {{
  display: grid;
  grid-template-columns: 1fr 90px 1.25fr;
  align-items: stretch;
  flex: 1;
  gap: 16px;
}}
.col-card {{
  background: #141815;
  border: 1px solid #2D332E;
  padding: 34px 36px;
  display: flex;
  flex-direction: column;
  gap: 22px;
}}
.col-card.is-danger {{
  background: #1A1312;
  border-color: #6B2B23;
}}
.col-title {{
  font-family: "Archivo Narrow", sans-serif;
  font-size: 36px;
  font-weight: 700;
  padding-bottom: 14px;
  border-bottom: 1px solid #2A302B;
}}
.col-card.is-danger .col-title {{
  color: #FF8E75;
  border-bottom-color: #4D221D;
}}
.trap-list {{
  display: flex;
  flex-direction: column;
  gap: 20px;
  justify-content: center;
  flex: 1;
}}
.trap-item {{
  display: flex;
  align-items: flex-start;
  gap: 16px;
  font-size: 25px;
  line-height: 1.38;
  padding: 18px 20px;
  background: rgba(255,255,255,0.03);
  border: 1px solid #282E29;
}}
.trap-item.is-ok.is-pair-active {{
  border-color: #4ADE80;
  background: rgba(74, 222, 128, 0.08);
}}
.trap-item.is-bad {{
  background: rgba(255, 90, 54, 0.08);
  border-color: rgba(255, 90, 54, 0.35);
  color: #FFE4DE;
}}
.trap-item.is-bad.is-pair-active {{
  background: rgba(255, 90, 54, 0.16);
  border-color: #FF6E4A;
}}
.dot-ok, .dot-bad {{
  width: 12px;
  height: 12px;
  margin-top: 10px;
  flex-shrink: 0;
}}
.dot-ok {{ background: #4ADE80; }}
.dot-bad {{ background: #FF5A36; }}
.bridge-col {{
  display: flex;
  align-items: center;
  justify-content: center;
}}
.callout-strip {{
  background: #171B18;
  border: 1px solid #353C36;
  border-left: 5px solid #FF5A36;
  padding: 20px 28px;
  font-size: 25px;
  font-weight: 600;
  color: #F4F1EA;
}}
</style></head><body>
<div class="stage">
  <div class="grid-bg"></div>
  <header class="header-row">
    <div class="brand-left">
      <span style="color:#F4F1EA;display:flex;">{LITIL_MARK_SVG}</span>
      <span class="brand-label">LITIL CLAUSE CHECK</span>
      <span style="color:#555D56;">|</span>
      <span class="eyebrow">{escape(str(sl["eyebrow"]))}</span>
    </div>
    <div class="right-pill" style="color:#FFB4A1;background:rgba(158,36,22,0.25);border-color:#8F3124;">FINE-PRINT OVERRIDES</div>
  </header>

  <main class="body-wrap">
    <h1 class="h1-slide" id="headline">{escape(str(sl["headline"]))}</h1>
    <div class="split-grid">
      <div class="col-card" id="left-card">
        <div class="col-title">{escape(str(sl["left_title"]))}</div>
        <div class="trap-list">{left_html}</div>
      </div>
      <div class="bridge-col">
        <svg width="70" height="70" viewBox="0 0 70 70" id="arrow-svg" style="opacity:0.2;">
          <path d="M12 35 H54 M40 21 L54 35 L40 49" stroke="#FF5A36" stroke-width="5" fill="none" stroke-linecap="square"/>
        </svg>
      </div>
      <div class="col-card is-danger" id="right-card">
        <div class="col-title">{escape(str(sl["right_title"]))}</div>
        <div class="trap-list">{right_html}</div>
      </div>
    </div>
    <div class="callout-strip" id="footer-callout" style="opacity:0;transform:translateY(14px);">{escape(str(sl["footer_note"]))}</div>
  </main>

  <footer class="footer-row">
    <span>Why general AI chatbots miss cross-document contract loopholes</span>
    <span class="footer-url">carveout.lovable.app</span>
  </footer>
</div>
<script>
const easeOut = t => 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);
window.__setSceneProgress = (tSec, tNorm) => {{
  const arr = easeOut((tNorm - 0.14) / 0.12);
  document.getElementById('arrow-svg').style.opacity = (0.2 + 0.8 * arr).toFixed(3);
  const windows = [[0.24, 0.48], [0.48, 0.66], [0.66, 0.82]];
  for (let i = 0; i < 3; i++) {{
    const [w0, w1] = windows[i];
    const p = easeOut((tNorm - w0) / 0.10);
    const rEl = document.getElementById(`r-${{i}}`);
    const lEl = document.getElementById(`l-${{i}}`);
    const activePair = tNorm >= w0 && tNorm < w1;
    if (rEl) {{
      rEl.style.opacity = p.toFixed(3);
      rEl.style.transform = `translateX(${{((1 - p) * 20).toFixed(1)}}px)`;
      rEl.classList.toggle('is-pair-active', activePair);
    }}
    if (lEl) {{
      lEl.classList.toggle('is-pair-active', activePair || (i === 0 && tNorm < 0.24) || (i === 1 && tNorm >= 0.12 && tNorm < 0.24));
    }}
  }}
  const fc = easeOut((tNorm - 0.80) / 0.10);
  const fEl = document.getElementById('footer-callout');
  fEl.style.opacity = fc.toFixed(3);
  fEl.style.transform = `translateY(${{((1 - fc) * 14).toFixed(1)}}px)`;
}};
</script></body></html>"""


def _motion_scene3_html(scene: dict[str, Any]) -> str:
    sl = scene["slide"]
    cards_html = []
    for i, st in enumerate(sl["stages"]):
        cards_html.append(
            f"""
            <div class="pipe-card" id="st-{i}">
              <div class="pipe-step">{escape(str(st["step"]))} · {escape(str(st["partner"]))}</div>
              <div class="pipe-partner">{escape(str(st["headline"]))}</div>
              <div class="pipe-detail">{escape(str(st["detail"]))}</div>
            </div>
            """
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet" />
<style>
{MOTION_BASE_CSS}
.pipe-main {{
  position: relative;
  z-index: 2;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 40px;
}}
.pipe-track-wrap {{
  position: relative;
  padding-top: 28px;
}}
.pipe-rail {{
  position: absolute;
  top: 0;
  left: 4%;
  right: 4%;
  height: 6px;
  background: #232924;
}}
.pipe-rail-fill {{
  height: 100%;
  width: 0%;
  background: linear-gradient(90deg, #FF5A36 0%, #4ADE80 100%);
}}
.pipe-grid {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 24px;
}}
.pipe-card {{
  background: #141815;
  border: 1px solid #2A302B;
  border-top: 4px solid #353D36;
  padding: 32px 28px;
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-height: 430px;
  transition: none;
}}
.pipe-card.is-active {{
  border-color: #4ADE80;
  border-top-color: #4ADE80;
  background: #161F1A;
}}
.pipe-card.is-past {{
  border-color: #3B4940;
  border-top-color: #FF5A36;
}}
.pipe-step {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 16px;
  font-weight: 700;
  color: #FF7857;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}}
.pipe-card.is-active .pipe-step {{
  color: #4ADE80;
}}
.pipe-partner {{
  font-family: "Archivo Narrow", sans-serif;
  font-size: 35px;
  font-weight: 700;
  color: #F8F6F0;
  line-height: 1.12;
}}
.pipe-detail {{
  font-size: 21px;
  line-height: 1.44;
  color: #B4AFA4;
}}
</style></head><body>
<div class="stage">
  <div class="grid-bg"></div>
  <header class="header-row">
    <div class="brand-left">
      <span style="color:#F4F1EA;display:flex;">{LITIL_MARK_SVG}</span>
      <span class="brand-label">LITIL CLAUSE CHECK</span>
      <span style="color:#555D56;">|</span>
      <span class="eyebrow">{escape(str(sl["eyebrow"]))}</span>
    </div>
    <div class="right-pill">6 PARTNER PLATFORMS</div>
  </header>

  <main class="pipe-main">
    <h1 class="h1-slide">{escape(str(sl["headline"]))}</h1>
    <div class="pipe-track-wrap">
      <div class="pipe-rail"><div class="pipe-rail-fill" id="rail-fill"></div></div>
      <div class="pipe-grid">{"".join(cards_html)}</div>
    </div>
  </main>

  <footer class="footer-row">
    <span>Firecrawl + White Circle Halo + Modal + Automated Conflict Check + Baseten + OpenRouter + Lovable</span>
    <span class="footer-url">carveout.lovable.app</span>
  </footer>
</div>
<script>
window.__setSceneProgress = (tSec, tNorm) => {{
  const p = Math.max(0, Math.min(1, (tNorm - 0.18) / 0.78));
  document.getElementById('rail-fill').style.width = `${{(p * 100).toFixed(2)}}%`;
  const windows = [[0.22, 0.45], [0.45, 0.68], [0.68, 0.84], [0.84, 1.01]];
  for (let i = 0; i < 4; i++) {{
    const el = document.getElementById(`st-${{i}}`);
    const [a, b] = windows[i];
    el.classList.toggle('is-active', tNorm >= a && tNorm < b);
    el.classList.toggle('is-past', tNorm >= b);
    el.style.opacity = tNorm >= a - 0.08 ? '1' : '0.46';
  }}
}};
</script></body></html>"""


def _motion_scene6_html(scene: dict[str, Any], highlight_cues: dict[str, Any]) -> str:
    sl = scene["slide"]
    cards_html = []
    for i, c in enumerate(sl["cards"]):
        cards_html.append(
            f"""
            <div class="m-card" id="mc-{i}">
              <div class="m-head">
                <span class="m-track">{escape(str(c["track"]))}</span>
                <span class="m-method">{escape(str(c["method"]))}</span>
              </div>
              <div class="m-title">{escape(str(c["model"]))}</div>
              <div class="m-role">{escape(str(c["role"]))}</div>
              <div class="m-bars">
                <div class="m-bar-row">
                  <span class="m-bar-lbl">Base</span>
                  <div class="m-track-bar"><div class="m-fill-base" id="mb-{i}" data-target="{float(c['base_pct']):.2f}" style="width:0%"></div></div>
                  <span class="m-val-base">{float(c['base_pct']):.2f}%</span>
                </div>
                <div class="m-bar-row">
                  <span class="m-bar-lbl" style="color:#4ADE80;">Halo</span>
                  <div class="m-track-bar"><div class="m-fill-halo" id="mh-{i}" data-target="{float(c['val_pct']):.2f}" style="width:0%"></div></div>
                  <span class="m-val-halo">{float(c['val_pct']):.2f}%</span>
                </div>
              </div>
              <div class="m-foot">
                <div class="m-metric">{escape(str(c["metric_line"]))}</div>
                <div class="m-sub">{escape(str(c["sub_metric"]))}</div>
              </div>
            </div>
            """
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet" />
<style>
{MOTION_BASE_CSS}
.sc-main {{
  position: relative;
  z-index: 2;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 20px 0 18px;
  gap: 18px;
}}
.why-strip {{
  background: #161C18;
  border: 1px solid #303A33;
  border-left: 4px solid #FF6E4A;
  padding: 13px 22px;
  font-size: 21px;
  color: #E8E4DA;
  display: flex;
  justify-content: space-between;
  align-items: center;
}}
.why-strip.is-halo {{
  border-left-color: #4ADE80;
}}
.cards-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  grid-template-rows: 1fr 1fr;
  gap: 20px;
  flex: 1;
}}
.m-card {{
  background: #141815;
  border: 1px solid #2D332E;
  border-top: 3px solid #FF5A36;
  padding: 22px 28px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.m-card.is-focus {{
  border-color: #4ADE80;
  border-top-color: #4ADE80;
  background: #151E19;
}}
.m-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: "IBM Plex Mono", monospace;
  font-size: 14px;
  gap: 10px;
}}
.m-track {{
  color: #FF7857;
  font-weight: 700;
  text-transform: uppercase;
}}
.m-card.is-focus .m-track {{
  color: #4ADE80;
}}
.m-method {{
  color: #9A958B;
}}
.m-title {{
  font-family: "Archivo Narrow", sans-serif;
  font-size: 34px;
  font-weight: 700;
  color: #F8F6F0;
  margin-top: 2px;
}}
.m-role {{
  font-size: 19px;
  color: #B4AFA4;
}}
.m-bars {{
  display: flex;
  flex-direction: column;
  gap: 9px;
  margin: 8px 0;
}}
.m-bar-row {{
  display: grid;
  grid-template-columns: 60px 1fr 96px;
  align-items: center;
  gap: 12px;
}}
.m-bar-lbl {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 15px;
  color: #9A958B;
}}
.m-track-bar {{
  height: 20px;
  background: #1B201C;
  border: 1px solid #2B322C;
}}
.m-fill-base {{
  height: 100%;
  background: #5C6560;
}}
.m-fill-halo {{
  height: 100%;
  background: linear-gradient(90deg, #1FA960 0%, #4ADE80 100%);
}}
.m-val-base {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 16px;
  color: #9A958B;
  text-align: right;
}}
.m-val-halo {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 20px;
  font-weight: 700;
  color: #4ADE80;
  text-align: right;
}}
.m-foot {{
  border-top: 1px solid #252B26;
  padding-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 3px;
}}
.m-metric {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 17px;
  font-weight: 600;
  color: #ECE9E0;
}}
.m-sub {{
  font-size: 17px;
  color: #A39E93;
}}
</style></head><body>
<div class="stage">
  <div class="grid-bg"></div>
  <header class="header-row">
    <div class="brand-left">
      <span style="color:#F4F1EA;display:flex;">{LITIL_MARK_SVG}</span>
      <span class="brand-label">LITIL CLAUSE CHECK</span>
      <span style="color:#555D56;">|</span>
      <span class="eyebrow">{escape(str(sl["eyebrow"]))}</span>
    </div>
    <div class="right-pill">3 SEEDS PER TRACK</div>
  </header>

  <main class="sc-main">
    <h1 class="h1-slide" style="font-size:46px;">{escape(str(sl["headline"]))}</h1>
    <div class="why-strip" id="why-strip">
      <span><strong>Base models:</strong> miss buried definitions, make up quotes, and rewrite 43.5%-65.1% of a clause while leaving hidden traps behind.</span>
      <span style="color:#4ADE80;font-weight:600;">Custom Halo models: exact quotes + 22.6%-22.9% targeted edits</span>
    </div>
    <div class="cards-grid">{"".join(cards_html)}</div>
  </main>

  <footer class="footer-row">
    <span>4 custom open-weight models trained in White Circle Halo 1.3.0 and evaluated across 3 random seeds</span>
    <span class="footer-url">carveout.lovable.app</span>
  </footer>
</div>
<script>
const easeOut = t => 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);
const BAR_STARTS_S = {json.dumps(highlight_cues["bar_starts_s"])};
const CARD_WINDOWS_S = {json.dumps(highlight_cues["card_windows_s"])};
window.__setSceneProgress = (tSec, tNorm) => {{
  document.getElementById('why-strip').classList.toggle('is-halo', tSec >= 1.2);
  for (let i = 0; i < 4; i++) {{
    const baseP = easeOut((tSec - (1.4 + i * 0.9)) / 1.4);
    const haloP = easeOut((tSec - BAR_STARTS_S[i]) / 1.15);
    const mb = document.getElementById(`mb-${{i}}`);
    const mh = document.getElementById(`mh-${{i}}`);
    mb.style.width = `${{(parseFloat(mb.dataset.target) * baseP).toFixed(2)}}%`;
    mh.style.width = `${{(parseFloat(mh.dataset.target) * haloP).toFixed(2)}}%`;
    const wins = CARD_WINDOWS_S[i] || [];
    let isFocused = false;
    for (let w = 0; w < wins.length; w++) {{
      if (tSec >= wins[w][0] && tSec < wins[w][1]) {{
        isFocused = true;
        break;
      }}
    }}
    const card = document.getElementById(`mc-${{i}}`);
    card.classList.toggle('is-focus', isFocused);
    const introduced = tSec >= BAR_STARTS_S[i] - 0.3 || tSec < BAR_STARTS_S[0];
    card.style.opacity = isFocused ? '1' : (introduced ? '0.92' : '0.76');
  }}
}};
</script></body></html>"""


def _motion_scene7_html(scene: dict[str, Any], speedups: dict[str, Any], highlight_cues: dict[str, Any]) -> str:
    sl = scene["slide"]
    tracks = speedups["tracks"]
    gemma = tracks["opt-gemma"]
    gpt = tracks["opt-gpt-oss"]
    mis = tracks["opt-mistral"]
    nem = tracks["opt-nemotron"]
    ink = tracks["opt-inkling"]
    hf = tracks["opt-hf"]
    meta = tracks["opt-meta"]

    gemma_tok_x = _trunc2(gemma["certified"]["speedup"])
    gemma_tok_m = math.floor(float(gemma["certified"].get("value") or 198547602.9) / 1e5 + 1e-9) / 10.0
    gemma_dp_x = _trunc2(gemma.get("dp_cert_x") or 39.62)

    gpt_cpu_x = _trunc2(gpt["certified"]["speedup"])
    gpt_rows_cert = float(gpt["certified"].get("value") or 50658.6)
    gpt_tok_x = _trunc2(gpt.get("tok_cert_x") or 37.09)

    mis_cpu_x = _trunc2(mis["certified"]["speedup"])
    mis_rows_cert = int(math.floor(float(mis["certified"].get("value") or 150150.2)))
    mis_tok_x = _trunc2(mis.get("tok_cert_x") or 35.86)

    hf_gpu_x = _trunc2(hf["certified"]["speedup"])
    hf_samples = float(hf["certified"].get("value") or 24.6)

    ink_gpu_x = _trunc2(ink["certified"]["speedup"])
    ink_hw = str(ink["certified"].get("hardware") or "RTX 6000 PRO")
    ink_toks = int(math.floor(float(ink["certified"].get("value") or 6494.0)))

    nem_gpu_x = _trunc2(nem["certified"]["speedup"])
    nem_toks = int(math.floor(float(nem["certified"].get("value") or 6747.46)))
    nem_cpu_dp_x = _trunc2(nem.get("cpu_dp_x") or 35.16)

    meta_gpu_x = _trunc2(meta["certified"]["speedup"])
    meta_toks = int(math.floor(float(meta["certified"].get("value") or 6513.0)))

    gpt_sync_x = _trunc2(gpt["certified_gpu"]["speedup"])
    gpt_sync_b = float(gpt["certified_gpu"].get("baseline") or 1.35)
    gpt_sync_v = float(gpt["certified_gpu"].get("value") or 2.96)

    cpu_rows = sorted(
        [
            ("Gemma-4 · 16-Core CPU Tokenizer", f"{gemma_tok_m:.1f}M tokens/sec | {gemma_dp_x:.2f}x data loader", gemma_tok_x),
            ("GPT-OSS · 16-Core CPU Data Loader", f"{gpt_rows_cert:,.1f} rows/sec | {gpt_tok_x:.2f}x tokenizer", gpt_cpu_x),
            ("Mistral · 16-Core CPU Data Loader", f"{mis_rows_cert:,d} rows/sec | {mis_tok_x:.2f}x tokenizer", mis_cpu_x),
        ],
        key=lambda r: r[2],
        reverse=True,
    )
    cpu_max = max(r[2] for r in cpu_rows) * 1.05

    gpu_rows = sorted(
        [
            (f"Inkling-2-Mini · {ink_hw} Training", f"1x {ink_hw} | {ink_toks:,d} tok/sec geomean | unlocks 32k", ink_gpu_x),
            ("Qwen3-4B · H200 GPU RL", f"1x H200 | {hf_samples:.1f} samples/sec (3 runs)", hf_gpu_x),
            ("Muse-Glimmer-30B · H200 GPU Training", f"1x H200 | {meta_toks:,d} tok/sec geomean | unlocks 32k", meta_gpu_x),
            ("Nemotron-3.5 · H200 GPU RL", f"1x H200 | {nem_toks:,d} tok/sec | {nem_cpu_dp_x:.2f}x CPU", nem_gpu_x),
            ("GPT-OSS · 3-GPU Weight Sync", f"3x H200 | {gpt_sync_b:.2f} -> {gpt_sync_v:.2f} syncs/sec", gpt_sync_x),
        ],
        key=lambda r: r[2],
        reverse=True,
    )
    gpu_max = max(r[2] for r in gpu_rows) * 1.08

    def rows_html(rows: list[tuple[str, str, float]], max_v: float, prefix: str, is_sig: bool) -> str:
        out = []
        fill_cls = "sp-fill-sig" if is_sig else "sp-fill-grn"
        val_cls = "sp-val is-sig" if is_sig else "sp-val"
        for idx, (nm, det, xv) in enumerate(rows):
            pct = max(8.0, min(100.0, (xv / max_v) * 100.0))
            fmt = f"{xv:.2f}x"
            out.append(
                f"""
                <div class="sp-row" id="row-{prefix}-{idx}">
                  <div class="sp-top"><span class="sp-name">{escape(nm)}</span><span class="sp-det">{escape(det)}</span></div>
                  <div class="sp-bar-line">
                    <div class="sp-track"><div class="{fill_cls}" id="{prefix}-{idx}" data-target="{pct:.2f}" style="width:0%"></div></div>
                    <span class="{val_cls}">{fmt}</span>
                  </div>
                </div>
                """
            )
        return "".join(out)

    hero_banner_txt = sl.get("hero_banner") or "Full 32,768-token multi-document vendor contracts fit on 1x H200 GPU with zero out-of-memory crashes"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet" />
<style>
{MOTION_BASE_CSS}
.s7-main {{
  position: relative;
  z-index: 2;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 18px 0 16px;
  gap: 16px;
}}
.s7-cols {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
  flex: 1;
}}
.s7-panel {{
  background: #141815;
  border: 1px solid #2D332E;
  padding: 22px 28px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.s7-panel.is-panel-focus {{
  border-color: #4ADE80;
  background: #151E19;
}}
.s7-panel.is-panel-focus-sig {{
  border-color: #FF7857;
  background: #1A1615;
}}
.s7-phead {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  border-bottom: 1px solid #2B322C;
  padding-bottom: 12px;
  margin-bottom: 12px;
}}
.s7-ptitle {{
  font-family: "Archivo Narrow", sans-serif;
  font-size: 28px;
  font-weight: 700;
}}
.s7-ptag {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 14px;
  color: #4ADE80;
}}
.s7-rows {{
  display: flex;
  flex-direction: column;
  gap: 18px;
  flex: 1;
  justify-content: center;
}}
.sp-row {{
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 6px 10px;
  border-left: 3px solid transparent;
}}
.sp-row.is-row-active {{
  border-left-color: #4ADE80;
  background: rgba(74, 222, 128, 0.07);
}}
.sp-row.is-row-active-sig {{
  border-left-color: #FF7857;
  background: rgba(255, 120, 87, 0.09);
}}
.sp-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }}
.sp-name {{ font-size: 19px; font-weight: 600; color: #ECE9E0; }}
.sp-det {{ font-family: "IBM Plex Mono", monospace; font-size: 14px; color: #A8A398; }}
.sp-bar-line {{ display: grid; grid-template-columns: 1fr 116px; align-items: center; gap: 14px; }}
.sp-track {{ height: 22px; background: #1B201C; border: 1px solid #2B322C; }}
.sp-fill-grn {{ height: 100%; background: linear-gradient(90deg, #1FA960 0%, #4ADE80 100%); }}
.sp-fill-sig {{ height: 100%; background: linear-gradient(90deg, #D9381E 0%, #FF6B47 100%); }}
.sp-val {{ font-family: "IBM Plex Mono", monospace; font-size: 24px; font-weight: 700; text-align: right; color: #4ADE80; }}
.sp-val.is-sig {{ color: #FF7857; }}
.hero-unlock-banner {{
  background: #14221A;
  border: 2px solid #4ADE80;
  padding: 18px 28px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
}}
.hero-unlock-kicker {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 15px;
  font-weight: 700;
  color: #4ADE80;
  letter-spacing: 0.06em;
  white-space: nowrap;
}}
.hero-unlock-text {{
  font-family: "Archivo Narrow", sans-serif;
  font-size: 30px;
  font-weight: 700;
  color: #F8F6F0;
}}
</style></head><body>
<div class="stage">
  <div class="grid-bg"></div>
  <header class="header-row">
    <div class="brand-left">
      <span style="color:#F4F1EA;display:flex;">{LITIL_MARK_SVG}</span>
      <span class="brand-label">LITIL CLAUSE CHECK</span>
      <span style="color:#555D56;">|</span>
      <span class="eyebrow">{escape(str(sl["eyebrow"]))}</span>
    </div>
    <div class="right-pill">ALL 7 HALO OPTIMIZATION TRACKS</div>
  </header>

  <main class="s7-main">
    <h1 class="h1-slide" style="font-size:43px;">{escape(str(sl["headline"]))}</h1>
    <div class="s7-cols">
      <div class="s7-panel" id="panel-cpu">
        <div class="s7-phead">
          <span class="s7-ptitle">16-Core CPU Data &amp; Tokenizers</span>
          <span class="s7-ptag">3-Run Certified Median</span>
        </div>
        <div class="s7-rows">{rows_html(cpu_rows, cpu_max, "cpu", False)}</div>
      </div>
      <div class="s7-panel" id="panel-gpu">
        <div class="s7-phead">
          <span class="s7-ptitle">GPU Training &amp; Multi-GPU Updates</span>
          <span class="s7-ptag" style="color:#FF7857;">3-Run Certified Median</span>
        </div>
        <div class="s7-rows">{rows_html(gpu_rows, gpu_max, "gpu", True)}</div>
      </div>
    </div>
    <div class="hero-unlock-banner" id="hero-unlock" style="opacity:0.35;transform:translateY(10px);">
      <span class="hero-unlock-kicker">WHY IT MATTERS</span>
      <span class="hero-unlock-text">{escape(str(hero_banner_txt))}</span>
    </div>
  </main>

  <footer class="footer-row">
    <span>All speedups certified across 3 interleaved repeats against stock whitecircle/halo 1.3.0</span>
    <span class="footer-url">carveout.lovable.app</span>
  </footer>
</div>
<script>
const easeOut = t => 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);
const CPU_PANEL_WIN = {json.dumps(highlight_cues["cpu_panel_window_s"])};
const GPU_PANEL_WIN = {json.dumps(highlight_cues["gpu_panel_window_s"])};
const CPU_WINS = {json.dumps(highlight_cues["cpu_windows_s"])};
const GPU_WINS = {json.dumps(highlight_cues["gpu_windows_s"])};
const BANNER_START_S = {json.dumps(highlight_cues["banner_start_s"])};
window.__setSceneProgress = (tSec, tNorm) => {{
  const inCpu = tSec >= CPU_PANEL_WIN[0] && tSec < CPU_PANEL_WIN[1];
  const inGpu = tSec >= GPU_PANEL_WIN[0] && tSec < GPU_PANEL_WIN[1];
  document.getElementById('panel-cpu').classList.toggle('is-panel-focus', inCpu);
  document.getElementById('panel-gpu').classList.toggle('is-panel-focus-sig', inGpu);

  for (let i = 0; i < CPU_WINS.length; i++) {{
    const [w0, w1] = CPU_WINS[i];
    const p = easeOut((tSec - w0) / 0.95);
    const el = document.getElementById(`cpu-${{i}}`);
    if (el) el.style.width = `${{(parseFloat(el.dataset.target) * p).toFixed(2)}}%`;
    const rowEl = document.getElementById(`row-cpu-${{i}}`);
    if (rowEl) rowEl.classList.toggle('is-row-active', tSec >= w0 && tSec < w1);
  }}

  for (let i = 0; i < GPU_WINS.length; i++) {{
    const [w0, w1] = GPU_WINS[i];
    const p = easeOut((tSec - w0) / 0.85);
    const el = document.getElementById(`gpu-${{i}}`);
    if (el) el.style.width = `${{(parseFloat(el.dataset.target) * p).toFixed(2)}}%`;
    const rowEl = document.getElementById(`row-gpu-${{i}}`);
    if (rowEl) rowEl.classList.toggle('is-row-active-sig', tSec >= w0 && tSec < w1);
  }}

  const hp = easeOut((tSec - BANNER_START_S) / 0.95);
  const hb = document.getElementById('hero-unlock');
  hb.style.opacity = (0.35 + 0.65 * hp).toFixed(3);
  hb.style.transform = `translateY(${{((1 - hp) * 10).toFixed(1)}}px)`;
  hb.style.boxShadow = hp > 0.5 ? '0 0 28px rgba(74, 222, 128, 0.25)' : 'none';
}};
</script></body></html>"""


def _motion_scene8_html(scene: dict[str, Any]) -> str:
    sl = scene["slide"]
    nodes = sl["loop_nodes"]
    nodes_html = "".join(
        f"""
        <div class="loop-node" id="ln-{i}">
          <div class="ln-num">0{i+1}</div>
          <div class="ln-text">{escape(str(txt))}</div>
        </div>
        """
        for i, txt in enumerate(nodes)
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet" />
<style>
{MOTION_BASE_CSS}
.s8-main {{
  position: relative;
  z-index: 2;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  gap: 44px;
}}
.loop-grid {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 24px;
  width: 100%;
}}
.loop-node {{
  background: #141815;
  border: 1px solid #2D332E;
  border-top: 4px solid #3A423B;
  padding: 34px 28px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-height: 240px;
  justify-content: center;
}}
.loop-node.is-on {{
  border-color: #4ADE80;
  border-top-color: #4ADE80;
  background: #16211B;
}}
.ln-num {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 16px;
  color: #FF7857;
}}
.loop-node.is-on .ln-num {{ color: #4ADE80; }}
.ln-text {{
  font-family: "Archivo Narrow", sans-serif;
  font-size: 32px;
  font-weight: 700;
  line-height: 1.18;
  color: #F8F6F0;
}}
.cta-box {{
  background: #151C18;
  border: 2px solid #4ADE80;
  padding: 28px 68px;
  font-family: "IBM Plex Mono", monospace;
  font-size: 38px;
  font-weight: 700;
  color: #4ADE80;
  letter-spacing: 0.04em;
}}
</style></head><body>
<div class="stage">
  <div class="grid-bg"></div>
  <header class="header-row">
    <div class="brand-left">
      <span style="color:#F4F1EA;display:flex;">{LITIL_MARK_SVG}</span>
      <span class="brand-label">LITIL CLAUSE CHECK</span>
      <span style="color:#555D56;">|</span>
      <span class="eyebrow">{escape(str(sl["eyebrow"]))}</span>
    </div>
    <div class="right-pill">WHITE CIRCLE HALO 1.3.0</div>
  </header>

  <main class="s8-main">
    <h1 class="h1-slide" style="text-align:center;max-width:1400px;">{escape(str(sl["headline"]))}</h1>
    <div class="loop-grid">{nodes_html}</div>
    <svg width="1500" height="44" viewBox="0 0 1500 44">
      <path d="M40 22 H1460" stroke="#283029" stroke-width="4" fill="none"/>
      <path id="loop-beam" d="M40 22 H40" stroke="#4ADE80" stroke-width="5" fill="none"/>
      <circle id="loop-dot" cx="40" cy="22" r="9" fill="#FF5A36"/>
    </svg>
    <div class="cta-box" id="cta-box" style="opacity:0.4;">{escape(str(sl["cta"]))}</div>
  </main>

  <footer class="footer-row">
    <span>Built by Litil Labs for the White Circle Halo Competition</span>
    <span class="footer-url">carveout.lovable.app</span>
  </footer>
</div>
<script>
window.__setSceneProgress = (tSec, tNorm) => {{
  const p = Math.max(0, Math.min(1, tNorm / 0.80));
  const x = 40 + p * 1420;
  document.getElementById('loop-beam').setAttribute('d', `M40 22 H${{x.toFixed(1)}}`);
  document.getElementById('loop-dot').setAttribute('cx', x.toFixed(1));
  for (let i = 0; i < 4; i++) {{
    document.getElementById(`ln-${{i}}`).classList.toggle('is-on', tNorm >= i * 0.19);
  }}
  const ctaOn = tNorm >= 0.72;
  const ctaEl = document.getElementById('cta-box');
  ctaEl.style.opacity = ctaOn ? '1' : '0.42';
  ctaEl.style.boxShadow = ctaOn ? '0 0 28px rgba(74, 222, 128, 0.25)' : 'none';
}};
</script></body></html>"""


class SceneVideoRecorder:
    """Streams deterministic 30fps 1920x1080 JPEG frames into a per-scene MP4 clip."""

    def __init__(self, page: Page, ffmpeg_bin: str, out_mp4: Path, fps: int = FPS) -> None:
        self.page = page
        self.fps = fps
        self.frame_count = 0
        self.last_jpeg: bytes | None = None
        self.out_mp4 = out_mp4
        self.tmp_mp4 = out_mp4.with_suffix(".recording.tmp.mp4")
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-r",
            str(fps),
            "-video_track_timescale",
            "15360",
            "-vf",
            "scale=in_range=pc:out_range=tv,format=yuv420p",
            "-color_range",
            "tv",
            "-profile:v",
            "high",
            "-level",
            "4.1",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            str(self.tmp_mp4),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def capture_frame(self, *, animations: str = "allow") -> bytes:
        jpg = self.page.screenshot(type="jpeg", quality=95, animations=animations)
        assert self.proc.stdin is not None
        self.proc.stdin.write(jpg)
        self.last_jpeg = jpg
        self.frame_count += 1
        return jpg

    def hold_frames(self, count: int, *, refresh_first: bool = True, animations: str = "allow") -> None:
        total = max(0, int(count))
        if total == 0:
            return
        if refresh_first or self.last_jpeg is None:
            self.capture_frame(animations=animations)
            total -= 1
        assert self.proc.stdin is not None and self.last_jpeg is not None
        for _ in range(total):
            self.proc.stdin.write(self.last_jpeg)
            self.frame_count += 1

    def hold(self, seconds: float, *, refresh_first: bool = True, animations: str = "allow") -> None:
        self.hold_frames(max(1, int(round(seconds * self.fps))), refresh_first=refresh_first, animations=animations)

    def smooth_scroll_to(self, target_y: float, duration_s: float = 0.65) -> None:
        start_y = float(self.page.evaluate("() => window.scrollY || 0"))
        steps = max(4, int(round(duration_s * self.fps)))
        for i in range(1, steps + 1):
            ny = start_y + (target_y - start_y) * _ease_in_out_cubic(i / steps)
            self.page.evaluate("(y) => window.scrollTo(0, y)", ny)
            self.capture_frame()

    def scroll_selector(self, selector: str, *, top_pad: float = 90.0, duration_s: float = 0.60) -> None:
        target_y = float(
            self.page.evaluate(
                """([sel, pad]) => {
                  const el = document.querySelector(sel);
                  if (!el) return window.scrollY || 0;
                  const rect = el.getBoundingClientRect();
                  return Math.max(0, (window.scrollY || 0) + rect.top - pad);
                }""",
                [selector, top_pad],
            )
        )
        self.smooth_scroll_to(target_y, duration_s=duration_s)

    def pad_to_exact_frames(self, target_frames: int) -> None:
        rem = target_frames - self.frame_count
        if rem > 0:
            self.hold_frames(rem, refresh_first=True)

    def finish(self) -> int:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        err = self.proc.stderr.read() if self.proc.stderr else b""
        rc = self.proc.wait(timeout=180)
        if rc != 0:
            self.tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"Scene ffmpeg failed (rc={rc}): {err.decode('utf-8', 'replace')[-600:]}")
        self.tmp_mp4.replace(self.out_mp4)
        return self.frame_count


def _in_active_window(t_sec: float, windows: list[tuple[float, float]] | None) -> bool:
    if not windows:
        return True
    for a, b in windows:
        if a <= t_sec <= b:
            return True
    return False


def _render_motion_scene_to_mp4(
    *,
    browser: Any,
    ffmpeg_bin: str,
    html: str,
    target_frames: int,
    out_mp4: Path,
    out_git_mp4: Path | None = None,
    git_kbps: int = 185,
    active_windows: list[tuple[float, float]] | None = None,
    poster_at_norm: float | None = None,
) -> None:
    ctx = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_content(html, wait_until="load")
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    page.wait_for_timeout(120)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="litil_ffconcat_") as td_s:
        tmp_dir = Path(td_s)
        spans: list[tuple[Path, int]] = []
        anim_cutoff_frames = target_frames
        was_active = False
        cur_img: Path | None = None
        cur_count = 0
        shot_idx = 0

        poster_frame = int(round(poster_at_norm * max(1, target_frames - 1))) if poster_at_norm is not None else -1

        for f in range(anim_cutoff_frames):
            t_sec = f / float(FPS)
            t_norm = f / float(max(1, target_frames - 1))
            need_poster = f == poster_frame
            active_now = _in_active_window(t_sec, active_windows) if active_windows is not None else (f % 2 == 0)
            if f == 0 or f == anim_cutoff_frames - 1 or active_now or (active_windows is not None and was_active) or need_poster:
                if cur_img is not None and cur_count > 0:
                    spans.append((cur_img, cur_count))
                page.evaluate("([s, n]) => window.__setSceneProgress && window.__setSceneProgress(s, n)", [t_sec, t_norm])
                img_path = tmp_dir / f"f_{shot_idx:05d}.jpg"
                img_path.write_bytes(page.screenshot(type="jpeg", quality=93, animations="disabled"))
                shot_idx += 1
                cur_img = img_path
                cur_count = 1
                if need_poster:
                    POSTER_PATH.write_bytes(page.screenshot(type="png", animations="disabled"))
            else:
                cur_count += 1
            was_active = active_now

        if poster_at_norm is not None and not POSTER_PATH.is_file():
            page.evaluate("([s, n]) => window.__setSceneProgress && window.__setSceneProgress(s, n)", [target_frames / float(FPS), 1.0])
            POSTER_PATH.write_bytes(page.screenshot(type="png", animations="disabled"))

        if target_frames > anim_cutoff_frames:
            cur_count += target_frames - anim_cutoff_frames
        if cur_img is not None and cur_count > 0:
            spans.append((cur_img, cur_count))

        ctx.close()
        if errors:
            raise RuntimeError(f"Motion scene JS errors: {errors}")

        ff_lines = ["ffconcat version 1.0"]
        for img_p, cnt in spans:
            ff_lines.append(f"file {img_p.name}")
            ff_lines.append(f"duration {cnt / float(FPS):.6f}")
        ff_lines.append(f"file {spans[-1][0].name}")
        ff_path = tmp_dir / "frames.ffconcat"
        ff_path.write_text("\n".join(ff_lines) + "\n", encoding="utf-8")

        dur_str = f"{target_frames / float(FPS):.6f}"
        if out_git_mp4 is not None:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(ff_path),
                "-filter_complex",
                f"[0:v]scale=in_range=pc:out_range=tv,format=yuv420p,fps={FPS},split=2[v1][v2]",
                "-map",
                "[v1]",
                "-c:v",
                "libx264",
                "-r",
                str(FPS),
                "-video_track_timescale",
                "15360",
                "-profile:v",
                "high",
                "-level",
                "4.1",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-tune",
                "stillimage",
                "-pix_fmt",
                "yuv420p",
                "-t",
                dur_str,
                str(out_mp4),
                "-map",
                "[v2]",
                "-c:v",
                "libx264",
                "-r",
                str(FPS),
                "-video_track_timescale",
                "15360",
                "-profile:v",
                "high",
                "-level",
                "4.1",
                "-b:v",
                f"{git_kbps}k",
                "-maxrate",
                f"{int(git_kbps * 1.35)}k",
                "-bufsize",
                f"{int(git_kbps * 2.0)}k",
                "-preset",
                "ultrafast",
                "-tune",
                "stillimage",
                "-pix_fmt",
                "yuv420p",
                "-t",
                dur_str,
                str(out_git_mp4),
            ]
        else:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(ff_path),
                "-vf",
                f"scale=in_range=pc:out_range=tv,format=yuv420p,fps={FPS}",
                "-c:v",
                "libx264",
                "-r",
                str(FPS),
                "-video_track_timescale",
                "15360",
                "-profile:v",
                "high",
                "-level",
                "4.1",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-tune",
                "stillimage",
                "-pix_fmt",
                "yuv420p",
                "-t",
                dur_str,
                str(out_mp4),
            ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _render_scene4_live_app(
    *,
    browser: Any,
    base_url: str,
    ffmpeg_bin: str,
    target_frames: int,
    out_mp4: Path,
) -> None:
    """Scene 4: Clean 3-tab live walkthrough (Tab 1: Cursor 04-data-use.md L0011, Tab 2: $24k SaaS clause + 20.4% surgical redline, Tab 3: OpenRouter single-model ZDR routing)."""
    ctx = browser.new_context(
        viewport={"width": 1920, "height": 1080},
        device_scale_factor=1,
        permissions=["clipboard-read", "clipboard-write"],
    )
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base_url, wait_until="networkidle")
    page.wait_for_selector("#api-mode-badge.is-live", state="attached")
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    page.wait_for_timeout(150)

    total_s = max(34.0, target_frames / float(FPS))
    scroll_budget_s = 3.00
    avail_s = max(28.0, total_s - scroll_budget_s)

    rec = SceneVideoRecorder(page, ffmpeg_bin, out_mp4)

    # Tab 1 (~34% of scene): Pick Cursor, show plain-English Data Use table, open 04-data-use.md centered on L0011 (abuse-detector & non-ZDR exception!)
    rec.hold(avail_s * 0.04)
    page.locator("[data-quick-domain='cursor.com']").click()
    page.wait_for_function("() => document.getElementById('decision-domain-pill')?.textContent?.trim() === 'cursor.com'")
    rec.hold(avail_s * 0.13, refresh_first=True)

    rec.scroll_selector("#five-checks-list .check-row-card:first-child", top_pad=88.0, duration_s=0.55)
    page.locator("#five-checks-list .check-row-card:first-child .proof-drawer-summary").click()
    rec.hold(avail_s * 0.02, refresh_first=True)
    data_use_btn = page.locator("#five-checks-list .check-row-card:first-child button[data-preview-doc='04-data-use.md']")
    if data_use_btn.count() > 0 and data_use_btn.first.is_visible():
        data_use_btn.first.click()
    else:
        btns = page.locator("#five-checks-list .check-row-card:first-child button[data-preview-doc]")
        (btns.nth(1) if btns.count() > 1 else btns.first).click()
    page.wait_for_function("() => !document.getElementById('doc-drawer-backdrop').classList.contains('hidden')")
    page.wait_for_function("() => document.querySelectorAll('#drawer-lines-wrap .doc-line-row').length > 0")
    center_btn = page.locator("#btn-center-cited-line")
    if center_btn.is_visible():
        center_btn.click()
    page.evaluate(
        """() => {
          const wrap = document.getElementById('drawer-lines-wrap');
          const hi = wrap && wrap.querySelector('.doc-line-row.is-highlighted');
          if (wrap && hi) {
            const target = Math.max(0, hi.offsetTop - Math.round(wrap.clientHeight * 0.34));
            wrap.scrollTo({ top: target, behavior: 'instant' });
          }
        }"""
    )
    page.wait_for_timeout(100)
    rec.hold(max(4.8, avail_s * 0.15), refresh_first=True)
    page.locator("#btn-close-doc-drawer").click()
    rec.hold(0.30, refresh_first=True)

    # Tab 2 (~34% of scene): Open Paste Clause tab, paste 3-sentence SaaS clause with $24,000 fee + 365-day prompt retention loophole, run live ZeroGPU redliner
    rec.smooth_scroll_to(0.0, duration_s=0.45)
    page.locator("#tab-btn-workbench").click()
    page.wait_for_function("() => !document.getElementById('tab-panel-workbench').classList.contains('hidden')")
    commercial_loophole_clause = (
        "Customer shall pay a $24,000 annual subscription fee for 50 enterprise seats, invoiced quarterly under Delaware law. "
        "Provider will not use Customer Data to train foundation models. "
        "Notwithstanding the foregoing, Provider may retain Customer Prompts and error logs for 365 days to train and evaluate Provider AI models."
    )
    page.locator("#workbench-input-textarea").fill(commercial_loophole_clause)
    rec.hold(avail_s * 0.10, refresh_first=True)

    page.locator("#btn-run-workbench").click()
    rec.hold(0.40, refresh_first=True)
    page.wait_for_function(
        "() => document.getElementById('workbench-results-body')?.textContent?.includes('All 4 checks passed')",
        timeout=45000,
    )
    rec.scroll_selector("#workbench-output-card", top_pad=36.0, duration_s=0.40)
    rec.hold(avail_s * 0.23, refresh_first=True)

    # Tab 3 (~32% of scene): Switch top vendor to openrouter.ai first, open AI Routing & Retention on ONE consistent model (google/gemma-4-26b-a4b-it), and copy config
    rec.smooth_scroll_to(0.0, duration_s=0.45)
    openrouter_chip = page.locator("[data-quick-domain='openrouter.ai']")
    if openrouter_chip.is_visible():
        openrouter_chip.click()
        page.wait_for_function("() => document.getElementById('decision-domain-pill')?.textContent?.trim() === 'openrouter.ai'")
    page.locator("#tab-btn-router").click()
    page.wait_for_function("() => !document.getElementById('tab-panel-router').classList.contains('hidden')")
    page.wait_for_function("() => document.querySelectorAll('#zdr-endpoints-tbody tr').length > 0", timeout=15000)
    rec.hold(avail_s * 0.14, refresh_first=True)

    rec.scroll_selector("#zdr-config-footer", top_pad=360.0, duration_s=0.55)
    rec.hold(avail_s * 0.08, refresh_first=True)

    copy_btn = page.locator("#btn-copy-zdr-config")
    if copy_btn.is_visible() and copy_btn.is_enabled():
        copy_btn.click()

    rec.pad_to_exact_frames(target_frames)
    rec.finish()
    ctx.close()
    if errors:
        raise RuntimeError(f"Scene 4 JS errors: {errors}")


def _render_scene5_santa_mode(
    *,
    browser: Any,
    base_url: str,
    ffmpeg_bin: str,
    target_frames: int,
    out_mp4: Path,
) -> None:
    """Scene 5: Live Santa Mode (Litil Claus Check) on Cursor with smooth 30fps snowfall, mute toggle, and open workshop receipts."""
    ctx = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{base_url}/?theme=santa", wait_until="networkidle")
    page.wait_for_selector("#api-mode-badge.is-live", state="attached")
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    page.wait_for_timeout(150)

    # Take deterministic frame-by-frame control of snowfall so snow falls silky smooth at 30fps
    page.evaluate(
        """() => {
          if (typeof snowRuntime !== 'undefined' && snowRuntime.rafId) {
            cancelAnimationFrame(snowRuntime.rafId);
            snowRuntime.rafId = 0;
          }
          window.__simTs = 100.0;
          window.__stepSnow = (dtMs) => {
            window.__simTs += dtMs;
            const canvas = document.getElementById('claus-snow-canvas');
            if (canvas && typeof drawSnowflakeFrame === 'function') {
              const c = canvas.getContext('2d');
              if (c) drawSnowflakeFrame(c, window.__simTs);
            }
          };
        }"""
    )

    rec = SceneVideoRecorder(page, ffmpeg_bin, out_mp4)

    def step_frames(n: int) -> None:
        for _ in range(max(0, int(n))):
            if rec.frame_count >= target_frames:
                break
            page.evaluate("() => window.__stepSnow && window.__stepSnow(33.333)")
            rec.capture_frame(animations="allow")

    def smooth_snow_scroll(target_y: float, duration_s: float) -> None:
        scroll_frames = min(max(1, target_frames - rec.frame_count), int(round(duration_s * FPS)))
        start_y = float(page.evaluate("() => window.scrollY || 0"))
        for i in range(1, scroll_frames + 1):
            ny = start_y + (target_y - start_y) * _ease_in_out_cubic(i / max(1, scroll_frames))
            page.evaluate("(y) => window.scrollTo(0, y)", ny)
            page.evaluate("() => window.__stepSnow && window.__stepSnow(33.333)")
            rec.capture_frame(animations="allow")

    # 1. Select Cursor so Cursor's Naughty/Nice verdict & rhyming header are visible (0.0s -> ~9.6s)
    step_frames(int(round(1.0 * FPS)))
    page.locator("[data-quick-domain='cursor.com']").click()
    page.wait_for_function("() => document.getElementById('decision-domain-pill')?.textContent?.trim() === 'cursor.com'")
    step_frames(int(round(5.4 * FPS)))

    cursor_checks_y = float(
        page.evaluate(
            """() => {
              const el = document.querySelector('#five-checks-list .check-row-card:first-child');
              if (!el) return 320;
              return Math.max(0, (window.scrollY || 0) + el.getBoundingClientRect().top - 88);
            }"""
        )
    )
    smooth_snow_scroll(cursor_checks_y, 0.55)
    step_frames(int(round(2.4 * FPS)))

    # 2. At ~9.6s (right as VO says "lets you test a sample Santa Clause contract..."), load 'The Santa Clause' test contract
    smooth_snow_scroll(0.0, 0.45)
    toggle_paste = page.locator("#btn-toggle-paste-rider")
    if toggle_paste.is_visible():
        toggle_paste.click()
    step_frames(int(round(0.55 * FPS)))
    santa_btn = page.locator("#btn-paste-santa-clause")
    if santa_btn.is_visible():
        santa_btn.click()
        page.wait_for_function(
            "() => document.getElementById('attached-paper-name')?.textContent?.trim() === 'the-santa-clause-msa.md' && document.getElementById('paste-contract-drawer')?.classList.contains('hidden')",
            timeout=10000,
        )
    step_frames(int(round(4.1 * FPS)))

    # 3. At ~15.0s ("and writes up the findings in rhyme while keeping every exact quote..."), scroll to Santa Clause rhyming checks + receipts
    santa_checks_y = float(
        page.evaluate(
            """() => {
              const el = document.querySelector('#five-checks-list .check-row-card:first-child');
              if (!el) return 320;
              return Math.max(0, (window.scrollY || 0) + el.getBoundingClientRect().top - 84);
            }"""
        )
    )
    smooth_snow_scroll(santa_checks_y, 0.65)
    receipt_sum = page.locator("#five-checks-list .check-row-card:first-child .proof-drawer-summary")
    if receipt_sum.is_visible():
        receipt_sum.click()

    step_frames(max(0, target_frames - rec.frame_count))
    rec.finish()
    ctx.close()
    if errors:
        raise RuntimeError(f"Scene 5 JS errors: {errors}")


def _scene_cache_key(scene: dict[str, Any], frames: int, extra_payload: Any = None) -> str:
    blob = json.dumps(
        {
            "v": TEMPLATE_VERSION,
            "scene": scene["scene"],
            "id": scene["id"],
            "frames": frames,
            "slide": scene.get("slide"),
            "extra": extra_payload,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _ensure_gitsafe_scene_clip(
    ffmpeg_bin: str,
    src_mp4: Path,
    dst_mp4: Path,
    target_kbps: int,
) -> Path:
    if dst_mp4.is_file() and dst_mp4.stat().st_size > 2000:
        return dst_mp4
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_mp4),
            "-c:v",
            "libx264",
            "-b:v",
            f"{target_kbps}k",
            "-maxrate",
            f"{int(target_kbps * 1.35)}k",
            "-bufsize",
            f"{int(target_kbps * 2.0)}k",
            "-preset",
            "superfast",
            "-tune",
            "stillimage",
            "-r",
            str(FPS),
            "-video_track_timescale",
            "15360",
            "-profile:v",
            "high",
            "-level",
            "4.1",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst_mp4


def _render_all_scenes(
    *,
    scenes: list[dict[str, Any]],
    audio_chapters: list[dict[str, Any]],
    speedups: dict[str, Any],
    ffmpeg_bin: str,
    scene_cache_dir: Path,
    force_rerender_live: bool,
) -> tuple[list[Path], list[Path]]:
    scene_cache_dir.mkdir(parents=True, exist_ok=True)
    chapters_by_num = {int(c["scene"]): c for c in audio_chapters}
    frames_by_num = {int(c["scene"]): int(c["frames"]) for c in audio_chapters}

    plan: list[tuple[dict[str, Any], int, Path, Path, bool]] = []
    need_browser = False
    need_live_srv = False
    for sc in scenes:
        num = int(sc["scene"])
        frames = frames_by_num[num]
        ch_meta = chapters_by_num[num]
        if num == 7:
            extra: Any = {"tracks": speedups["tracks"], "cues": ch_meta.get("highlight_cues"), "rev": "s7_v6_synced"}
        elif num == 6:
            extra = {"cues": ch_meta.get("highlight_cues"), "rev": "s6_v6_synced"}
        elif num == 5:
            extra = "scene5_v6_santa_clause"
        elif num == 4:
            extra = "scene4_v3_atomic_24k"
        elif num == 8:
            extra = "s8_v6_exact2dec"
        else:
            extra = None
        key = _scene_cache_key(sc, frames, extra_payload=extra)
        clip_mp4 = scene_cache_dir / f"scene_{num:02d}_{key}.mp4"
        git_mp4 = scene_cache_dir / f"scene_{num:02d}_{key}_gitsafe.mp4"
        is_live = num in (4, 5)
        cached = (
            clip_mp4.is_file()
            and clip_mp4.stat().st_size > 10_000
            and not (is_live and force_rerender_live)
            and not (num == 1 and not POSTER_PATH.is_file())
        )
        if not cached:
            need_browser = True
            if is_live:
                need_live_srv = True
        plan.append((sc, frames, clip_mp4, git_mp4, cached))

    srv = None
    srv_thread = None
    base_url = ""
    if need_live_srv:
        from carveout import live_auditor, web_api

        live_auditor.is_live_baseten_enabled = lambda: False  # type: ignore[assignment]
        srv = web_api.create_server("127.0.0.1", 0)
        port = int(srv.server_address[1])
        base_url = f"http://127.0.0.1:{port}"
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()

    clip_paths: list[Path] = []
    gitsafe_clips: list[Path] = []
    try:
        if need_browser:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True)
                try:
                    for sc, frames, clip_mp4, git_mp4, cached in plan:
                        num = int(sc["scene"])
                        kbps = 235 if num in (4, 5) else 185
                        clip_paths.append(clip_mp4)
                        if cached:
                            print(f"Scene {num} ({sc['id']}): using cached clip ({frames} frames)")
                        else:
                            print(f"Scene {num} ({sc['id']}): rendering {frames} frames...")
                            if num == 1:
                                _render_motion_scene_to_mp4(
                                    browser=browser,
                                    ffmpeg_bin=ffmpeg_bin,
                                    html=_motion_scene1_html(sc),
                                    target_frames=frames,
                                    out_mp4=clip_mp4,
                                    out_git_mp4=git_mp4,
                                    git_kbps=kbps,
                                    poster_at_norm=0.92,
                                )
                            elif num == 2:
                                _render_motion_scene_to_mp4(
                                    browser=browser,
                                    ffmpeg_bin=ffmpeg_bin,
                                    html=_motion_scene2_html(sc),
                                    target_frames=frames,
                                    out_mp4=clip_mp4,
                                    out_git_mp4=git_mp4,
                                    git_kbps=kbps,
                                )
                            elif num == 3:
                                _render_motion_scene_to_mp4(
                                    browser=browser,
                                    ffmpeg_bin=ffmpeg_bin,
                                    html=_motion_scene3_html(sc),
                                    target_frames=frames,
                                    out_mp4=clip_mp4,
                                    out_git_mp4=git_mp4,
                                    git_kbps=kbps,
                                )
                            elif num == 4:
                                _render_scene4_live_app(
                                    browser=browser,
                                    base_url=base_url,
                                    ffmpeg_bin=ffmpeg_bin,
                                    target_frames=frames,
                                    out_mp4=clip_mp4,
                                )
                            elif num == 5:
                                _render_scene5_santa_mode(
                                    browser=browser,
                                    base_url=base_url,
                                    ffmpeg_bin=ffmpeg_bin,
                                    target_frames=frames,
                                    out_mp4=clip_mp4,
                                )
                            elif num == 6:
                                _render_motion_scene_to_mp4(
                                    browser=browser,
                                    ffmpeg_bin=ffmpeg_bin,
                                    html=_motion_scene6_html(sc, chapters_by_num[6]["highlight_cues"]),
                                    target_frames=frames,
                                    out_mp4=clip_mp4,
                                    out_git_mp4=git_mp4,
                                    git_kbps=kbps,
                                )
                            elif num == 7:
                                _render_motion_scene_to_mp4(
                                    browser=browser,
                                    ffmpeg_bin=ffmpeg_bin,
                                    html=_motion_scene7_html(sc, speedups, chapters_by_num[7]["highlight_cues"]),
                                    target_frames=frames,
                                    out_mp4=clip_mp4,
                                    out_git_mp4=git_mp4,
                                    git_kbps=kbps,
                                )
                            elif num == 8:
                                _render_motion_scene_to_mp4(
                                    browser=browser,
                                    ffmpeg_bin=ffmpeg_bin,
                                    html=_motion_scene8_html(sc),
                                    target_frames=frames,
                                    out_mp4=clip_mp4,
                                    out_git_mp4=git_mp4,
                                    git_kbps=kbps,
                                )
                        gitsafe_clips.append(_ensure_gitsafe_scene_clip(ffmpeg_bin, clip_mp4, git_mp4, kbps))
                finally:
                    browser.close()
        else:
            for sc, frames, clip_mp4, git_mp4, _ in plan:
                num = int(sc["scene"])
                print(f"Scene {num} ({sc['id']}): using cached clip ({frames} frames)")
                clip_paths.append(clip_mp4)
                kbps = 235 if num in (4, 5) else 185
                gitsafe_clips.append(_ensure_gitsafe_scene_clip(ffmpeg_bin, clip_mp4, git_mp4, kbps))
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        if srv_thread is not None:
            srv_thread.join(timeout=5.0)

    return clip_paths, gitsafe_clips


def _mux_and_verify(
    *,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    clip_paths: list[Path],
    gitsafe_clips: list[Path],
    master_m4a: Path,
    gitsafe_m4a: Path,
    total_duration_s: float,
    work_dir: Path,
    preview_dir: Path | None,
) -> dict[str, Any]:
    concat_vid = work_dir / "video_concat.txt"
    concat_vid.write_text("".join(f"file '{p.as_posix()}'\n" for p in clip_paths), encoding="utf-8")
    silent_concat_mp4 = work_dir / "silent_concat.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_vid),
            "-c:v",
            "copy",
            str(silent_concat_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # 1. Master 1080p MP4 (written to work_dir and copied to preview_dir so NO *_master.mp4 stays in VIDEO_DIR)
    master_mp4_path = work_dir / "litil_clause_check_founder_walkthrough_1080p.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(silent_concat_mp4),
            "-i",
            str(master_m4a),
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(master_mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(master_mp4_path, preview_dir / "litil_clause_check_founder_walkthrough_1080p.mp4")
    LEGACY_MASTER_MP4_PATH.unlink(missing_ok=True)

    # 2. Git-safe < 9.4 MB 1080p MP4 (instant stream-copy per-scene clips + cached 96k AAC)
    concat_git = work_dir / "gitsafe_concat.txt"
    concat_git.write_text("".join(f"file '{p.as_posix()}'\n" for p in gitsafe_clips), encoding="utf-8")
    silent_git_mp4 = work_dir / "silent_git.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_git),
            "-c:v",
            "copy",
            str(silent_git_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(silent_git_mp4),
            "-i",
            str(gitsafe_m4a),
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(GITSAFE_MP4_PATH),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if GITSAFE_MP4_PATH.stat().st_size >= MAX_GITSAFE_BYTES:
        audio_kbps = 96
        target_total_bytes = 8_950_000
        video_kbps = max(180, int((target_total_bytes * 8.0) / max(30.0, total_duration_s) / 1000.0) - audio_kbps)
        passlog = work_dir / "x264_2pass"
        for attempt_kbps in (video_kbps, int(video_kbps * 0.85), int(video_kbps * 0.72)):
            for p_idx in (1, 2):
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(silent_concat_mp4),
                    "-i",
                    str(gitsafe_m4a),
                    "-c:v",
                    "libx264",
                    "-b:v",
                    f"{attempt_kbps}k",
                    "-maxrate",
                    f"{int(attempt_kbps * 1.45)}k",
                    "-bufsize",
                    f"{int(attempt_kbps * 2.0)}k",
                    "-preset",
                    "superfast",
                    "-threads",
                    "0",
                    "-tune",
                    "stillimage",
                    "-pix_fmt",
                    "yuv420p",
                    "-pass",
                    str(p_idx),
                    "-passlogfile",
                    str(passlog),
                ]
                if p_idx == 1:
                    cmd.extend(["-an", "-f", "mp4", "/dev/null"])
                else:
                    cmd.extend(
                        [
                            "-c:a",
                            "copy",
                            "-movflags",
                            "+faststart",
                            "-shortest",
                            str(GITSAFE_MP4_PATH),
                        ]
                    )
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if GITSAFE_MP4_PATH.stat().st_size < MAX_GITSAFE_BYTES:
                break

    assert GITSAFE_MP4_PATH.stat().st_size < MAX_GITSAFE_BYTES, (
        f"Git-safe MP4 size {GITSAFE_MP4_PATH.stat().st_size} >= {MAX_GITSAFE_BYTES}"
    )

    def probe_file(mp: Path) -> dict[str, Any]:
        raw = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,sample_rate,channels:format=duration,size",
                "-of",
                "json",
                str(mp),
            ],
            text=True,
        )
        info = json.loads(raw)
        v_s = next(s for s in info["streams"] if s["codec_type"] == "video")
        a_s = next(s for s in info["streams"] if s["codec_type"] == "audio")
        vol = subprocess.run(
            [ffmpeg_bin, "-i", str(mp), "-vn", "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        m_mean = re.search(r"mean_volume:\s*([-0-9.]+)\s*dB", vol.stderr)
        m_max = re.search(r"max_volume:\s*([-0-9.]+)\s*dB", vol.stderr)
        return {
            "file": mp.name,
            "bytes": mp.stat().st_size,
            "duration_s": round(float(info["format"]["duration"]), 3),
            "width": int(v_s["width"]),
            "height": int(v_s["height"]),
            "video_codec": v_s["codec_name"],
            "audio_codec": a_s["codec_name"],
            "sample_rate": int(a_s["sample_rate"]),
            "channels": int(a_s["channels"]),
            "mean_volume_db": float(m_mean.group(1)) if m_mean else None,
            "max_volume_db": float(m_max.group(1)) if m_max else None,
        }

    master_probe = probe_file(master_mp4_path)
    gitsafe_probe = probe_file(GITSAFE_MP4_PATH)
    assert master_probe["width"] == 1920 and master_probe["height"] == 1080
    assert gitsafe_probe["width"] == 1920 and gitsafe_probe["height"] == 1080
    assert (master_probe["mean_volume_db"] or -99.0) > -26.0
    assert VTT_PATH.stat().st_size > 400
    assert POSTER_PATH.stat().st_size > 10_000

    return {
        "master": master_probe,
        "gitsafe": gitsafe_probe,
        "vtt_bytes": VTT_PATH.stat().st_size,
        "poster_bytes": POSTER_PATH.stat().st_size,
        "_master_tmp_path": master_mp4_path,
    }


def extract_scene_qa_frames(ffmpeg_bin: str, source_mp4: Path, chapters: list[dict[str, Any]], qa_dir: Path) -> list[Path]:
    qa_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ch in chapters:
        num = int(ch["scene"])
        s0, s1 = float(ch["start_s"]), float(ch["end_s"])
        dur = s1 - s0
        mid_s = s0 + 0.55 * dur
        if num == 1:
            mid_s = s0 + 0.88 * dur
        elif num == 2:
            mid_s = s0 + 0.88 * dur
        elif num == 3:
            mid_s = s0 + 0.86 * dur
        elif num == 4:
            mid_s = s0 + 0.86 * dur
        elif num == 5:
            mid_s = s0 + 0.78 * dur
        elif num == 6:
            mid_s = s0 + 0.90 * dur
        elif num == 7:
            mid_s = s0 + 0.88 * dur
        elif num == 8:
            mid_s = s0 + 0.86 * dur
        out_png = qa_dir / f"scene_{num:02d}_qa.png"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{mid_s:.3f}",
                "-i",
                str(source_mp4),
                "-frames:v",
                "1",
                str(out_png),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        paths.append(out_png)
        if num == 4:
            for tag, frac in (("scene_04a_proof_drawer.png", 0.26), ("scene_04b_word_diff.png", 0.56), ("scene_04c_zdr_routing.png", 0.92)):
                sub_png = qa_dir / tag
                subprocess.run(
                    [ffmpeg_bin, "-y", "-ss", f"{s0 + frac * dur:.3f}", "-i", str(source_mp4), "-frames:v", "1", str(sub_png)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        elif num == 5:
            sub_png = qa_dir / "scene_05a_header.png"
            subprocess.run(
                [ffmpeg_bin, "-y", "-ss", f"{s0 + 0.22 * dur:.3f}", "-i", str(source_mp4), "-frames:v", "1", str(sub_png)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description="Render 1080p ElevenLabs-narrated founder walkthrough video.")
    ap.add_argument("--voice-id", default=DEFAULT_VOICE_ID)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--refresh-speedups", action="store_true", help="Refresh speedup_metrics.json, Scene 7 copy & audio, and remux.")
    ap.add_argument("--force-live", action="store_true", help="Force re-capture of live app scenes 4 and 5 even if cached.")
    ap.add_argument("--preview-dir", type=Path, default=None, help="Optional preview dir to copy rendered walkthrough MP4.")
    ap.add_argument("--qa-frames-dir", type=Path, default=None, help="Optional dir to dump 1 PNG QA frame per scene.")
    args = ap.parse_args()

    el_api_key = _load_elevenlabs_key()
    # Load free/partner verification tokens (HF_TOKEN for private ZeroGPU Ministral-3-8B Space + WHITECIRCLE_API_KEY)
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s.startswith("export "):
                s = s[7:].strip()
            if s and not s.startswith("#") and "=" in s:
                ek, ev = s.split("=", 1)
                ek = ek.strip()
                if ek in ("WHITECIRCLE_API_KEY", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
                    os.environ.setdefault(ek, ev.strip().strip("'\""))
    # Blank paid external LLM/crawl keys so local web_api incurs $0 metered spend
    for k in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "XAI_API_KEY",
        "FIRECRAWL_API_KEY",
        "BASETEN_API_KEY",
    ):
        os.environ[k] = ""
    os.environ.pop("CARVEOUT_DISABLE_ZEROGPU", None)
    os.environ["CARVEOUT_DISABLE_LIVE_BASETEN"] = "1"

    ffmpeg_bin = _resolve_bin("ffmpeg", "/opt/homebrew/bin/ffmpeg")
    ffprobe_bin = _resolve_bin("ffprobe", "/opt/homebrew/bin/ffprobe")

    if DEFAULT_SPEEDUPS_PATH.is_file():
        speedups = json.loads(DEFAULT_SPEEDUPS_PATH.read_text(encoding="utf-8"))
    else:
        speedups = write_speedup_metrics(DEFAULT_SPEEDUPS_PATH)

    bundle = json.loads(AUDITED_COPY_PATH.read_text(encoding="utf-8"))
    scenes = bundle["scenes"]
    # Keep Scene 7 strictly synced to live speedup_metrics.json
    s7_dyn = build_dynamic_scene7_copy(speedups)
    for sc in scenes:
        if int(sc["scene"]) == 7:
            sc["voiceover"] = s7_dyn["voiceover"]
            sc["slide"] = s7_dyn["slide"]
            break
    AUDITED_COPY_PATH.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tmp_root = Path(tempfile.gettempdir())
    el_cache_dir = tmp_root / "litil_elevenlabs_cache"
    scene_cache_dir = tmp_root / "litil_scene_cache"

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="litil_walkthrough_work_") as tmp_s:
        work_dir = Path(tmp_s)
        audio_bundle = synthesize_all_audio(
            scenes=scenes,
            el_api_key=el_api_key,
            voice_id=args.voice_id,
            model_id=args.model_id,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            work_dir=work_dir,
            cache_dir=el_cache_dir,
        )
        clip_paths, gitsafe_clips = _render_all_scenes(
            scenes=scenes,
            audio_chapters=audio_bundle["chapters"],
            speedups=speedups,
            ffmpeg_bin=ffmpeg_bin,
            scene_cache_dir=scene_cache_dir,
            force_rerender_live=bool(args.force_live),
        )
        media_probe = _mux_and_verify(
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            clip_paths=clip_paths,
            gitsafe_clips=gitsafe_clips,
            master_m4a=audio_bundle["master_m4a"],
            gitsafe_m4a=audio_bundle["gitsafe_m4a"],
            total_duration_s=audio_bundle["total_duration_s"],
            work_dir=work_dir,
            preview_dir=args.preview_dir,
        )
        master_tmp_mp4 = media_probe.pop("_master_tmp_path")
        qa_frames: list[str] = []
        if args.qa_frames_dir is not None:
            qa_frames = [p.name for p in extract_scene_qa_frames(ffmpeg_bin, master_tmp_mp4, audio_bundle["chapters"], args.qa_frames_dir)]

    elapsed = round(time.monotonic() - t0, 2)
    receipt = {
        "render_elapsed_s": elapsed,
        "voice_id": args.voice_id,
        "model_id": args.model_id,
        "elevenlabs_chars_live": audio_bundle["elevenlabs_chars_live"],
        "elevenlabs_chars_cached": audio_bundle["elevenlabs_chars_cached"],
        "total_duration_s": audio_bundle["total_duration_s"],
        "total_frames": audio_bundle["total_frames"],
        "fps": FPS,
        "chapters": audio_bundle["chapters"],
        "media_probe": media_probe,
        "qa_frames": qa_frames,
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    # Security audit on every written text file
    secrets = _load_live_env_secret_values(REPO_ROOT / ".env")
    for fp in (RECEIPT_PATH, VTT_PATH, AUDITED_COPY_PATH, DEFAULT_SPEEDUPS_PATH):
        viols = scan_text_blob(fp.name, fp.read_text(encoding="utf-8"), secrets)
        if viols:
            raise RuntimeError(f"Security violation in {fp.name}: {viols}")

    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
