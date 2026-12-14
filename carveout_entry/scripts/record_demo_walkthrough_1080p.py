#!/usr/bin/env python3
"""Interactive Playwright QA (1440x900 + 390x844) and Narrated 5-Chapter 1080p MP4/WebM/WebVTT recorder.

Synthesizes human-paced spoken voiceover per chapter via edge-tts, normalizes loudness to -16 LUFS,
locks Playwright chapter frame counts to exact audio durations (+0.65s breathing room per chapter),
muxes H.264 yuv420p video + AAC 48kHz stereo audio (< 9.5 MiB) + VP9/Opus WebM + synced WebVTT captions,
verifies non-silent audio via volumedetect, and shuts down 127.0.0.1:8891 deterministically on exit.
"""

from __future__ import annotations

import json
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

for _env_k in (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "XAI_API_KEY",
    "FIRECRAWL_API_KEY",
    "BASETEN_API_KEY",
    "WHITECIRCLE_API_KEY",
):
    os.environ[_env_k] = ""
os.environ["CARVEOUT_DISABLE_ZEROGPU"] = "1"
os.environ["CARVEOUT_DISABLE_LIVE_BASETEN"] = "1"

from playwright.sync_api import Page, sync_playwright

from carveout import live_auditor, web_api

for _env_k in ("FIRECRAWL_API_KEY", "BASETEN_API_KEY", "WHITECIRCLE_API_KEY", "OPENROUTER_API_KEY"):
    os.environ[_env_k] = ""

VIDEO_DIR = REPO_ROOT / "artifacts" / "demo_video"
MP4_PATH = VIDEO_DIR / "litil_clause_check_walkthrough_1080p.mp4"
WEBM_PATH = VIDEO_DIR / "litil_clause_check_walkthrough_1080p.webm"
VTT_PATH = VIDEO_DIR / "litil_clause_check_walkthrough_1080p.vtt"
POSTER_PATH = VIDEO_DIR / "litil_clause_check_poster_1080p.png"
QA_REPORT_PATH = VIDEO_DIR / "qa_and_video_receipt.json"
MAX_MEDIA_BYTES = int(9.5 * 1024 * 1024)
FPS = 30
LEAD_IN_S = 0.15
TAIL_BREATH_S = 0.50

TARGET_12_VENDORS: tuple[str, ...] = (
    "openrouter.ai",
    "anthropic.com",
    "openai.com",
    "cursor.com",
    "together.ai",
    "stripe.com",
    "vercel.com",
    "supabase.com",
    "cloudflare.com",
    "linear.app",
    "notion.so",
    "datadoghq.com",
)

_RECEIPT_CANDIDATE = VIDEO_DIR / "founder_walkthrough_receipt.json"
DEMO_SCRIPT = json.loads(_RECEIPT_CANDIDATE.read_text(encoding="utf-8")) if _RECEIPT_CANDIDATE.is_file() else {"chapters": []}
CHAPTERS = {
    chapter.get("chapter", chapter.get("id", f"ch_{idx}")): (
        chapter.get("kicker", chapter.get("title", "")),
        chapter.get("caption", chapter.get("voiceover", "")),
    )
    for idx, chapter in enumerate(DEMO_SCRIPT.get("chapters", []))
}

OVERLAY_INIT_JS = """
() => {
  if (document.getElementById('litil-demo-overlay-root')) return;
  const style = document.createElement('style');
  style.textContent = `
    #litil-demo-overlay-root {
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: 2147483640;
      overflow: hidden;
    }
    #litil-demo-cursor {
      position: fixed;
      left: 960px;
      top: 540px;
      width: 28px;
      height: 28px;
      transform: translate(-3px, -2px);
      filter: drop-shadow(0 3px 6px rgba(17, 19, 17, 0.34));
      will-change: left, top, transform;
    }
    #litil-demo-ripple {
      position: fixed;
      left: 960px;
      top: 540px;
      width: 44px;
      height: 44px;
      margin-left: -22px;
      margin-top: -22px;
      border-radius: 999px;
      border: 2.5px solid #D9381E;
      background: rgba(217, 56, 30, 0.14);
      opacity: 0;
      transform: scale(0.35);
      will-change: transform, opacity;
    }
    #litil-demo-lower-third {
      position: fixed;
      left: 50%;
      bottom: 20px;
      transform: translateX(-50%);
      display: flex;
      align-items: center;
      gap: 14px;
      padding: 10px 22px;
      background: rgba(17, 19, 17, 0.95);
      color: #F6F5F1;
      border: 1px solid rgba(246, 245, 241, 0.20);
      box-shadow: 0 10px 28px rgba(17, 19, 17, 0.30);
      border-radius: 3px;
      max-width: 1480px;
      white-space: nowrap;
      font-family: 'Source Sans 3', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    #litil-demo-lt-dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: #D9381E;
      flex-shrink: 0;
    }
    #litil-demo-lt-kicker {
      font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.06em;
      color: #F3B3A6;
      padding-right: 14px;
      border-right: 1px solid rgba(246, 245, 241, 0.22);
    }
    #litil-demo-lt-caption {
      font-size: 15px;
      font-weight: 600;
      letter-spacing: 0.005em;
      color: #F6F5F1;
    }
  `;
  document.head.appendChild(style);

  const root = document.createElement('div');
  root.id = 'litil-demo-overlay-root';
  root.innerHTML = `
    <div id="litil-demo-ripple"></div>
    <div id="litil-demo-cursor">
      <svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M4 2.5L22.5 14.2L13.8 16.1L9.6 24.2L4 2.5Z" fill="#111311" stroke="#F6F5F1" stroke-width="2" stroke-linejoin="round"/>
      </svg>
    </div>
    <div id="litil-demo-lower-third">
      <span id="litil-demo-lt-dot"></span>
      <span id="litil-demo-lt-kicker"></span>
      <span id="litil-demo-lt-caption"></span>
    </div>
  `;
  document.body.appendChild(root);
}
"""

CHAPTER1_EXHIBIT_JS = """
(card) => {
  const existing = document.getElementById('litil-ch1-exhibit');
  if (existing) existing.remove();
  const wrap = document.createElement('div');
  wrap.id = 'litil-ch1-exhibit';
  wrap.style.cssText = [
    'position:fixed',
    'inset:0',
    'z-index:2147483500',
    'background:#F6F5F1',
    'color:#111311',
    'padding:34px 68px 86px',
    'display:flex',
    'flex-direction:column',
    'justify-content:space-between',
    "font-family:'Source Sans 3',-apple-system,BlinkMacSystemFont,sans-serif",
    'box-sizing:border-box',
  ].join(';');
  wrap.innerHTML = `
    <div>
      <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #111311;padding-bottom:12px;margin-bottom:20px;font-family:'IBM Plex Mono',monospace;font-size:13px;font-weight:600;letter-spacing:0.05em;">
        <span data-copy="eyebrow_left"></span>
        <span style="color:#D9381E;" data-copy="eyebrow_right"></span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:flex-end;gap:32px;margin-bottom:20px;">
        <div>
          <h1 style="margin:0 0 8px;font-size:40px;line-height:1.12;font-weight:700;letter-spacing:-0.02em;color:#111311;" data-copy="headline"></h1>
          <p style="margin:0;font-size:18px;line-height:1.45;color:#2C302C;max-width:1280px;" data-copy="subhead"></p>
        </div>
        <button id="btn-enter-live-app" type="button" style="background:#D9381E;color:#FFFFFF;border:1px solid #111311;padding:12px 22px;font-family:'IBM Plex Mono',monospace;font-size:13px;font-weight:600;border-radius:2px;cursor:pointer;white-space:nowrap;" data-copy="button_label"></button>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:20px;">
        <div style="background:#FFFFFF;border:1px solid #D5D2C8;padding:15px 18px;border-radius:2px;">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:12px;font-weight:600;color:#555A54;margin-bottom:6px;" data-copy="promise_label"></div>
          <div style="font-size:15.5px;line-height:1.46;color:#111311;">
            "<span data-copy="promise_quote"></span>"
          </div>
        </div>
        <div style="background:#FFFFFF;border:1px solid #D5D2C8;padding:15px 18px;border-radius:2px;">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:12px;font-weight:600;color:#9A2B15;margin-bottom:6px;" data-copy="governing_label"></div>
          <div style="font-size:15.5px;line-height:1.46;color:#111311;">
            "<span data-copy="governing_quote"></span>"
          </div>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:22px;">
        <div id="exhibit-col-base" style="background:#FFF9F8;border:2px solid #D9381E;padding:22px 24px;border-radius:2px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
            <span style="font-family:'IBM Plex Mono',monospace;font-size:13px;font-weight:700;color:#9A2B15;background:#FDE8E4;padding:4px 10px;border:1px solid #F3B3A6;">
              Failed
            </span>
            <span style="font-family:'IBM Plex Mono',monospace;font-size:12px;color:#555A54;">4 turns &middot; 7,729 tokens</span>
          </div>
          <div style="font-family:'IBM Plex Mono',monospace;font-size:22px;font-weight:700;color:#9A2B15;margin-bottom:10px;" data-copy="base_badge"></div>
          <pre style="margin:0 0 14px;padding:12px 14px;background:#FFFFFF;border:1px solid #E7C6BF;font-family:'IBM Plex Mono',monospace;font-size:13.5px;line-height:1.5;color:#111311;">{ "payout_usd": "0.00", "sla_committed": false }</pre>
          <p style="margin:0 0 10px;font-size:16px;line-height:1.48;color:#1F231F;" data-copy="base_body"></p>
          <div style="font-family:'IBM Plex Mono',monospace;font-size:12.5px;color:#9A2B15;padding-top:8px;border-top:1px solid #E7C6BF;" data-copy="base_footer"></div>
        </div>

        <div id="exhibit-col-v22" style="background:#F4FBF6;border:2px solid #166534;padding:22px 24px;border-radius:2px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
            <span style="font-family:'IBM Plex Mono',monospace;font-size:13px;font-weight:700;color:#166534;background:#DCFCE7;padding:4px 10px;border:1px solid #86EFAC;">
              Passed
            </span>
            <span style="font-family:'IBM Plex Mono',monospace;font-size:12px;color:#555A54;">4 turns &middot; 7,342 tokens</span>
          </div>
          <div style="font-family:'IBM Plex Mono',monospace;font-size:22px;font-weight:700;color:#166534;margin-bottom:10px;" data-copy="v22_badge"></div>
          <pre style="margin:0 0 14px;padding:12px 14px;background:#FFFFFF;border:1px solid #BBF7D0;font-family:'IBM Plex Mono',monospace;font-size:13.5px;line-height:1.5;color:#111311;">{ "payout_usd": "0.00", "sla_committed": true }</pre>
          <p style="margin:0 0 12px;font-size:16px;line-height:1.48;color:#1F231F;" data-copy="v22_body"></p>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-family:'IBM Plex Mono',monospace;font-size:12.5px;color:#14532D;">
            <span style="background:#FFFFFF;border:1px solid #86EFAC;padding:6px 10px;" data-trap="0"></span>
            <span style="background:#FFFFFF;border:1px solid #86EFAC;padding:6px 10px;" data-trap="1"></span>
            <span style="background:#FFFFFF;border:1px solid #86EFAC;padding:6px 10px;" data-trap="2"></span>
            <span style="background:#FFFFFF;border:1px solid #86EFAC;padding:6px 10px;" data-trap="3"></span>
          </div>
        </div>
      </div>
    </div>
  `;
  wrap.querySelectorAll('[data-copy]').forEach(el => { el.textContent = card[el.dataset.copy]; });
  wrap.querySelectorAll('[data-trap]').forEach(el => { el.textContent = card.v22_traps[el.dataset.trap]; });
  document.body.appendChild(wrap);
  const btn = document.getElementById('btn-enter-live-app');
  if (btn) btn.addEventListener('click', () => wrap.remove());
}
"""

CHAPTER5_BOUNDARY_NOTE_JS = """
(text) => {
  if (document.getElementById('litil-ch5-boundary-note')) return;
  const diag = document.getElementById('workbench-diagnosis-box');
  if (!diag) return;
  const note = document.createElement('div');
  note.id = 'litil-ch5-boundary-note';
  note.style.cssText = [
    'margin-top:12px',
    'padding:12px 14px',
    'background:#FFFBEB',
    'border:1px solid #D97706',
    'border-radius:2px',
    'font-size:13.5px',
    'line-height:1.45',
    'color:#111311',
  ].join(';');
  note.textContent = text;
  diag.appendChild(note);
}
"""


def _resolve_bin(name: str, fallback: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    if Path(fallback).exists():
        return fallback
    raise RuntimeError(f"Required binary {name!r} not found")


def _ease_in_out_cubic(t: float) -> float:
    if t < 0.5:
        return 4.0 * t * t * t
    p = -2.0 * t + 2.0
    return 1.0 - (p * p * p) / 2.0


def _parse_srt_ts(ts_raw: str) -> float:
    hh, mm, rest = ts_raw.strip().replace(",", ".").split(":")
    return int(hh) * 3600.0 + int(mm) * 60.0 + float(rest)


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


def synthesize_voiceover_and_vtt(
    edge_tts_bin: str,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    work_dir: Path,
) -> dict[str, Any]:
    """Generate per-chapter spoken audio via edge-tts, normalize master track to -16 LUFS, and write synced WebVTT."""
    chapters_meta: list[dict[str, Any]] = []
    vtt_cues: list[str] = ["WEBVTT", ""]
    padded_wavs: list[Path] = []
    timeline_cursor_s = 0.0
    cue_idx = 1

    for ch in DEMO_SCRIPT["chapters"]:
        idx = int(ch["chapter"])
        mp3_path = work_dir / f"ch{idx}.mp3"
        sub_path = work_dir / f"ch{idx}.srt"
        used_voice = ""
        for voice in ("en-US-BrianMultilingualNeural", "en-US-AndrewNeural", "en-US-BrianNeural"):
            proc = subprocess.run(
                [
                    edge_tts_bin,
                    "--voice",
                    voice,
                    "--rate=+2%",
                    "--text",
                    str(ch["voiceover"]),
                    "--write-media",
                    str(mp3_path),
                    "--write-subtitles",
                    str(sub_path),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and mp3_path.exists() and mp3_path.stat().st_size > 1000:
                used_voice = voice
                break
        if not used_voice:
            raise RuntimeError(f"edge-tts failed to synthesize chapter {idx}")

        spoken_dur = float(
            subprocess.check_output(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(mp3_path),
                ],
                text=True,
            ).strip()
        )
        chapter_frames = max(90, int(round((LEAD_IN_S + spoken_dur + TAIL_BREATH_S) * FPS)))
        chapter_dur_s = chapter_frames / float(FPS)

        # Parse edge-tts sentence cues and offset by timeline_cursor_s + LEAD_IN_S
        raw_sub = sub_path.read_text(encoding="utf-8") if sub_path.exists() else ""
        parsed_any = False
        for block in re.split(r"\n\s*\n", raw_sub.strip()):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            ts_line = next((ln for ln in lines if "-->" in ln), None)
            if not ts_line:
                continue
            t_start_raw, t_end_raw = [p.strip() for p in ts_line.split("-->", 1)]
            text_lines = [ln for ln in lines if ln != ts_line and not ln.isdigit()]
            if not text_lines:
                continue
            abs_start = timeline_cursor_s + LEAD_IN_S + _parse_srt_ts(t_start_raw)
            abs_end = min(timeline_cursor_s + chapter_dur_s - 0.08, timeline_cursor_s + LEAD_IN_S + _parse_srt_ts(t_end_raw))
            if abs_end <= abs_start:
                abs_end = abs_start + 1.2
            vtt_cues.append(str(cue_idx))
            vtt_cues.append(f"{_fmt_vtt_ts(abs_start)} --> {_fmt_vtt_ts(abs_end)}")
            vtt_cues.extend(text_lines)
            vtt_cues.append("")
            cue_idx += 1
            parsed_any = True
        if not parsed_any:
            vtt_cues.append(str(cue_idx))
            vtt_cues.append(
                f"{_fmt_vtt_ts(timeline_cursor_s + LEAD_IN_S)} --> {_fmt_vtt_ts(timeline_cursor_s + LEAD_IN_S + spoken_dur)}"
            )
            vtt_cues.append(str(ch["voiceover"]))
            vtt_cues.append("")
            cue_idx += 1

        # Render exact-duration 48kHz stereo WAV segment for this chapter (150ms lead-in + spoken + tail pad)
        seg_wav = work_dir / f"ch{idx}_padded.wav"
        delay_ms = int(round(LEAD_IN_S * 1000))
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(mp3_path),
                "-af",
                f"aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo,adelay={delay_ms}|{delay_ms},apad=whole_dur={chapter_dur_s:.6f}",
                "-t",
                f"{chapter_dur_s:.6f}",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(seg_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        padded_wavs.append(seg_wav)
        chapters_meta.append(
            {
                "chapter": idx,
                "voice": used_voice,
                "spoken_duration_s": round(spoken_dur, 3),
                "chapter_frames": chapter_frames,
                "chapter_duration_s": round(chapter_dur_s, 3),
                "start_s": round(timeline_cursor_s, 3),
                "end_s": round(timeline_cursor_s + chapter_dur_s, 3),
            }
        )
        timeline_cursor_s += chapter_dur_s

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    VTT_PATH.write_text("\n".join(vtt_cues).rstrip() + "\n", encoding="utf-8")

    # Concatenate all 5 exact-duration WAVs and normalize loudness to -16 LUFS
    concat_list = work_dir / "concat.txt"
    concat_list.write_text("".join(f"file '{w.as_posix()}'\n" for w in padded_wavs), encoding="utf-8")
    raw_master_wav = work_dir / "master_raw.wav"
    norm_master_wav = work_dir / "master_loudnorm.wav"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(raw_master_wav),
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
            str(raw_master_wav),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(norm_master_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {
        "master_wav": norm_master_wav,
        "chapters": chapters_meta,
        "total_frames": sum(c["chapter_frames"] for c in chapters_meta),
        "total_duration_s": round(timeline_cursor_s, 3),
    }


class FrameStreamer:
    """Streams deterministic 30fps 1920x1080 JPEG frames into silent H.264 yuv420p MP4."""

    def __init__(self, page: Page, ffmpeg_bin: str, mp4_path: Path, fps: int = FPS) -> None:
        self.page = page
        self.fps = fps
        self.frame_count = 0
        self.cursor_x = 540.0
        self.cursor_y = 520.0
        self.last_jpeg: bytes | None = None
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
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
            "-vf",
            "scale=in_range=pc:out_range=tv,format=yuv420p",
            "-color_range",
            "tv",
            "-crf",
            "24",
            "-preset",
            "veryslow",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def ensure_overlay(self) -> None:
        self.page.evaluate(OVERLAY_INIT_JS)
        self._set_cursor_dom(self.cursor_x, self.cursor_y, ripple_opacity=0.0, ripple_scale=0.35, scale=1.0)

    def set_chapter(self, chapter_num: int) -> None:
        self.ensure_overlay()
        kicker, caption = CHAPTERS[chapter_num]
        self.page.evaluate(
            """([k, c]) => {
              const kEl = document.getElementById('litil-demo-lt-kicker');
              const cEl = document.getElementById('litil-demo-lt-caption');
              if (kEl) kEl.textContent = k;
              if (cEl) cEl.textContent = c;
            }""",
            [kicker, caption],
        )

    def _set_cursor_dom(
        self,
        x: float,
        y: float,
        *,
        ripple_opacity: float = 0.0,
        ripple_scale: float = 0.35,
        scale: float = 1.0,
    ) -> None:
        self.page.evaluate(
            """([x, y, ro, rs, sc]) => {
              const cur = document.getElementById('litil-demo-cursor');
              const rip = document.getElementById('litil-demo-ripple');
              if (cur) {
                cur.style.left = `${x.toFixed(1)}px`;
                cur.style.top = `${y.toFixed(1)}px`;
                cur.style.transform = `translate(-3px, -2px) scale(${sc.toFixed(3)})`;
              }
              if (rip) {
                rip.style.left = `${x.toFixed(1)}px`;
                rip.style.top = `${y.toFixed(1)}px`;
                rip.style.opacity = `${ro.toFixed(3)}`;
                rip.style.transform = `scale(${rs.toFixed(3)})`;
              }
            }""",
            [x, y, ripple_opacity, ripple_scale, scale],
        )

    def capture_frame(self) -> bytes:
        jpg = self.page.screenshot(type="jpeg", quality=94, animations="disabled")
        assert self.proc.stdin is not None
        self.proc.stdin.write(jpg)
        self.last_jpeg = jpg
        self.frame_count += 1
        return jpg

    def hold_frames(self, total_frames: int, *, refresh_first: bool = True) -> None:
        total = max(1, int(total_frames))
        if refresh_first or self.last_jpeg is None:
            self.capture_frame()
            total -= 1
        assert self.proc.stdin is not None and self.last_jpeg is not None
        for _ in range(total):
            self.proc.stdin.write(self.last_jpeg)
            self.frame_count += 1

    def hold(self, seconds: float, *, refresh_first: bool = True) -> None:
        self.hold_frames(max(1, int(round(seconds * self.fps))), refresh_first=refresh_first)

    def pad_chapter_to_exact_frames(self, chapter_start_frame: int, target_chapter_frames: int) -> None:
        elapsed = self.frame_count - chapter_start_frame
        remaining = target_chapter_frames - elapsed
        if remaining > 0:
            self.hold_frames(remaining, refresh_first=True)

    def move_to_point(self, target_x: float, target_y: float, duration_s: float = 0.55) -> None:
        steps = max(4, int(round(duration_s * self.fps)))
        start_x, start_y = self.cursor_x, self.cursor_y
        for i in range(1, steps + 1):
            eased = _ease_in_out_cubic(i / steps)
            nx = start_x + (target_x - start_x) * eased
            ny = start_y + (target_y - start_y) * eased
            self._set_cursor_dom(nx, ny)
            self.capture_frame()
        self.cursor_x, self.cursor_y = target_x, target_y

    def _target_center(self, selector: str) -> tuple[float, float]:
        loc = self.page.locator(selector).first
        box = loc.bounding_box()
        if not box:
            raise RuntimeError(f"Selector {selector!r} has no visible bounding box")
        tx = min(1880.0, max(30.0, box["x"] + min(box["width"] * 0.48, 160.0)))
        ty = min(1015.0, max(24.0, box["y"] + box["height"] * 0.52))
        return tx, ty

    def move_and_click(self, selector: str, *, move_s: float = 0.55, post_hold_s: float = 0.35) -> None:
        tx, ty = self._target_center(selector)
        self.move_to_point(tx, ty, duration_s=move_s)
        for idx, (sc, ro, rs) in enumerate(
            [
                (0.88, 0.90, 0.45),
                (0.86, 0.82, 0.70),
                (0.94, 0.68, 0.95),
            ]
        ):
            self._set_cursor_dom(tx, ty, ripple_opacity=ro, ripple_scale=rs, scale=sc)
            if idx == 1:
                self.page.locator(selector).first.click()
            self.capture_frame()
        for ro, rs in [(0.52, 1.18), (0.34, 1.38), (0.16, 1.56), (0.0, 0.35)]:
            self._set_cursor_dom(tx, ty, ripple_opacity=ro, ripple_scale=rs, scale=1.0)
            self.capture_frame()
        if post_hold_s > 0:
            self.hold(post_hold_s, refresh_first=True)

    def smooth_scroll_to(self, target_y: float, duration_s: float = 0.65) -> None:
        start_y = float(self.page.evaluate("() => window.scrollY || 0"))
        steps = max(4, int(round(duration_s * self.fps)))
        for i in range(1, steps + 1):
            eased = _ease_in_out_cubic(i / steps)
            ny = start_y + (target_y - start_y) * eased
            self.page.evaluate("(y) => window.scrollTo(0, y)", ny)
            self.capture_frame()

    def scroll_selector_into_frame(self, selector: str, *, top_pad: float = 110.0, duration_s: float = 0.65) -> None:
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

    def finish(self) -> float:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        stderr_bytes = self.proc.stderr.read() if self.proc.stderr else b""
        rc = self.proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_bytes.decode('utf-8', 'replace')[-800:]}")
        return round(self.frame_count / float(self.fps), 2)


def run_interactive_qa(browser: Any, base_url: str) -> dict[str, Any]:
    """Verify desktop (1440x900) and mobile (390x844) flows with 0 console/page errors."""
    console_errors: list[str] = []
    page_errors: list[str] = []

    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.on("console", lambda m: console_errors.append(f"{m.text} @ {m.location}") if m.type == "error" else None)
    page.on("pageerror", lambda err: page_errors.append(str(err)))

    page.goto(base_url, wait_until="networkidle")
    page.wait_for_selector("#api-mode-badge.is-live", state="attached")

    # 1. Verify clean SaaS header (no 60s Judge Walkthrough modal/button; no Local API badge; Halo specs in footer)
    assert page.locator("#btn-open-judge-walkthrough").count() == 0
    assert page.locator("#judge-walkthrough-backdrop").count() == 0
    assert page.locator("header.site-header #btn-open-halo-proof").count() == 0
    assert page.locator("footer.site-footer #btn-open-halo-proof").count() == 1
    badge_txt = page.locator("#api-mode-badge").inner_text().strip()
    assert "api" not in badge_txt.lower(), f"Expected clean SaaS badge, got {badge_txt!r}"
    cmdk_text = page.locator("#cmdk-btn-label").inner_text().strip()
    assert cmdk_text == "Search 88 vendors", f"Unexpected cmdk label: {cmdk_text!r}"

    # 2. Verify all 12 target vendors render cleanly with 4 clearance rows, 5 check cards, and zero personal handle
    checked_vendors: list[str] = []
    for dom in TARGET_12_VENDORS:
        page.evaluate("(d) => selectVendor(d, false)", dom)
        page.wait_for_function("(d) => document.getElementById('decision-domain-pill')?.textContent?.trim() === d", arg=dom)
        assert page.locator("#data-clearance-tbody tr").count() == 4, f"{dom}: expected 4 matrix rows"
        assert page.locator("#five-checks-list .check-row-card").count() == 5, f"{dom}: expected 5 check cards"
        body_txt = page.locator("#tab-panel-vendor").inner_text()
        assert "\u2014" not in body_txt, f"{dom}: em-dash leaked into visible vendor panel"
        for local_tok in (os.environ.get("USER", ""), str(Path.home())):
            if len(local_tok) >= 4:
                assert local_tok.lower() not in body_txt.lower(), f"{dom}: local user handle leaked into UI"
        checked_vendors.append(dom)

    # 3. Verify direct top-bar Paste Clause or Rider flow + side-by-side contradiction card + second-click recheck
    page.evaluate("() => selectVendor('openrouter.ai', false)")
    page.locator("#btn-toggle-paste-rider").click()
    assert not page.locator("#paste-contract-drawer").evaluate("(el) => el.classList.contains('hidden')")
    page.locator("[data-paste-preset='service_data_carveout']").click()
    page.locator("#btn-run-pasted-audit").click()
    page.wait_for_function("() => !document.getElementById('detected-conflicts-panel').classList.contains('hidden')")
    conflict_text = page.locator("#detected-conflicts-panel").inner_text()
    assert "what they promise" in conflict_text.lower(), f"Missing promise heading in: {conflict_text!r}"
    assert "where fine print takes it back" in conflict_text.lower(), f"Missing takeback heading in: {conflict_text!r}"
    assert "\u2014" not in conflict_text

    # 3b. Verify pressing Check Vendor (#btn-run-audit) a second time on a pasted rider re-sends raw_text cleanly
    page.locator("#btn-run-audit").click()
    page.wait_for_function(
        "() => document.getElementById('scan-status-title')?.textContent?.includes('Contract check complete')"
    )
    assert "Review uploaded rider" in page.locator("#decision-verdict-label").inner_text()

    # 3c. Verify manual edit in paste textarea clears stale preset filename identity
    if page.locator("#paste-contract-drawer").evaluate("(el) => el.classList.contains('hidden')"):
        page.locator("#btn-toggle-paste-rider").click()
    page.locator("[data-paste-preset='gutted_sla_999']").click()
    page.locator("#paste-contract-textarea").fill(
        "Provider does not offer zero data retention for the Standard plan. Requests are archived indefinitely."
    )
    page.locator("#btn-run-pasted-audit").click()
    page.wait_for_function(
        "() => document.getElementById('attached-paper-name')?.textContent?.trim() === 'pasted-contract-rider.md' && document.getElementById('scan-status-title')?.textContent?.includes('Contract check complete')"
    )
    page.evaluate("() => document.getElementById('paste-contract-drawer')?.classList.remove('hidden')")
    page.locator("[data-paste-preset='service_data_carveout']").click()
    page.locator("#btn-run-pasted-audit").click()
    page.wait_for_function(
        "() => document.getElementById('detected-conflicts-panel')?.textContent?.includes('Service Data')"
    )

    # Jump straight into Tab 2 Surgical Redline Workbench
    page.locator("[data-conflict-redline-idx='0']").click()
    page.wait_for_function("() => Boolean(document.querySelector('#workbench-diagnosis-box .verdict-banner'))")
    wb_verdict = page.locator("#workbench-diagnosis-box .verdict-banner").inner_text()
    assert "4/4 gates passed" in wb_verdict.lower() and "consistent" in wb_verdict.lower(), f"Unexpected verdict: {wb_verdict!r}"

    # Stress-test sneaky benchmark gag -> Z3 CONTRADICTION -> Restore Clean Redline -> Z3 CONSISTENT
    page.locator("#btn-wb-toggle-edit").click()
    page.locator("#btn-wb-inject-gag").click()
    page.wait_for_function(
        "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('CONTRADICTION')"
    )
    assert page.locator("#btn-wb-copy-clean").is_disabled()
    page.locator("#btn-wb-restore-clean").click()
    page.wait_for_function(
        "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('4/4 Gates Passed')"
    )
    assert not page.locator("#btn-wb-copy-clean").is_disabled()
    wb_diag_txt = page.locator("#workbench-results-body").inner_text()
    assert "Local grounding check: passed (live White Circle API not called)" in wb_diag_txt

    # 3d. Verify Workbench out-of-scope abstention (Delaware governing law returns untouched + disabled clean copy)
    gov_law = "The Parties agree that the law of Delaware governs this Agreement. Each Party consents to jurisdiction there."
    page.locator("#workbench-clause-input").fill(gov_law)
    page.locator("#btn-run-workbench").click()
    page.wait_for_function(
        "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('OUT_OF_SCOPE')"
    )
    assert page.locator("#btn-wb-copy-clean").is_disabled()

    # 4. Verify Tab 3 Live ZDR Route Table
    page.locator("#tab-btn-router").click()
    page.wait_for_function("() => document.querySelectorAll('#zdr-endpoints-tbody tr').length > 0")
    zdr_rows = page.locator("#zdr-endpoints-tbody tr").count()
    assert zdr_rows >= 1
    ctx.close()

    # 5. Verify Mobile 390x844 layout (0 horizontal overflow, 0 errors)
    m_ctx = browser.new_context(viewport={"width": 390, "height": 844})
    m_page = m_ctx.new_page()
    m_page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    m_page.on("pageerror", lambda err: page_errors.append(str(err)))
    m_page.goto(base_url, wait_until="networkidle")
    m_page.wait_for_selector("#api-mode-badge.is-live", state="attached")
    scroll_w = int(m_page.evaluate("() => document.documentElement.scrollWidth"))
    assert scroll_w <= 390, f"Mobile horizontal overflow: scrollWidth={scroll_w} > 390"
    m_ctx.close()

    assert console_errors == [], f"Playwright console errors: {console_errors}"
    assert page_errors == [], f"Playwright page errors: {page_errors}"
    return {
        "desktop_1440x900_passed": True,
        "mobile_390x844_passed": True,
        "mobile_scroll_width_px": scroll_w,
        "header_status_badge": badge_txt,
        "checked_vendors_count": len(checked_vendors),
        "checked_vendors": checked_vendors,
        "zdr_route_rows": zdr_rows,
        "console_error_count": 0,
        "page_error_count": 0,
    }


def record_walkthrough_video(
    browser: Any,
    base_url: str,
    ffmpeg_bin: str,
    silent_mp4_path: Path,
    chapters_audio_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Record 5-chapter 1920x1080 30fps video locked to exact per-chapter voiceover frame counts."""
    console_errors: list[str] = []
    page_errors: list[str] = []
    ch_frames = {int(c["chapter"]): int(c["chapter_frames"]) for c in chapters_audio_meta}

    ctx = browser.new_context(
        viewport={"width": 1920, "height": 1080},
        device_scale_factor=1,
        permissions=["clipboard-read", "clipboard-write"],
    )
    page = ctx.new_page()
    page.on("console", lambda m: console_errors.append(f"{m.text} @ {m.location}") if m.type == "error" else None)
    page.on("pageerror", lambda err: page_errors.append(str(err)))

    page.goto(base_url, wait_until="networkidle")
    page.wait_for_selector("#api-mode-badge.is-live", state="attached")
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    time.sleep(0.25)

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    POSTER_PATH.write_bytes(page.screenshot(type="png", animations="disabled"))

    streamer = FrameStreamer(page, ffmpeg_bin=ffmpeg_bin, mp4_path=silent_mp4_path, fps=FPS)

    # =========================================================================
    # CHAPTER 01 (~22.8s): Blind SLA test (mux.com synthetic contract)
    # =========================================================================
    ch1_start = streamer.frame_count
    page.evaluate(CHAPTER1_EXHIBIT_JS, DEMO_SCRIPT["ch1_exhibit"])
    streamer.ensure_overlay()
    streamer.set_chapter(1)
    streamer.hold(2.4)
    streamer.move_to_point(480.0, 650.0, duration_s=0.70)
    streamer.hold(2.8)
    streamer.move_to_point(1360.0, 670.0, duration_s=0.80)
    # Leave ~1.35s at the end of Chapter 1 for clicking "Check a vendor" right on the chapter transition
    ch1_click_reserve = int(round(1.35 * FPS))
    rem_before_click = max(1, (ch_frames[1] - ch1_click_reserve) - (streamer.frame_count - ch1_start))
    streamer.hold_frames(rem_before_click, refresh_first=True)
    streamer.move_and_click("#btn-enter-live-app", move_s=0.65, post_hold_s=0.25)
    streamer.pad_chapter_to_exact_frames(ch1_start, ch_frames[1])

    # =========================================================================
    # CHAPTER 02 (~20.1s): OpenRouter & Cursor live terms, ZDR flag, trackers, SHA-256 lines
    # =========================================================================
    ch2_start = streamer.frame_count
    streamer.set_chapter(2)
    streamer.hold(2.2)
    streamer.move_to_point(*streamer._target_center("#buying-mode-select"), duration_s=0.45)
    page.locator("#buying-mode-select").select_option("Enterprise")
    streamer.hold(1.6, refresh_first=True)
    page.locator("#buying-mode-select").select_option("Self-Serve Pro")
    streamer.hold(1.0, refresh_first=True)

    streamer.scroll_selector_into_frame("#band-checks", top_pad=84.0, duration_s=0.60)
    streamer.hold(1.8)
    streamer.scroll_selector_into_frame("#five-checks-list .check-row-card:last-child", top_pad=460.0, duration_s=0.55)
    streamer.hold(1.8)

    streamer.smooth_scroll_to(0.0, duration_s=0.50)
    streamer.move_and_click("[data-quick-domain='cursor.com']", move_s=0.50, post_hold_s=1.2)
    streamer.scroll_selector_into_frame("#five-checks-list .check-row-card:first-child", top_pad=88.0, duration_s=0.55)
    streamer.move_and_click("#five-checks-list .check-row-card:first-child .proof-drawer-summary", move_s=0.45, post_hold_s=0.8)
    streamer.move_and_click("#five-checks-list .check-row-card:first-child .quote-box:nth-child(2)", move_s=0.45, post_hold_s=0.2)
    page.wait_for_function("() => !document.getElementById('doc-drawer-backdrop').classList.contains('hidden')")
    page.wait_for_function("() => document.querySelectorAll('#drawer-lines-wrap .doc-line-row').length > 0")
    ch2_close_reserve = int(round(1.40 * FPS))
    rem_ch2_modal = max(1, (ch_frames[2] - ch2_close_reserve) - (streamer.frame_count - ch2_start))
    streamer.hold_frames(rem_ch2_modal, refresh_first=True)
    streamer.move_and_click("#btn-close-doc-drawer", move_s=0.42, post_hold_s=0.20)
    streamer.smooth_scroll_to(0.0, duration_s=0.45)
    streamer.pad_chapter_to_exact_frames(ch2_start, ch_frames[2])

    # =========================================================================
    # CHAPTER 03 (~21.7s): Paste MSA (Section 2.1 vs Section 9.4 Service Data & Section 1.2)
    # =========================================================================
    ch3_start = streamer.frame_count
    streamer.set_chapter(3)
    streamer.move_and_click("[data-quick-domain='openrouter.ai']", move_s=0.42, post_hold_s=0.35)
    streamer.move_and_click("#btn-toggle-paste-rider", move_s=0.45, post_hold_s=0.55)
    streamer.move_and_click("[data-paste-preset='service_data_carveout']", move_s=0.45, post_hold_s=3.0)
    streamer.move_and_click("#btn-run-pasted-audit", move_s=0.45, post_hold_s=0.25)
    page.wait_for_function("() => !document.getElementById('detected-conflicts-panel').classList.contains('hidden')")
    page.evaluate("() => document.getElementById('paste-contract-drawer')?.classList.add('hidden')")
    streamer.scroll_selector_into_frame("#detected-conflicts-panel", top_pad=86.0, duration_s=0.60)
    streamer.hold(7.2)
    streamer.scroll_selector_into_frame(".matrix-card", top_pad=180.0, duration_s=0.55)
    streamer.hold(2.4)
    streamer.scroll_selector_into_frame("#detected-conflicts-panel", top_pad=86.0, duration_s=0.55)
    streamer.pad_chapter_to_exact_frames(ch3_start, ch_frames[3])

    # =========================================================================
    # CHAPTER 04 (~20.6s): Surgical 27.5% redline + Z3 benchmark gag block + restore
    # =========================================================================
    ch4_start = streamer.frame_count
    streamer.set_chapter(4)
    streamer.move_and_click("[data-conflict-redline-idx='0']", move_s=0.50, post_hold_s=0.25)
    page.wait_for_function(
        "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('4/4 Gates Passed')"
    )
    streamer.smooth_scroll_to(0.0, duration_s=0.40)
    streamer.hold(4.0)

    streamer.scroll_selector_into_frame("#workbench-diff-box", top_pad=80.0, duration_s=0.45)
    streamer.move_and_click("#btn-wb-toggle-edit", move_s=0.45, post_hold_s=0.55)
    streamer.scroll_selector_into_frame("#wb-edit-drawer", top_pad=410.0, duration_s=0.40)
    streamer.move_and_click("#btn-wb-inject-gag", move_s=0.45, post_hold_s=0.20)
    page.wait_for_function(
        "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('CONTRADICTION')"
    )
    streamer.scroll_selector_into_frame("#workbench-diagnosis-box", top_pad=76.0, duration_s=0.45)
    streamer.hold(5.2)

    streamer.scroll_selector_into_frame("#wb-edit-drawer", top_pad=410.0, duration_s=0.40)
    streamer.move_and_click("#btn-wb-restore-clean", move_s=0.45, post_hold_s=0.20)
    page.wait_for_function(
        "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('4/4 Gates Passed')"
    )
    streamer.scroll_selector_into_frame("#workbench-diagnosis-box", top_pad=76.0, duration_s=0.40)
    streamer.pad_chapter_to_exact_frames(ch4_start, ch_frames[4])

    # =========================================================================
    # CHAPTER 05 (~18.0s): Delaware governing law out-of-scope, citation boundary & 1-page summary
    # =========================================================================
    ch5_start = streamer.frame_count
    streamer.set_chapter(5)
    streamer.smooth_scroll_to(0.0, duration_s=0.40)
    page.locator("#workbench-clause-input").fill(
        "The Parties agree that the law of Delaware governs this Agreement. Each Party consents to jurisdiction there."
    )
    streamer.hold(0.35, refresh_first=True)
    streamer.move_and_click("#btn-run-workbench", move_s=0.45, post_hold_s=0.20)
    page.wait_for_function(
        "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('OUT_OF_SCOPE')"
    )
    page.evaluate(CHAPTER5_BOUNDARY_NOTE_JS, DEMO_SCRIPT["ch5_boundary_note"])
    streamer.hold(6.6, refresh_first=True)

    streamer.move_and_click("#tab-btn-vendor", move_s=0.45, post_hold_s=0.30)
    if page.locator("#btn-clear-attached-paper").is_visible():
        streamer.move_and_click("#btn-clear-attached-paper", move_s=0.42, post_hold_s=0.35)
    streamer.scroll_selector_into_frame("#band-fix-signoff", top_pad=18.0, duration_s=0.60)
    chk_count = page.locator("#fix-settings-list input[type='checkbox']").count()
    for c_idx in range(chk_count):
        if not page.locator("#fix-settings-list input[type='checkbox']").nth(c_idx).is_checked():
            box_loc = page.locator("#fix-settings-list input[type='checkbox']").nth(c_idx).bounding_box()
            if box_loc:
                streamer.move_to_point(box_loc["x"] + 9, box_loc["y"] + 9, duration_s=0.20)
                page.locator("#fix-settings-list input[type='checkbox']").nth(c_idx).check(force=True)
                streamer.hold(0.12, refresh_first=True)
    streamer.move_and_click("#btn-load-recommended-clause", move_s=0.40, post_hold_s=0.35)
    streamer.move_and_click("#btn-retest-fix", move_s=0.40, post_hold_s=0.20)
    page.wait_for_function("() => !document.getElementById('retest-results-box').classList.contains('hidden')")
    streamer.scroll_selector_into_frame("#fix-simulator-box", top_pad=28.0, duration_s=0.35)
    streamer.hold(1.0)
    streamer.move_and_click("#btn-copy-signoff", move_s=0.45, post_hold_s=0.8)
    streamer.pad_chapter_to_exact_frames(ch5_start, ch_frames[5])

    duration_s = streamer.finish()
    ctx.close()

    assert console_errors == [], f"Video run console errors: {console_errors}"
    assert page_errors == [], f"Video run page errors: {page_errors}"
    return {
        "frames": streamer.frame_count,
        "fps": streamer.fps,
        "duration_seconds": duration_s,
    }


def mux_audio_transcode_webm_and_probe(
    ffmpeg_bin: str,
    ffprobe_bin: str,
    silent_mp4_path: Path,
    master_wav_path: Path,
) -> dict[str, Any]:
    """Mux normalized -16 LUFS AAC audio into MP4, generate VP9+Opus WebM (< 9.5 MiB), and run ffprobe + volumedetect."""
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(silent_mp4_path),
            "-i",
            str(master_wav_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(MP4_PATH),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if MP4_PATH.stat().st_size >= MAX_MEDIA_BYTES:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(silent_mp4_path),
                "-i",
                str(master_wav_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryslow",
                "-crf",
                "27",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-shortest",
                str(MP4_PATH),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    for vp9_crf in ("36", "40"):
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(MP4_PATH),
                "-c:v",
                "libvpx-vp9",
                "-b:v",
                "0",
                "-crf",
                vp9_crf,
                "-cpu-used",
                "2",
                "-row-mt",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "libopus",
                "-b:a",
                "96k",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(WEBM_PATH),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if WEBM_PATH.stat().st_size < MAX_MEDIA_BYTES:
            break

    probe_raw = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,sample_rate,channels:format=duration,size",
            "-of",
            "json",
            str(MP4_PATH),
        ],
        text=True,
    )
    info = json.loads(probe_raw)
    streams = info["streams"]
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    assert v_stream is not None, "Missing video stream in MP4"
    assert a_stream is not None, "Missing audio stream in MP4"
    assert v_stream["codec_name"] == "h264"
    assert int(v_stream["width"]) == 1920
    assert int(v_stream["height"]) == 1080
    assert v_stream["pix_fmt"] == "yuv420p"
    assert a_stream["codec_name"] == "aac"
    assert int(a_stream["sample_rate"]) == 48000
    assert int(a_stream["channels"]) == 2

    vol_proc = subprocess.run(
        [
            ffmpeg_bin,
            "-i",
            str(MP4_PATH),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m_mean = re.search(r"mean_volume:\s*([-0-9.]+)\s*dB", vol_proc.stderr)
    m_max = re.search(r"max_volume:\s*([-0-9.]+)\s*dB", vol_proc.stderr)
    assert m_mean is not None and m_max is not None, f"Failed to parse volumedetect output: {vol_proc.stderr[-500:]}"
    mean_vol_db = float(m_mean.group(1))
    max_vol_db = float(m_max.group(1))
    assert mean_vol_db > -25.0, f"Audio stream too quiet / silent: mean_volume={mean_vol_db} dB <= -25.0 dB"

    fmt = info["format"]
    dur = float(fmt["duration"])
    assert 90.0 <= dur <= 115.0, f"Expected 90-115s 5-chapter walkthrough duration, got {dur:.2f}s"
    mp4_bytes = MP4_PATH.stat().st_size
    webm_bytes = WEBM_PATH.stat().st_size
    vtt_bytes = VTT_PATH.stat().st_size
    assert mp4_bytes < MAX_MEDIA_BYTES, f"MP4 size {mp4_bytes} exceeds 9.5 MiB ceiling"
    assert webm_bytes < MAX_MEDIA_BYTES, f"WebM size {webm_bytes} exceeds 9.5 MiB ceiling"
    assert vtt_bytes > 200, "WebVTT captions file empty or missing"

    return {
        "mp4_file": MP4_PATH.name,
        "mp4_bytes": mp4_bytes,
        "webm_file": WEBM_PATH.name,
        "webm_bytes": webm_bytes,
        "vtt_file": VTT_PATH.name,
        "vtt_bytes": vtt_bytes,
        "poster_file": POSTER_PATH.name,
        "poster_bytes": POSTER_PATH.stat().st_size,
        "video_codec": v_stream["codec_name"],
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "pix_fmt": v_stream["pix_fmt"],
        "r_frame_rate": v_stream["r_frame_rate"],
        "audio_codec": a_stream["codec_name"],
        "audio_sample_rate": int(a_stream["sample_rate"]),
        "audio_channels": int(a_stream["channels"]),
        "mean_volume_db": mean_vol_db,
        "max_volume_db": max_vol_db,
        "duration_seconds": round(dur, 2),
    }


def main() -> int:
    for env_key in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "XAI_API_KEY",
        "FIRECRAWL_API_KEY",
        "BASETEN_API_KEY",
        "WHITECIRCLE_API_KEY",
    ):
        os.environ[env_key] = ""
    live_auditor.is_live_baseten_enabled = lambda: False  # type: ignore[assignment]

    ffmpeg_bin = _resolve_bin("ffmpeg", "/opt/homebrew/bin/ffmpeg")
    ffprobe_bin = _resolve_bin("ffprobe", "/opt/homebrew/bin/ffprobe")
    edge_tts_bin = _resolve_bin("edge-tts", str(Path.home() / ".pyenv" / "shims" / "edge-tts"))

    with tempfile.TemporaryDirectory(prefix="litil_demo_av_") as tmp_s:
        work_dir = Path(tmp_s)
        audio_bundle = synthesize_voiceover_and_vtt(edge_tts_bin, ffmpeg_bin, ffprobe_bin, work_dir)
        silent_mp4 = work_dir / "silent_video.mp4"

        host = "127.0.0.1"
        port = 8891
        base_url = f"http://{host}:{port}"
        srv = web_api.create_server(host, port)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()

        try:
            with sync_playwright() as pw:
                try:
                    browser = pw.chromium.launch(headless=True)
                except Exception:
                    browser = pw.chromium.launch(channel="chrome", headless=True)
                try:
                    qa_summary = run_interactive_qa(browser, base_url)
                    rec_summary = record_walkthrough_video(
                        browser,
                        base_url,
                        ffmpeg_bin,
                        silent_mp4,
                        audio_bundle["chapters"],
                    )
                finally:
                    browser.close()
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5.0)

        media_summary = mux_audio_transcode_webm_and_probe(
            ffmpeg_bin,
            ffprobe_bin,
            silent_mp4,
            audio_bundle["master_wav"],
        )

    receipt = {
        "qa_verification": qa_summary,
        "voiceover_chapters": audio_bundle["chapters"],
        "recording": rec_summary,
        "media_probe": media_summary,
    }
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    QA_REPORT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
