"""Parallel C11 raw-text tokenization, sequence packing, and lazy local fast-tokenizer loading."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import inspect
import json
import logging
import mmap
import os
import shutil
import subprocess
import threading
from array import array
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, LargeList, List, NamedSplit, Value
from datasets.table import InMemoryTable
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizer

from halo.data.pipeline.coordinated_map import resolve_map_num_proc, run_load_rank_first
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed._native_c_runtime import (
    OwnedCBuffer,
    abort_pending_compiles,
    finish_compiler,
    has_c_compiler,
    reap_compiler,
    start_compiler,
)
from halo.data.preprocessed._native_c_runtime import load_shared_lib as _load_c_lib
from halo.data.preprocessed._unicode_tables import get_unicode_class_buffers
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources._parquet_native import PARQUET_SOURCE, bind_parquet_signatures, set_parquet_loader
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_tokenizer_backend
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort
from halo.runtime.ranks import launcher_global_world_size

logger = logging.getLogger(__name__)

_PACK_BATCH_ROWS: int = inspect.signature(Dataset.map).parameters["batch_size"].default
_VALID_STRATEGIES = frozenset({"bfd", "bfd_split", "wrapped"})
_INT32_MAX_OFFSET = 2_147_483_647
_MAX_SIMPLE_ADDED_TOKENS = 65536
_MAX_ADDED_TOKEN_BYTES = 64
_PREBUILD_TABLE_THREADS = 16

_O200K_PAT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CL100K_PAT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_QWEN_PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_PAT_TO_KIND = {
    _O200K_PAT: 1,
    _CL100K_PAT: 2,
    _QWEN_PAT: 3,
}

_MODE_BYTELEVEL = 1
_MODE_GEMMA_U2581 = 2

# ---------------------------------------------------------------------------
# C11 types shared by the encoder and the table builder
# ---------------------------------------------------------------------------

_C_HEADERS = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
"""

_C_COMMON_HDR = (
    _C_HEADERS
    + r"""
#define ADDED_4B_BUCKETS 4096u
#define ADDED_4B_MASK    (ADDED_4B_BUCKETS - 1u)
#define DOC_FALLBACK_SENTINEL 0xFFFFFFFFu

typedef struct {
    uint32_t hash32;
    uint32_t offset;
    int32_t token_id;
    uint16_t len;
    uint16_t used;
} VocabSlot;

_Static_assert(sizeof(VocabSlot) == 16, "compact 16-byte vocab slot");

typedef struct {
    uint64_t pair;
    uint32_t rank;
    int32_t new_id;
} MergeSlot;

typedef struct {
    uint8_t bytes[64];
    uint16_t len;
    int32_t token_id;
    int32_t next_idx;
} AddedTok;

typedef struct {
    uint32_t start;
    uint32_t end;
    uint32_t cls;
} AstralRun;

typedef struct {
    VocabSlot *vocab;
    uint32_t vocab_mask;
    uint8_t *vocab_blob;
    uint32_t vocab_count;
    uint32_t max_token_id;
    MergeSlot *merges;
    uint32_t merge_mask;
    int32_t byte_ids[256];
    uint8_t special_pair[65536];
    uint8_t special_single[256];
    uint8_t special_first[256];
    int single_first_byte;
    AddedTok *added;
    uint32_t n_added;
    int32_t added_4b_head[ADDED_4B_BUCKETS];
    int32_t added_short_head[256];
    uint8_t all_simple_added;
    int pat_kind;
    int ignore_merges;
    int has_nfc;
    int16_t cp_to_byte[512];
    const uint8_t *bmp_table;
    const AstralRun *astral_runs;
    uint32_t n_astral_runs;
    int32_t ascii_sym[128];
    int32_t u2581_id;
    uint8_t ascii_class[128];
    uint8_t can_join_ascii[128][128];
    uint8_t bmp_can_pre_u2581[8192];
    uint8_t nonbmp_can_pre_u2581;
    uint8_t has_bf_merge;
    uint32_t ascii_pair_rank[128][128];
    int32_t ascii_pair_new[128][128];
} BpeTables;

static inline uint64_t mix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static inline uint64_t fast_hash(const uint8_t *p, size_t n) {
    /* Fixed-size loads cover short keys fully, without reading past the piece. */
    if (n <= 16) {
        uint64_t v = 0;
        if (n >= 8) {
            uint64_t a, b;
            memcpy(&a, p, 8);
            memcpy(&b, p + n - 8, 8);
            v = a ^ (b * 0x9e3779b97f4a7c15ULL);
        } else if (n >= 4) {
            uint32_t a, b;
            memcpy(&a, p, 4);
            memcpy(&b, p + n - 4, 4);
            v = ((uint64_t)a << 32) | b;
        } else if (n) {
            v = ((uint64_t)p[0] << 16) | ((uint64_t)p[n / 2] << 8) | p[n - 1];
        }
        uint64_t h = mix64(v ^ ((uint64_t)n << 56));
        return h ? h : 1ULL;
    }
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = mix64(h ^ w);
    }
    if (i < n) {
        uint64_t tail = 0;
        memcpy(&tail, p + i, n - i);
        h = mix64(h ^ tail);
    }
    return h ? h : 1ULL;
}

static inline uint32_t hash4(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    return v & ADDED_4B_MASK;
}

static inline int utf8_decode_cp(const uint8_t *s, size_t i, size_t n, uint32_t *cp_out, size_t *clen_out) {
    uint8_t b0 = s[i];
    if (b0 < 0x80) { *cp_out = b0; *clen_out = 1; return 0; }
    if ((b0 & 0xE0) == 0xC0) {
        if (i + 2 > n) return -1;
        uint8_t b1 = s[i + 1];
        if ((b1 & 0xC0) != 0x80) return -1;
        uint32_t cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(b1 & 0x3F);
        if (cp < 0x80) return -1;
        *cp_out = cp; *clen_out = 2; return 0;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (i + 3 > n) return -1;
        uint8_t b1 = s[i + 1], b2 = s[i + 2];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return -1;
        uint32_t cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (uint32_t)(b2 & 0x3F);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return -1;
        *cp_out = cp; *clen_out = 3; return 0;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (i + 4 > n) return -1;
        uint8_t b1 = s[i + 1], b2 = s[i + 2], b3 = s[i + 3];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return -1;
        uint32_t cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) |
                      ((uint32_t)(b2 & 0x3F) << 6) | (uint32_t)(b3 & 0x3F);
        if (cp < 0x10000 || cp > 0x10FFFF) return -1;
        *cp_out = cp; *clen_out = 4; return 0;
    }
    return -1;
}

static inline int32_t vocab_lookup(const BpeTables *t, const uint8_t *p, size_t len, uint64_t h) {
    if (len > 0xFFFF) return -1;
    uint32_t h32 = (uint32_t)(h >> 32);
    uint32_t slot = (uint32_t)h & t->vocab_mask;
    while (t->vocab[slot].used) {
        if (t->vocab[slot].hash32 == h32 && t->vocab[slot].len == len &&
            memcmp(t->vocab_blob + t->vocab[slot].offset, p, len) == 0) {
            return t->vocab[slot].token_id;
        }
        slot = (slot + 1) & t->vocab_mask;
    }
    return -1;
}

"""
)

_C_WHITESPACE = r"""
static inline void skip_ws(const uint8_t *s, size_t *p, size_t end) {
    size_t i = *p;
    while (i < end && s[i] <= ' ') {
        if (end - i >= 8 && !memcmp(s + i, "        ", 8)) i += 8;
        else if (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t') i++;
        else break;
    }
    *p = i;
}

"""

_C_SCAN_SRC = (
    r"""
#include <stdint.h>
#include <string.h>
#if defined(__clang__)
#pragma clang optimize off
#elif defined(__GNUC__)
#pragma GCC optimize ("O0")
#endif
"""
    + _C_WHITESPACE
    + r"""
static int json_skip_string(const uint8_t *s, size_t *p, size_t end) {
    if (*p >= end || s[*p] != '"') return -1;
    size_t i = *p + 1;
    while (i < end) {
        uint8_t c = s[i++];
        if (c == '"') { *p = i; return 0; }
        if (c == '\\') { if (i >= end) return -1; i++; }
    }
    return -1;
}

static int json_skip_value(const uint8_t *s, size_t *p, size_t end) {
    skip_ws(s, p, end);
    if (*p >= end) return -1;
    uint8_t c = s[*p];
    if (c == '"') return json_skip_string(s, p, end);
    if (c == '{' || c == '[') {
        uint8_t open_c = c, close_c = (c == '{') ? '}' : ']';
        size_t depth = 0, i = *p;
        while (i < end) {
            uint8_t ch = s[i++];
            if (ch == '"') {
                while (i < end) {
                    uint8_t sc = s[i++];
                    if (sc == '"') break;
                    if (sc == '\\') { if (i >= end) return -1; i++; }
                }
                continue;
            }
            if (ch == open_c) depth++;
            else if (ch == close_c) { if (--depth == 0) { *p = i; return 0; } }
        }
        return -1;
    }
    while (*p < end) {
        uint8_t ch = s[*p];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') break;
        (*p)++;
    }
    return 0;
}

#if defined(__clang__)
#pragma clang optimize on
#elif defined(__GNUC__)
#pragma GCC optimize ("O1")
#endif
/* Skip quoted keys and values in whole blocks. A backslash takes the
   scalar path so even a split escape at a vector boundary stays unambiguous. */
#if defined(__AVX2__)
typedef unsigned char JsonBytes __attribute__((vector_size(32)));
typedef char JsonMask __attribute__((vector_size(32)));
static inline uint32_t json_bits(JsonMask mask) {
    return (uint32_t)__builtin_ia32_pmovmskb256(mask);
}
#endif

static int json_scan_container_plan(
    const uint8_t *s, size_t *p_io, size_t end, uint8_t open_ch, uint8_t close_ch, uint32_t n_parts,
    size_t *out_val_end, size_t *out_starts, size_t *out_ends, uint32_t *out_counts, uint32_t *out_actual
) {
    size_t val_start = *p_io;
    if (val_start >= end || s[val_start] != open_ch) return -1;
    size_t i = val_start + 1;
    size_t cp_pos[1024];
    uint32_t n_cp = 0, step = 1, entries = 0;
    int depth = 0;
#if defined(__AVX2__)
    uint32_t markers = 0, quoted = 0;
    size_t block_end = i;
#endif
    for (;;) {
#if defined(__AVX2__)
        if (!markers) {
            i = block_end;
            while (end - i >= 32) {
                JsonBytes v;
                memcpy(&v, s + i, 32);
                if (json_bits((JsonMask)(v == '\\'))) break;
                /* Prefix parity of quote bits, carrying the previous block's last bit. */
                uint32_t q = json_bits((JsonMask)(v == '"'));
                q ^= q << 1; q ^= q << 2; q ^= q << 4; q ^= q << 8; q ^= q << 16;
                q ^= quoted;
                quoted = 0u - (q >> 31);
                JsonBytes brackets = v | 32;
                markers = json_bits((JsonMask)((v == ',') | (brackets == '{') | (brackets == '}'))) & ~q;
                i += 32;
                if (markers) break;
            }
            block_end = i;
        }
        if (markers) {
            i = block_end - 32 + __builtin_ctz(markers);
            markers &= markers - 1;
        } else {
            if (quoted) {
                while (i < end) {
                    uint8_t c = s[i++];
                    if (c == '"') break;
                    if (c == '\\') { if (i >= end) return -1; i++; }
                }
                quoted = 0;
                block_end = i;
                continue;
            }
            if (i == end) return -1;
            if (s[i] == '"') {
                if (json_skip_string(s, &i, end)) return -1;
                block_end = i;
                continue;
            }
            block_end = i + 1;
        }
#else
        if (i == end) return -1;
        if (s[i] == '"') {
            if (json_skip_string(s, &i, end)) return -1;
            continue;
        }
#endif
        uint8_t c = s[i++];
        if (c == ',' && depth == 0) {
            if ((++entries & (step - 1u)) == 0) {
                cp_pos[n_cp++] = i - 1 - val_start;
                if (n_cp == 1024u) {
                    for (uint32_t k = 0; k < 512; k++) cp_pos[k] = cp_pos[2 * k + 1];
                    n_cp = 512;
                    step *= 2;
                }
            }
            continue;
        }
        if (c == open_ch) { depth++; continue; }
        if (c == close_ch) {
            if (depth == 0) {
                *p_io = i;
                *out_val_end = i;
                size_t inner_s = 1;
                size_t inner_e = (i - 1) - val_start;
                if (n_parts <= 1 || inner_e <= inner_s || (inner_e - inner_s) < 32768u || n_cp < n_parts - 1u) {
                    out_starts[0] = inner_s; out_ends[0] = inner_e; out_counts[0] = entries; *out_actual = 1;
                    return 0;
                }
                size_t prev_s = inner_s;
                uint32_t prev_c = 0, actual = 0;
                for (uint32_t k = 1; k < n_parts; k++) {
                    uint32_t idx = (uint32_t)(((uint64_t)k * n_cp) / n_parts);
                    uint32_t count = (idx + 1) * step;
                    size_t cut = cp_pos[idx];
                    if (cut <= prev_s) continue;
                    out_starts[actual] = prev_s;
                    out_ends[actual] = cut;
                    out_counts[actual] = count - prev_c;
                    prev_s = cut + 1;
                    prev_c = count;
                    actual++;
                }
                out_starts[actual] = prev_s;
                out_ends[actual] = inner_e;
                out_counts[actual] = entries - prev_c;
                *out_actual = actual + 1;
                return 0;
            }
            depth--;
            continue;
        }
        if (c == '[' || c == '{') { depth++; continue; }
        if (c == ']' || c == '}') { if (depth > 0) depth--; continue; }
    }
    return -1;
}

#if defined(__clang__)
#pragma clang optimize off
#elif defined(__GNUC__)
#pragma GCC optimize ("O0")
#endif
int json_locate_and_plan_model(
    const uint8_t *s, size_t len, uint32_t n_parts,
    uint64_t *out_v_start, uint64_t *out_v_end,
    size_t *v_starts, size_t *v_ends, uint32_t *v_counts, uint32_t *v_actual,
    uint64_t *out_m_start, uint64_t *out_m_end,
    size_t *m_starts, size_t *m_ends, uint32_t *m_counts, uint32_t *m_actual
) {
    if (n_parts == 0) n_parts = 1;
    if (n_parts > 16) n_parts = 16;
    size_t p = 0;
    skip_ws(s, &p, len);
    if (p >= len || s[p] != '{') return -1;
    p++;
    int found_model = 0;
    while (p < len) {
        skip_ws(s, &p, len);
        if (p >= len || s[p] == '}') return -1;
        if (s[p] == ',') { p++; skip_ws(s, &p, len); }
        if (p >= len || s[p] != '"') return -1;
        size_t k_start = p + 1;
        if (json_skip_string(s, &p, len) != 0) return -1;
        size_t k_len = (p - 1) - k_start;
        skip_ws(s, &p, len);
        if (p >= len || s[p] != ':') return -1;
        p++;
        skip_ws(s, &p, len);
        if (k_len == 5 && memcmp(s + k_start, "model", 5) == 0) { found_model = 1; break; }
        if (json_skip_value(s, &p, len) != 0) return -1;
    }
    if (!found_model || p >= len || s[p] != '{') return -1;
    p++;
    int got_v = 0, got_m = 0;
    while (p < len) {
        skip_ws(s, &p, len);
        if (p >= len || s[p] == '}') break;
        if (s[p] == ',') { p++; skip_ws(s, &p, len); }
        if (p >= len || s[p] != '"') return -2;
        size_t k_start = p + 1;
        if (json_skip_string(s, &p, len) != 0) return -2;
        size_t k_len = (p - 1) - k_start;
        skip_ws(s, &p, len);
        if (p >= len || s[p] != ':') return -2;
        p++;
        skip_ws(s, &p, len);
        if (!got_v && k_len == 5 && memcmp(s + k_start, "vocab", 5) == 0) {
            size_t vs = p, ve = 0;
            if (json_scan_container_plan(s, &p, len, '{', '}', n_parts, &ve, v_starts, v_ends, v_counts, v_actual) != 0)
                return -2;
            *out_v_start = vs; *out_v_end = ve; got_v = 1;
        } else if (!got_m && k_len == 6 && memcmp(s + k_start, "merges", 6) == 0) {
            size_t ms = p, me = 0;
            if (json_scan_container_plan(s, &p, len, '[', ']', n_parts, &me, m_starts, m_ends, m_counts, m_actual) != 0)
                return -3;
            *out_m_start = ms; *out_m_end = me; got_m = 1;
        } else {
            if (json_skip_value(s, &p, len) != 0) return -4;
        }
        if (got_v && got_m) return 0;
    }
    return got_v ? -3 : -2;
}
"""
)

_C_BUILD_SRC = r"""
#if defined(__clang__)
#pragma clang optimize off
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("O0")
#endif

static void init_gpt2_cp_to_byte(int16_t cp_to_byte[512]) {
    for (int i = 0; i < 512; i++) cp_to_byte[i] = -1;
    int used[256] = {0};
    for (int b = 33; b <= 126; b++)  { cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    for (int b = 161; b <= 172; b++) { cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    for (int b = 174; b <= 255; b++) { cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    int n = 0;
    for (int b = 0; b < 256; b++) if (!used[b]) cp_to_byte[256 + n++] = (int16_t)b;
}

static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static inline int utf8_encode_cp(uint32_t cp, uint8_t *out, size_t cap, size_t *pos) {
    if (cp < 0x80) {
        if (*pos + 1 > cap) return -1;
        out[(*pos)++] = (uint8_t)cp;
    } else if (cp < 0x800) {
        if (*pos + 2 > cap) return -1;
        out[(*pos)++] = (uint8_t)(0xC0 | (cp >> 6));
        out[(*pos)++] = (uint8_t)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        if (*pos + 3 > cap) return -1;
        out[(*pos)++] = (uint8_t)(0xE0 | (cp >> 12));
        out[(*pos)++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        out[(*pos)++] = (uint8_t)(0x80 | (cp & 0x3F));
    } else {
        if (*pos + 4 > cap) return -1;
        out[(*pos)++] = (uint8_t)(0xF0 | (cp >> 18));
        out[(*pos)++] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
        out[(*pos)++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        out[(*pos)++] = (uint8_t)(0x80 | (cp & 0x3F));
    }
    return 0;
}

static int parse_json_utf8_str(const uint8_t *json, size_t *pos_io, size_t end, uint8_t *out, size_t max_out) {
    size_t p = *pos_io, out_n = 0;
    while (p < end) {
        uint8_t c = json[p++];
        if (c == '"') { *pos_io = p; return (int)out_n; }
        if (c == '\\') {
            if (p >= end) return -1;
            uint8_t esc = json[p++];
            uint32_t cp = 0;
            if (esc == '"' || esc == '\\' || esc == '/') {
                if (out_n + 1 > max_out) return -2;
                out[out_n++] = esc;
                continue;
            } else if (esc == 'b') cp = '\b';
            else if (esc == 'f') cp = '\f';
            else if (esc == 'n') cp = '\n';
            else if (esc == 'r') cp = '\r';
            else if (esc == 't') cp = '\t';
            else if (esc == 'u' && p + 4 <= end) {
                int h0 = hex_val(json[p]), h1 = hex_val(json[p + 1]);
                int h2 = hex_val(json[p + 2]), h3 = hex_val(json[p + 3]);
                if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) return -1;
                cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && json[p] == '\\' && json[p + 1] == 'u') {
                    int l0 = hex_val(json[p + 2]), l1 = hex_val(json[p + 3]);
                    int l2 = hex_val(json[p + 4]), l3 = hex_val(json[p + 5]);
                    if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                        uint32_t low = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (low >= 0xDC00 && low <= 0xDFFF) { cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00)); p += 6; }
                    }
                }
            } else return -1;
            if (utf8_encode_cp(cp, out, max_out, &out_n) != 0) return -2;
        } else {
            if (out_n + 1 > max_out) return -2;
            out[out_n++] = c;
        }
    }
    return -1;
}

static int parse_json_gpt2_str(
    const uint8_t *json, size_t *pos_io, size_t end,
    const int16_t cp_to_byte[512], uint8_t *raw_out, size_t max_out
) {
    size_t p = *pos_io, out_n = 0;
    int valid = 1;
    while (p < end) {
        uint32_t cp = json[p++];
        if (cp == '"') {
            *pos_io = p;
            return valid ? (int)out_n : -2;
        }
        if (cp == '\\') {
            if (p >= end) return -1;
            cp = json[p++];
            if (cp == 'u' && p + 4 <= end) {
                int h0 = hex_val(json[p]), h1 = hex_val(json[p + 1]);
                int h2 = hex_val(json[p + 2]), h3 = hex_val(json[p + 3]);
                if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) return -1;
                cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                p += 4;
            } else if (cp == 'b') cp = '\b';
            else if (cp == 'f') cp = '\f';
            else if (cp == 'n') cp = '\n';
            else if (cp == 'r') cp = '\r';
            else if (cp == 't') cp = '\t';
            else if (cp != '"' && cp != '\\' && cp != '/') return -1;
        } else if (cp >= 128) {
            /* Every code point in the byte alphabet fits in at most two UTF-8 bytes. */
            if ((cp & 0xe0) != 0xc0 || p >= end || (json[p] & 0xc0) != 0x80) {
                valid = 0;
                continue;
            }
            cp = ((cp & 31u) << 6) | (json[p++] & 63u);
        }
        if (cp >= 512 || cp_to_byte[cp] < 0 || out_n >= max_out) valid = 0;
        else raw_out[out_n++] = (uint8_t)cp_to_byte[cp];
    }
    return -1;
}

static inline int gemma_norm_u2581_to_space(const uint8_t *in, size_t in_len, uint8_t *out, size_t max_out) {
    size_t i = 0, o = 0;
    while (i < in_len) {
        if (i + 3 <= in_len && in[i] == 0xE2 && in[i + 1] == 0x96 && in[i + 2] == 0x81) {
            if (o + 1 > max_out) return -1;
            out[o++] = ' ';
            i += 3;
        } else {
            if (o + 1 > max_out) return -1;
            out[o++] = in[i++];
        }
    }
    return (int)o;
}

static inline int is_gemma_byte_token(const uint8_t *s, size_t len, uint8_t *byte_out) {
    if (len == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
        int h0 = hex_val(s[3]), h1 = hex_val(s[4]);
        if (h0 >= 0 && h1 >= 0) { *byte_out = (uint8_t)((h0 << 4) | h1); return 1; }
    }
    return 0;
}

void bpe_free(BpeTables *t) {
    if (!t) return;
    free(t->vocab); free(t->vocab_blob); free(t->merges); free(t->added); free(t);
}

/* Workers own disjoint byte ranges. A slot is busy only during insertion;
   duplicate keys keep the last JSON entry regardless of thread order. */
static uint32_t insert_vocab(BpeTables *t, uint32_t off, uint16_t len, int32_t tid) {
    const uint8_t *bytes = t->vocab_blob + off;
    uint64_t h = fast_hash(bytes, len);
    uint32_t hash32 = (uint32_t)(h >> 32), slot = (uint32_t)h & t->vocab_mask;
    for (;;) {
        VocabSlot *v = &t->vocab[slot];
        uint16_t used = __atomic_exchange_n(&v->used, 2, __ATOMIC_ACQUIRE);
        if (used == 2) continue;
        int same = !used || (v->hash32 == hash32 && v->len == len &&
                             memcmp(t->vocab_blob + v->offset, bytes, len) == 0);
        if (!used || (same && off > v->offset)) {
            v->hash32 = hash32; v->offset = off; v->token_id = tid; v->len = len;
        }
        __atomic_store_n(&v->used, 1, __ATOMIC_RELEASE);
        if (same) return used;
        slot = (slot + 1) & t->vocab_mask;
    }
}

static void insert_merge(BpeTables *t, uint64_t pair, uint32_t rank, int32_t id) {
    uint32_t slot = (uint32_t)mix64(pair) & t->merge_mask;
    for (;;) {
        MergeSlot *m = &t->merges[slot];
        uint32_t prev = __atomic_exchange_n(&m->rank, UINT32_MAX, __ATOMIC_ACQUIRE);
        if (prev == UINT32_MAX) continue;
        int same = !prev || m->pair == pair;
        if (!prev || (same && rank > prev)) {
            m->pair = pair; m->new_id = id; prev = rank;
        }
        __atomic_store_n(&m->rank, prev, __ATOMIC_RELEASE);
        if (same) return;
        slot = (slot + 1) & t->merge_mask;
    }
}

typedef struct {
    BpeTables *t; const uint8_t *buf; size_t start; size_t end;
    uint32_t capacity; uint32_t total_parsed; uint32_t duplicates;
    int32_t byte_ids[256]; int32_t ascii_sym[128]; int32_t u2581_id; int rc;
} VocabJob;

static void *vocab_parse_worker(void *arg) {
    VocabJob *j = (VocabJob *)arg;
    BpeTables *t = j->t;
    for (int i = 0; i < 256; i++) j->byte_ids[i] = -1;
    for (int i = 0; i < 128; i++) j->ascii_sym[i] = -1;
    j->u2581_id = -1;
    size_t p = j->start, off = p;
    uint8_t norm_tok[2048];
    while (p < j->end) {
        skip_ws(j->buf, &p, j->end);
        if (p >= j->end || j->buf[p] == '}') break;
        if (j->buf[p] == ',') { p++; skip_ws(j->buf, &p, j->end); }
        if (p >= j->end || j->buf[p] == '}') break;
        if (j->buf[p] != '"') { j->rc = -2; return NULL; }
        p++;
        if (j->total_parsed >= j->capacity || off >= j->end) { j->rc = -6; return NULL; }
        uint8_t *raw_tok = t->vocab_blob + off;
        size_t room = j->end - off < sizeof(norm_tok) ? j->end - off : sizeof(norm_tok);
        int rlen = GEMMA
            ? parse_json_utf8_str(j->buf, &p, j->end, raw_tok, room)
            : parse_json_gpt2_str(j->buf, &p, j->end, t->cp_to_byte, raw_tok, room);
        if (rlen == -1) { j->rc = -3; return NULL; }
        skip_ws(j->buf, &p, j->end);
        if (p >= j->end || j->buf[p] != ':') { j->rc = -4; return NULL; }
        p++;
        skip_ws(j->buf, &p, j->end);
        if (p >= j->end || j->buf[p] < '0' || j->buf[p] > '9') { j->rc = -5; return NULL; }
        int32_t tid = 0;
        while (p < j->end && j->buf[p] >= '0' && j->buf[p] <= '9') {
            int digit = j->buf[p++] - '0';
            if (tid > (INT32_MAX - digit) / 10) { j->rc = -5; return NULL; }
            tid = tid * 10 + digit;
        }
        j->total_parsed++;
        if (rlen < 0) continue;
        if (GEMMA) {
            uint8_t bv = 0;
            if (is_gemma_byte_token(raw_tok, (size_t)rlen, &bv)) { j->byte_ids[bv] = tid; continue; }
            int nlen = gemma_norm_u2581_to_space(raw_tok, (size_t)rlen, norm_tok, sizeof(norm_tok));
            if (nlen < 0) continue;
            if (rlen == 3 && raw_tok[0] == 0xE2 && raw_tok[1] == 0x96 && raw_tok[2] == 0x81) {
                j->u2581_id = tid; j->ascii_sym[' '] = tid;
            } else if (nlen == 1 && norm_tok[0] < 128 && norm_tok[0] != ' ') {
                j->ascii_sym[norm_tok[0]] = tid;
            }
        } else if (rlen == 1) {
            j->byte_ids[raw_tok[0]] = tid;
        }
        j->duplicates += insert_vocab(t, (uint32_t)off, (uint16_t)rlen, tid);
        off += (size_t)rlen + 1;
    }
    j->rc = 0;
    return NULL;
}

typedef struct {
    BpeTables *t; const uint8_t *buf; size_t start; size_t end; uint32_t start_rank, end_rank;
    uint8_t can_join_ascii[128][128]; uint8_t bmp_can_pre_u2581[8192];
    uint8_t nonbmp_can_pre_u2581; uint8_t has_bf_merge; int rc;
} MergeJob;

static void *merge_parse_worker(void *arg) {
    MergeJob *j = (MergeJob *)arg;
    BpeTables *t = j->t;
    size_t p = j->start;
    uint32_t rank = j->start_rank;
    uint8_t joined[2048], norm1[1024], norm2[1024];
    uint8_t *part1 = joined;
    while (p < j->end) {
        skip_ws(j->buf, &p, j->end);
        if (p >= j->end || j->buf[p] == ']') break;
        if (j->buf[p] == ',') { p++; skip_ws(j->buf, &p, j->end); }
        if (p >= j->end || j->buf[p] == ']') break;
        if (rank >= j->end_rank) { j->rc = -9; return NULL; }
        int len1 = -1;
        int pair_array = j->buf[p] == '[';
        if (pair_array) {
            p++; skip_ws(j->buf, &p, j->end);
            if (p >= j->end || j->buf[p] != '"') { j->rc = -2; return NULL; }
            p++;
            len1 = GEMMA ? parse_json_utf8_str(j->buf, &p, j->end, part1, sizeof(joined) / 2)
                                  : parse_json_gpt2_str(j->buf, &p, j->end, t->cp_to_byte, part1, sizeof(joined) / 2);
            if (len1 == -1) { j->rc = -3; return NULL; }
            skip_ws(j->buf, &p, j->end);
            if (p < j->end && j->buf[p] == ',') p++;
            skip_ws(j->buf, &p, j->end);
            if (p >= j->end || j->buf[p] != '"') { j->rc = -4; return NULL; }
            p++;
        } else if (j->buf[p] == '"') {
            size_t s_start = ++p, sp_pos = s_start;
            while (sp_pos < j->end && j->buf[sp_pos] != ' ' && j->buf[sp_pos] != '"') {
                if (j->buf[sp_pos] == '\\') sp_pos++;
                sp_pos++;
            }
            if (sp_pos >= j->end || j->buf[sp_pos] != ' ') { j->rc = -6; return NULL; }
            uint8_t tmp_q[1024];
            size_t seg1 = sp_pos - s_start;
            if (seg1 + 2 < sizeof(tmp_q)) {
                memcpy(tmp_q, j->buf + s_start, seg1); tmp_q[seg1] = '"';
                size_t z = 0;
                len1 = GEMMA ? parse_json_utf8_str(tmp_q, &z, seg1 + 1, part1, sizeof(joined) / 2)
                                      : parse_json_gpt2_str(tmp_q, &z, seg1 + 1, t->cp_to_byte, part1, sizeof(joined) / 2);
            }
            p = sp_pos + 1;
        } else { j->rc = -8; return NULL; }

        /* Parse adjacent halves so the merged token already occupies one span. */
        uint8_t *part2 = joined + (len1 > 0 ? len1 : 0);
        int len2 = GEMMA ? parse_json_utf8_str(j->buf, &p, j->end, part2, sizeof(joined) / 2)
                               : parse_json_gpt2_str(j->buf, &p, j->end, t->cp_to_byte, part2, sizeof(joined) / 2);
        if (len2 == -1) { j->rc = pair_array ? -5 : -7; return NULL; }
        if (pair_array) {
            skip_ws(j->buf, &p, j->end);
            if (p < j->end && j->buf[p] == ']') p++;
        }

        if (len1 > 0 && len2 > 0 && len1 + len2 <= (int)sizeof(joined)) {
            int32_t id1 = -1, id2 = -1, id_out = -1;
            if (GEMMA) {
                uint8_t b1 = 0, b2 = 0;
                int bf1 = is_gemma_byte_token(part1, (size_t)len1, &b1);
                int bf2 = is_gemma_byte_token(part2, (size_t)len2, &b2);
                id1 = bf1 ? t->byte_ids[b1] : vocab_lookup(t, part1, (size_t)len1, fast_hash(part1, (size_t)len1));
                id2 = bf2 ? t->byte_ids[b2] : vocab_lookup(t, part2, (size_t)len2, fast_hash(part2, (size_t)len2));
                id_out = vocab_lookup(t, joined, (size_t)(len1 + len2), fast_hash(joined, (size_t)(len1 + len2)));
                if (id1 >= 0 && id2 >= 0 && id_out >= 0) {
                    if (bf1 || bf2) j->has_bf_merge = 1;
                    else {
                        int nl1 = gemma_norm_u2581_to_space(part1, (size_t)len1, norm1, sizeof(norm1));
                        int nl2 = gemma_norm_u2581_to_space(part2, (size_t)len2, norm2, sizeof(norm2));
                        if (nl1 > 0 && nl2 > 0) {
                            uint32_t last_cp = 0, first_cp = 0; size_t c1 = 0, c2 = 0, ii = 0;
                            while (ii < (size_t)nl1) { if (utf8_decode_cp(norm1, ii, (size_t)nl1, &last_cp, &c1) != 0) break; ii += c1; }
                            if (ii == (size_t)nl1 && utf8_decode_cp(norm2, 0, (size_t)nl2, &first_cp, &c2) == 0) {
                                if (first_cp == ' ') {
                                    if (last_cp < 65536) j->bmp_can_pre_u2581[last_cp >> 3] |= (uint8_t)(1u << (last_cp & 7));
                                    else j->nonbmp_can_pre_u2581 = 1;
                                } else if (last_cp < 128 && first_cp < 128) {
                                    j->can_join_ascii[last_cp][first_cp] = 1;
                                }
                            }
                        }
                    }
                }
            } else {
                id1 = len1 == 1 ? t->byte_ids[part1[0]] : vocab_lookup(t, part1, (size_t)len1, fast_hash(part1, (size_t)len1));
                id2 = len2 == 1 ? t->byte_ids[part2[0]] : vocab_lookup(t, part2, (size_t)len2, fast_hash(part2, (size_t)len2));
                id_out = vocab_lookup(t, joined, (size_t)(len1 + len2), fast_hash(joined, (size_t)(len1 + len2)));
            }
            if (id1 >= 0 && id2 >= 0 && id_out >= 0) {
                insert_merge(t, ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2, rank, id_out);
            }
        }
        rank++;
    }
    j->rc = 0;
    return NULL;
}

/* Each split count includes its trailing separator. Only the last can
   contain one additional entry. Leave enough empty slots for linear probing. */
static uint32_t plan_capacity(
    size_t len, const size_t *starts, const size_t *ends, const uint32_t *counts, uint32_t parts
) {
    if (!starts || !ends || !counts || parts == 0 || parts > 16) return 0;
    uint64_t count = 1;
    for (uint32_t i = 0; i < parts; i++) {
        if (starts[i] > ends[i] || ends[i] > len || (i && starts[i] < ends[i - 1])) return 0;
        count += counts[i];
    }
    if (count >= (1u << 30)) return 0;
    uint32_t cap = 1024;
    while (cap <= count * 2u) cap <<= 1;
    return cap;
}

static int parse_parts(void *jobs, size_t stride, uint32_t parts, void *(*worker)(void *)) {
    pthread_t threads[16];
    uint32_t k = 1;
    for (; k < parts; k++) {
        if (pthread_create(&threads[k], NULL, worker, (uint8_t *)jobs + k * stride)) break;
    }
    if (k == parts) worker(jobs);
    for (uint32_t i = 1; i < k; i++) pthread_join(threads[i], NULL);
    return k == parts;
}

BpeTables *bpe_create_from_json_plan(
    const uint8_t *vocab_json, size_t vocab_json_len,
    const uint8_t *merges_json, size_t merges_json_len,
    const uint8_t *special_first2, uint32_t n_special2,
    const uint8_t *special_single, uint32_t n_special1,
    const uint8_t *added_bytes, const uint16_t *added_lens, const int32_t *added_ids, uint32_t n_added,
    uint8_t all_simple_added, int pat_kind, int ignore_merges, int has_nfc,
    const uint8_t *bmp_table, const AstralRun *astral_runs, uint32_t n_astral_runs,
    uint32_t *out_vocab_count,
    const size_t *v_starts, const size_t *v_ends, const uint32_t *v_counts, uint32_t v_parts,
    const size_t *m_starts, const size_t *m_ends, const uint32_t *m_counts, uint32_t m_parts
) {
    if (!vocab_json || !merges_json || vocab_json_len > UINT32_MAX || merges_json_len > UINT32_MAX) return NULL;
    uint32_t vcap = plan_capacity(vocab_json_len, v_starts, v_ends, v_counts, v_parts);
    uint32_t mcap = plan_capacity(merges_json_len, m_starts, m_ends, m_counts, m_parts);
    if (!vcap || !mcap) return NULL;
    BpeTables *t = (BpeTables *)calloc(1, sizeof(BpeTables));
    if (!t) return NULL;
    t->vocab = (VocabSlot *)calloc(vcap, sizeof(VocabSlot));
    t->vocab_blob = (uint8_t *)malloc(vocab_json_len);
    t->merges = (MergeSlot *)calloc(mcap, sizeof(MergeSlot));
    if (!t->vocab || !t->vocab_blob || !t->merges) { bpe_free(t); return NULL; }
    t->vocab_mask = vcap - 1; t->merge_mask = mcap - 1;
    t->pat_kind = pat_kind; t->ignore_merges = ignore_merges; t->has_nfc = has_nfc;
    t->bmp_table = bmp_table; t->astral_runs = astral_runs; t->n_astral_runs = n_astral_runs;
    t->single_first_byte = -1; t->u2581_id = -1;
    for (uint32_t b = 0; b < 128; b++) {
        uint8_t classes = bmp_table[256u + ((uint32_t)bmp_table[0] << 7) + (b >> 1)];
        t->ascii_class[b] = (classes >> ((b & 1u) * 4u)) & 15u;
    }
    init_gpt2_cp_to_byte(t->cp_to_byte);
    for (int i = 0; i < 256; i++) t->byte_ids[i] = -1;
    for (int i = 0; i < 128; i++) t->ascii_sym[i] = -1;
    for (uint32_t i = 0; i < ADDED_4B_BUCKETS; i++) t->added_4b_head[i] = -1;
    for (uint32_t i = 0; i < 256; i++) t->added_short_head[i] = -1;
    VocabJob vjobs[16];
    for (uint32_t k = 0; k < v_parts; k++) {
        vjobs[k] = (VocabJob){ .t = t, .buf = vocab_json, .start = v_starts[k], .end = v_ends[k],
                              .capacity = v_counts[k] + (k + 1 == v_parts) };
    }
    if (!parse_parts(vjobs, sizeof(*vjobs), v_parts, vocab_parse_worker)) { bpe_free(t); return NULL; }

    for (uint32_t k = 0; k < v_parts; k++) {
        if (vjobs[k].rc) { bpe_free(t); return NULL; }
        t->vocab_count += vjobs[k].total_parsed - vjobs[k].duplicates;
        for (int b = 0; b < 256; b++) if (vjobs[k].byte_ids[b] >= 0) t->byte_ids[b] = vjobs[k].byte_ids[b];
        for (int b = 0; b < 128; b++) if (vjobs[k].ascii_sym[b] >= 0) t->ascii_sym[b] = vjobs[k].ascii_sym[b];
        if (vjobs[k].u2581_id >= 0) t->u2581_id = vjobs[k].u2581_id;
    }
    for (int b = 0; b < 256; b++) if (t->byte_ids[b] < 0) { bpe_free(t); return NULL; }
    if (GEMMA && t->u2581_id < 0) { bpe_free(t); return NULL; }

    MergeJob mjobs[16];
    uint32_t rank = 1;
    for (uint32_t k = 0; k < m_parts; k++) {
        uint32_t next = rank + m_counts[k] + (k + 1 == m_parts);
        mjobs[k] = (MergeJob){ .t = t, .buf = merges_json, .start = m_starts[k], .end = m_ends[k],
                              .start_rank = rank, .end_rank = next };
        rank = next;
    }
    if (!parse_parts(mjobs, sizeof(*mjobs), m_parts, merge_parse_worker)) { bpe_free(t); return NULL; }
    for (uint32_t k = 0; k < m_parts; k++) {
        if (mjobs[k].rc) { bpe_free(t); return NULL; }
        if (GEMMA) {
            for (int a = 0; a < 128; a++) for (int b = 0; b < 128; b++) t->can_join_ascii[a][b] |= mjobs[k].can_join_ascii[a][b];
            for (int i = 0; i < 8192; i++) t->bmp_can_pre_u2581[i] |= mjobs[k].bmp_can_pre_u2581[i];
            t->nonbmp_can_pre_u2581 |= mjobs[k].nonbmp_can_pre_u2581;
            t->has_bf_merge |= mjobs[k].has_bf_merge;
        }
    }

    {
        int32_t sym_tid[128];
        for (int a = 0; a < 128; a++) {
            sym_tid[a] = (GEMMA && t->ascii_sym[a] >= 0) ? t->ascii_sym[a] : t->byte_ids[a];
        }
        for (int a = 0; a < 128; a++) {
            int32_t ta = sym_tid[a];
            if (ta < 0) continue;
            uint64_t hi = (uint64_t)(uint32_t)ta << 32;
            for (int b = 0; b < 128; b++) {
                int32_t tb = sym_tid[b];
                if (tb < 0) continue;
                uint64_t pair = hi | (uint32_t)tb;
                uint32_t slot = (uint32_t)mix64(pair) & t->merge_mask;
                while (t->merges[slot].rank != 0) {
                    if (t->merges[slot].pair == pair) {
                        t->ascii_pair_rank[a][b] = t->merges[slot].rank;
                        t->ascii_pair_new[a][b] = t->merges[slot].new_id;
                        break;
                    }
                    slot = (slot + 1) & t->merge_mask;
                }
            }
        }
    }

    for (uint32_t i = 0; i < n_special2; i++) t->special_pair[((uint16_t)special_first2[2 * i] << 8) | special_first2[2 * i + 1]] = 1;
    for (uint32_t i = 0; i < n_special1; i++) t->special_single[special_single[i]] = 1;
    t->all_simple_added = all_simple_added;
    if (all_simple_added && n_added > 0) {
        t->added = (AddedTok *)calloc(n_added, sizeof(AddedTok));
        if (!t->added) { bpe_free(t); return NULL; }
        t->n_added = n_added;
        int32_t tail_4b[ADDED_4B_BUCKETS], tail_sh[256];
        for (uint32_t i = 0; i < ADDED_4B_BUCKETS; i++) tail_4b[i] = -1;
        for (uint32_t i = 0; i < 256; i++) tail_sh[i] = -1;
        size_t off = 0; int distinct_first = 0, only_first = -1;
        for (uint32_t i = 0; i < n_added; i++) {
            uint16_t alen = added_lens[i];
            if (alen == 0 || alen > 64) { bpe_free(t); return NULL; }
            memcpy(t->added[i].bytes, added_bytes + off, alen);
            t->added[i].len = alen; t->added[i].token_id = added_ids[i]; t->added[i].next_idx = -1;
            uint8_t b0 = t->added[i].bytes[0];
            if (!t->special_first[b0]) { t->special_first[b0] = 1; distinct_first++; only_first = (int)b0; }
            if (alen >= 4) {
                uint32_t bk = hash4(t->added[i].bytes);
                if (tail_4b[bk] < 0) t->added_4b_head[bk] = (int32_t)i; else t->added[tail_4b[bk]].next_idx = (int32_t)i;
                tail_4b[bk] = (int32_t)i;
            } else {
                if (tail_sh[b0] < 0) t->added_short_head[b0] = (int32_t)i; else t->added[tail_sh[b0]].next_idx = (int32_t)i;
                tail_sh[b0] = (int32_t)i;
            }
            off += alen;
        }
        if (distinct_first == 1) t->single_first_byte = only_first;
    }
    if (out_vocab_count) *out_vocab_count = t->vocab_count;
    return t;
}
#if defined(__clang__)
#pragma clang optimize on
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
"""

# ---------------------------------------------------------------------------
# Shared piece caches and encoder workers
# ---------------------------------------------------------------------------

_C_ENCODE_SHARED = (
    _C_COMMON_HDR
    + r"""
#include <stdatomic.h>

#if defined(__GNUC__) && !defined(__clang__)
/* The byte scanner uses explicit vectors. Automatic vectorization of the
   variable-length cache and merge loops costs more to compile than it saves. */
#pragma GCC optimize ("no-tree-vectorize")
#endif

#define HOT_BITS   16u
#define WIDE_BITS  14u
#define LONG_SLOTS 2048u
#define LONG_MASK  (LONG_SLOTS - 1u)

/* For pieces up to seven bytes the high byte of the key holds the length.
   Longer pieces need both overlapping words and a separate length. */
typedef struct {
    uint64_t key;
    int32_t ids[2];
} HotCacheSlot;

typedef struct {
    HotCacheSlot first;
    uint64_t last, len;
} WideCacheSlot;

_Static_assert(sizeof(HotCacheSlot) == 16, "four short pieces per cache line");
_Static_assert(sizeof(WideCacheSlot) == 32, "two wide pieces per cache line");

typedef struct {
    uint64_t hash;
    uint16_t byte_len;
    uint16_t n_ids;
    uint8_t bytes[28];
    int32_t ids[6];
} LongCacheSlot;

typedef struct {
    _Atomic uint64_t tag;
    uint8_t byte_len, n_ids;
    uint8_t bytes[30];
    int32_t ids[6];
} MemoSlot;

_Static_assert(sizeof(MemoSlot) == 64, "one memo slot per cache line");
#define MEMO_PROBES 4u

typedef struct {
    MemoSlot *slots;
    uint32_t mask;
} SharedMemo;

typedef struct {
    HotCacheSlot hot[1u << HOT_BITS];
    WideCacheSlot wide[1u << WIDE_BITS];
    LongCacheSlot lng[LONG_SLOTS];
    SharedMemo *shared;
} ThreadCache;

static inline int copy_cached_ids(int32_t *out, size_t max_out, const int32_t *ids, int n) {
    size_t count = (size_t)n < max_out ? (size_t)n : max_out;
    memcpy(out, ids, count * sizeof(*out));
    return n;
}

static inline const MemoSlot *memo_find(
    const SharedMemo *m, const uint8_t *p, size_t len, uint64_t h, int32_t *out, size_t max_out
) {
    if (!m || len > sizeof(m->slots->bytes)) return NULL;
    for (uint32_t i = 0; i < MEMO_PROBES; i++) {
        const MemoSlot *slot = &m->slots[((uint32_t)h + i) & m->mask];
        uint64_t tag = atomic_load_explicit(&slot->tag, memory_order_acquire);
        if (tag == 0) break;
        if (tag == (h | 2u) && slot->byte_len == len && memcmp(slot->bytes, p, len) == 0) {
            copy_cached_ids(out, max_out, slot->ids, slot->n_ids);
            return slot;
        }
    }
    return NULL;
}

static inline void memo_publish(
    SharedMemo *m, const uint8_t *p, size_t len, uint64_t h, const int32_t *ids, int n
) {
    if (!m || len > sizeof(m->slots->bytes) || n > 6) return;
    for (uint32_t i = 0; i < MEMO_PROBES; i++) {
        MemoSlot *slot = &m->slots[((uint32_t)h + i) & m->mask];
        uint64_t tag = atomic_load_explicit(&slot->tag, memory_order_acquire);
        if (tag == (h | 2u) && slot->byte_len == len && memcmp(slot->bytes, p, len) == 0) return;
        /* 0 is empty, 1 reserves the payload for its sole writer. */
        if (tag != 0 || !atomic_compare_exchange_strong_explicit(
                &slot->tag, &tag, 1, memory_order_relaxed, memory_order_relaxed)) continue;
        slot->byte_len = (uint8_t)len;
        slot->n_ids = (uint8_t)n;
        memcpy(slot->bytes, p, len);
        memcpy(slot->ids, ids, (size_t)n * sizeof(*ids));
        atomic_store_explicit(&slot->tag, h | 2u, memory_order_release);
        return;
    }
}

static inline uint64_t read_le64(const uint8_t *p) {
    uint64_t word;
    memcpy(&word, p, sizeof(word));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    word = __builtin_bswap64(word);
#endif
    return word;
}

static inline uint64_t piece_index(uint64_t key, unsigned bits) {
    return ((key ^ (key >> 32)) * 0x9e3779b97f4a7c15ULL) >> (64 - bits);
}

static inline void store_long(LongCacheSlot *slot, const uint8_t *p, size_t len, uint64_t h,
                              const int32_t *ids, int n) {
    slot->hash = h;
    slot->byte_len = (uint16_t)len;
    slot->n_ids = (uint16_t)n;
    memcpy(slot->bytes, p, len);
    memcpy(slot->ids, ids, (size_t)n * sizeof(*ids));
}

static inline int piece_cache_find(
    ThreadCache *tc, const uint8_t *p, size_t len, uint64_t h, int32_t *out, size_t max_out
) {
    LongCacheSlot *lng = NULL;
    if (len <= sizeof(tc->lng[0].bytes)) {
        lng = &tc->lng[(uint32_t)h & LONG_MASK];
        if (lng->hash == h && lng->byte_len == len && memcmp(lng->bytes, p, len) == 0)
            return copy_cached_ids(out, max_out, lng->ids, lng->n_ids);
    }
    const MemoSlot *slot = memo_find(tc->shared, p, len, h, out, max_out);
    if (!slot) return -1;
    if (lng && (len > 16 || slot->n_ids > 2)) store_long(lng, p, len, h, slot->ids, slot->n_ids);
    return slot->n_ids;
}

static inline void piece_cache_store(
    ThreadCache *tc, const uint8_t *p, size_t len, uint64_t h, const int32_t *ids, int n
) {
    if (len <= sizeof(tc->lng[0].bytes) && n <= 6 && (len > 16 || n > 2)) {
        store_long(&tc->lng[(uint32_t)h & LONG_MASK], p, len, h, ids, n);
    }
    memo_publish(tc->shared, p, len, h, ids, n);
}

static int encode_piece_miss(const BpeTables *, const uint8_t *, size_t, uint64_t, int32_t *, size_t);

static __attribute__((noinline)) int encode_piece_slow(
    const BpeTables *t, ThreadCache *tc, const uint8_t *p, size_t len, int32_t *dest, size_t room
) {
    uint64_t h = fast_hash(p, len);
    int cached = piece_cache_find(tc, p, len, h, dest, room);
    if (cached >= 0) return cached;
    int n = encode_piece_miss(t, p, len, h, dest, room);
    if (n > 0 && (size_t)n <= room) piece_cache_store(tc, p, len, h, dest, n);
    return n;
}

/* Both encoders reserve one spare id. A hit always writes the pair but
   only the ids counted by the caller are part of the document. */
static inline int encode_piece(
    const BpeTables *t, ThreadCache *tc, const uint8_t *p, size_t len, size_t remaining, int32_t *dest, size_t room
) {
    if (len > 16 || remaining < 8) return encode_piece_slow(t, tc, p, len, dest, room);
    uint64_t key = read_le64(p), last = 0;
    HotCacheSlot *slot;
    WideCacheSlot *wide = NULL;
    if (len < 8) {
        key = (key & (UINT64_MAX >> ((8 - len) * 8))) | ((uint64_t)len << 56);
        slot = &tc->hot[piece_index(key, HOT_BITS)];
    } else {
        last = read_le64(p + len - 8);
        wide = &tc->wide[piece_index(key ^ (last * 0xd6e8feb86659fd93ULL) ^ len, WIDE_BITS)];
        slot = &wide->first;
    }
    if (slot->key == key && (!wide || (wide->last == last && wide->len == len))) {
        memcpy(dest, slot->ids, sizeof(slot->ids));
        return 1 + (slot->ids[1] >= 0);
    }
    int n = encode_piece_slow(t, tc, p, len, dest, room);
    if (n == 1 || (n == 2 && room > 1)) {
        *slot = (HotCacheSlot){key, {dest[0], n == 2 ? dest[1] : -1}};
        if (wide) { wide->last = last; wide->len = len; }
    }
    return n;
}

static inline MergeSlot merge_lookup(const BpeTables *t, int32_t left, int32_t right) {
    uint64_t pair = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint32_t slot = (uint32_t)mix64(pair) & t->merge_mask;
    while (t->merges[slot].rank != 0) {
        if (t->merges[slot].pair == pair) return t->merges[slot];
        slot = (slot + 1) & t->merge_mask;
    }
    MergeSlot empty = {0, 0, -1};
    return empty;
}

#if defined(__clang__)
#pragma clang optimize off
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("O0")
#endif
typedef struct { uint64_t key; } HeapItem;

static inline void heap_push(HeapItem *h, int *hsize, uint64_t key) {
    int i = (*hsize)++;
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (h[p].key <= key) break;
        h[i] = h[p]; i = p;
    }
    h[i].key = key;
}

static inline uint64_t heap_pop(HeapItem *h, int *hsize) {
    uint64_t top = h[0].key;
    int n = --(*hsize);
    if (n > 0) {
        uint64_t x = h[n].key;
        int i = 0;
        while ((i << 1) + 1 < n) {
            int l = (i << 1) + 1, r = l + 1;
            int c = (r < n && h[r].key < h[l].key) ? r : l;
            if (x <= h[c].key) break;
            h[i] = h[c]; i = c;
        }
        h[i].key = x;
    }
    return top;
}

static int merge_long_piece(
    const BpeTables *t, int32_t *syms, int n, const uint8_t *ascii_hint, int32_t *out_ids, size_t max_out
) {
    int32_t sp[256], sn[256]; HeapItem sh[768];
    int32_t *prev = (n <= 256) ? sp : (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *next = (n <= 256) ? sn : (int32_t *)malloc((size_t)n * sizeof(int32_t));
    HeapItem *heap = (n <= 256) ? sh : (HeapItem *)malloc((size_t)(3 * n + 8) * sizeof(HeapItem));
    if (!prev || !next || !heap) { if (n > 256) { free(prev); free(next); free(heap); } return -1; }
    for (int i = 0; i < n; i++) { prev[i] = i - 1; next[i] = (i + 1 < n) ? (i + 1) : -1; }
    int hsize = 0;
    for (int i = 0; i < n - 1; i++) {
        uint32_t r;
        if (ascii_hint && ((ascii_hint[i] | ascii_hint[i + 1]) < 0x80u)) {
            r = t->ascii_pair_rank[ascii_hint[i]][ascii_hint[i + 1]];
        } else {
            r = merge_lookup(t, syms[i], syms[i + 1]).rank;
        }
        if (r != 0) heap_push(heap, &hsize, ((uint64_t)r << 32) | (uint32_t)i);
    }
    while (hsize > 0) {
        uint64_t top = heap_pop(heap, &hsize);
        uint32_t rank = (uint32_t)(top >> 32); int i = (int)(uint32_t)top;
        if (syms[i] < 0) continue;
        int j = next[i]; if (j < 0 || syms[j] < 0) continue;
        MergeSlot ms = merge_lookup(t, syms[i], syms[j]);
        if (ms.rank != rank) continue;
        syms[i] = ms.new_id; syms[j] = -1;
        int nj = next[j]; next[i] = nj; if (nj >= 0) prev[nj] = i;
        int pi = prev[i];
        if (pi >= 0) { MergeSlot ml = merge_lookup(t, syms[pi], syms[i]); if (ml.rank != 0) heap_push(heap, &hsize, ((uint64_t)ml.rank << 32) | (uint32_t)pi); }
        if (nj >= 0) { MergeSlot mr = merge_lookup(t, syms[i], syms[nj]); if (mr.rank != 0) heap_push(heap, &hsize, ((uint64_t)mr.rank << 32) | (uint32_t)i); }
    }
    int out_cnt = 0;
    for (int cur = 0; cur >= 0; cur = next[cur]) { if ((size_t)out_cnt < max_out) out_ids[out_cnt] = syms[cur]; out_cnt++; }
    if (n > 256) { free(prev); free(next); free(heap); }
    return out_cnt;
}

#if defined(__clang__)
#pragma clang optimize on
#elif defined(__GNUC__)
#pragma GCC optimize ("O1")
#endif
static int bpe_merge_syms(
    const BpeTables *t, int32_t *syms, int n, const uint8_t *ascii_hint, int32_t *out_ids, size_t max_out
) {
    if (n <= 0) return 0;
    if (n == 1) { if (max_out > 0) out_ids[0] = syms[0]; return 1; }
    if (n <= 24) {
        uint32_t prank[24];
        int32_t pnew[24];
        uint32_t best_rank = 0xFFFFFFFFu;
        int best_idx = -1;
        for (int i = 0; i < n - 1; i++) {
            uint32_t r;
            int32_t nid;
            if (ascii_hint && ((ascii_hint[i] | ascii_hint[i + 1]) < 0x80u)) {
                r = t->ascii_pair_rank[ascii_hint[i]][ascii_hint[i + 1]];
                nid = t->ascii_pair_new[ascii_hint[i]][ascii_hint[i + 1]];
            } else {
                MergeSlot ms = merge_lookup(t, syms[i], syms[i + 1]);
                r = ms.rank;
                nid = ms.new_id;
            }
            if (r == 0) r = 0xFFFFFFFFu;
            prank[i] = r;
            pnew[i] = nid;
            if (r < best_rank) { best_rank = r; best_idx = i; }
        }
        while (best_idx >= 0) {
            syms[best_idx] = pnew[best_idx];
            int last = n - 2;
            for (int i = best_idx + 1; i < n - 1; i++) syms[i] = syms[i + 1];
            for (int i = best_idx + 1; i < last; i++) {
                prank[i] = prank[i + 1];
                pnew[i] = pnew[i + 1];
            }
            n--;
            if (n <= 1) break;
            if (best_idx > 0) {
                MergeSlot ml = merge_lookup(t, syms[best_idx - 1], syms[best_idx]);
                prank[best_idx - 1] = ml.rank ? ml.rank : 0xFFFFFFFFu;
                pnew[best_idx - 1] = ml.new_id;
            }
            if (best_idx < n - 1) {
                MergeSlot mr = merge_lookup(t, syms[best_idx], syms[best_idx + 1]);
                prank[best_idx] = mr.rank ? mr.rank : 0xFFFFFFFFu;
                pnew[best_idx] = mr.new_id;
            }
            best_rank = 0xFFFFFFFFu;
            best_idx = -1;
            for (int i = 0; i < n - 1; i++) {
                if (prank[i] < best_rank) { best_rank = prank[i]; best_idx = i; }
            }
        }
        size_t cn = (size_t)n < max_out ? (size_t)n : max_out;
        for (size_t k = 0; k < cn; k++) out_ids[k] = syms[k];
        return n;
    }
    return merge_long_piece(t, syms, n, ascii_hint, out_ids, max_out);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
static inline int grow_tok_buf(int32_t **buf, uint64_t *cap, uint64_t needed) {
    if (needed <= *cap) return 0;
    uint64_t nc = (*cap) ? (*cap) : 65536u;
    while (nc < needed) nc *= 2u;
    int32_t *nb = (int32_t *)realloc(*buf, (size_t)nc * sizeof(int32_t));
    if (!nb) return -1;
    *buf = nb; *cap = nc; return 0;
}

static inline int match_added_at(const BpeTables *t, const uint8_t *s, size_t i, size_t n) {
    size_t rem = n - i;
    if (rem >= 4) {
        int32_t idx = t->added_4b_head[hash4(s + i)];
        while (idx >= 0) {
            uint16_t al = t->added[idx].len;
            if (al <= rem && memcmp(s + i, t->added[idx].bytes, al) == 0) return idx;
            idx = t->added[idx].next_idx;
        }
    }
    int32_t sidx = t->added_short_head[s[i]];
    while (sidx >= 0) {
        uint16_t al = t->added[sidx].len;
        if (al <= rem && memcmp(s + i, t->added[sidx].bytes, al) == 0) return sidx;
        sidx = t->added[sidx].next_idx;
    }
    return -1;
}

typedef struct {
    const int32_t *off32; const int64_t *off64; const uint8_t *str_bytes;
    const uint8_t *valid_bitmap; int64_t bit_offset; uint32_t n_docs; uint32_t global_doc_start;
} ChunkDesc;

typedef struct { uint32_t global_doc; uint32_t chunk_idx; uint32_t rel_doc; } FallbackDoc;

typedef struct {
    const BpeTables *t; const ChunkDesc *chunks; uint32_t n_chunks;
    uint32_t g_start, g_end, first_chunk;
    uint64_t est_bytes;
    int64_t raw_cap; int64_t post_eos_cap; int append_eos; int32_t eos_id;
    int32_t *tokens; uint64_t n_tokens; uint32_t *doc_lens; uint32_t n_docs; uint32_t n_valid_docs;
    FallbackDoc *fallbacks; uint32_t n_fallbacks; int rc;
} EncodeJob;

typedef struct {
    EncodeJob *jobs;
    SharedMemo *shared;
    uint32_t count;
    _Atomic uint32_t next;
} EncodeQueue;

typedef struct {
    uint64_t tokens_ptr; uint64_t n_tokens; uint64_t doc_lens_ptr;
    uint32_t n_docs; uint32_t n_valid_docs; uint32_t g_start; uint32_t n_fallbacks; uint64_t fallbacks_ptr;
} EncodeShardOut;
"""
)

_C_ENCODE_DRIVER_TAIL = r"""
#if defined(__clang__)
#pragma clang optimize off
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("O0")
#endif
static int encode_doc_direct(
    const BpeTables *t, ThreadCache *tc, const uint8_t *s, size_t n,
    uint64_t tok_limit, int append_eos, int32_t eos_id, int64_t post_eos_cap,
    int32_t **out_buf_io, uint64_t *out_cap_io, uint64_t *out_cur_io, uint32_t *out_doc_len
) {
    if (t->has_nfc) {
        for (size_t i = 0; i < n; i++) if (s[i] >= 0x80) return 1;
    }
    if (!t->all_simple_added) {
        for (size_t i = 0; i < n; i++) {
            uint8_t b = s[i];
            if (t->special_single[b]) return 1;
            if (i + 1 < n && t->special_pair[((uint16_t)b << 8) | s[i + 1]]) return 1;
        }
    }
    uint64_t saved_cur = *out_cur_io, doc_toks = 0;
    size_t doc_pos = 0;
    if (t->all_simple_added && t->n_added > 0 && tok_limit > 0) {
        size_t i = 0;
        if (t->single_first_byte >= 0) {
            int ch = t->single_first_byte;
            while (i < n && doc_toks < tok_limit) {
                const uint8_t *hit = (const uint8_t *)memchr(s + i, ch, n - i);
                if (!hit) break;
                size_t hi = (size_t)(hit - s);
                if (t->special_single[s[hi]] || (hi + 1 < n && t->special_pair[((uint16_t)s[hi] << 8) | s[hi + 1]])) {
                    int m = match_added_at(t, s, hi, n);
                    if (m >= 0) {
                        if (hi > doc_pos) {
                            int rc = encode_span_mode(t, tc, s, doc_pos, hi, tok_limit, &doc_toks, out_buf_io, out_cap_io, out_cur_io);
                            if (rc != 0) { *out_cur_io = saved_cur; return rc; }
                        }
                        if (doc_toks >= tok_limit) { doc_pos = n; break; }
                        if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + 1) != 0) { *out_cur_io = saved_cur; return -1; }
                        (*out_buf_io)[(*out_cur_io)++] = t->added[m].token_id;
                        doc_toks++; i = hi + t->added[m].len; doc_pos = i; continue;
                    }
                }
                i = hi + 1;
            }
        } else {
            while (i < n && doc_toks < tok_limit) {
                uint8_t b = s[i];
                if (t->special_first[b] && (t->special_single[b] || (i + 1 < n && t->special_pair[((uint16_t)b << 8) | s[i + 1]]))) {
                    int m = match_added_at(t, s, i, n);
                    if (m >= 0) {
                        if (i > doc_pos) {
                            int rc = encode_span_mode(t, tc, s, doc_pos, i, tok_limit, &doc_toks, out_buf_io, out_cap_io, out_cur_io);
                            if (rc != 0) { *out_cur_io = saved_cur; return rc; }
                        }
                        if (doc_toks >= tok_limit) { doc_pos = n; break; }
                        if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + 1) != 0) { *out_cur_io = saved_cur; return -1; }
                        (*out_buf_io)[(*out_cur_io)++] = t->added[m].token_id;
                        doc_toks++; i += t->added[m].len; doc_pos = i; continue;
                    }
                }
                i++;
            }
        }
    }
    if (doc_pos < n && doc_toks < tok_limit) {
        int rc = encode_span_mode(t, tc, s, doc_pos, n, tok_limit, &doc_toks, out_buf_io, out_cap_io, out_cur_io);
        if (rc != 0) { *out_cur_io = saved_cur; return rc; }
    }
    if (append_eos && (post_eos_cap < 0 || doc_toks < (uint64_t)post_eos_cap)) {
        if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + 1) != 0) { *out_cur_io = saved_cur; return -1; }
        (*out_buf_io)[(*out_cur_io)++] = eos_id;
        doc_toks++;
    }
    *out_doc_len = (uint32_t)doc_toks;
    return 0;
}

static void encode_shard(EncodeJob *j, ThreadCache *tc) {
    uint32_t nd = j->g_end - j->g_start;
    j->n_docs = nd;
    uint32_t *dlens = (uint32_t *)calloc(nd, sizeof(uint32_t));
    uint64_t tok_cap = (j->est_bytes / 2u) + nd + 4096u;
    int32_t *toks = (int32_t *)malloc((size_t)tok_cap * sizeof(int32_t));
    if (!dlens || !toks) { free(dlens); free(toks); j->rc = -1; return; }

    uint64_t tok_cur = 0; uint32_t valid_cnt = 0;
    uint64_t tok_limit = (j->raw_cap >= 0) ? (uint64_t)j->raw_cap
                       : (j->post_eos_cap >= 0) ? (uint64_t)j->post_eos_cap
                       : (uint64_t)0x7FFFFFFFFFFFFFFFULL;
    FallbackDoc *fbs = NULL; uint32_t fb_cnt = 0, fb_cap = 0;
    uint32_t ck = j->first_chunk;

    for (uint32_t gd = j->g_start; gd < j->g_end; gd++) {
        while (ck + 1 < j->n_chunks && gd >= j->chunks[ck].global_doc_start + j->chunks[ck].n_docs) ck++;
        const ChunkDesc *c = &j->chunks[ck];
        uint32_t rd = gd - c->global_doc_start, ld = gd - j->g_start;
        if (c->valid_bitmap != NULL) {
            int64_t idx = c->bit_offset + (int64_t)rd;
            if (!((c->valid_bitmap[idx >> 3] >> (idx & 7)) & 1)) { dlens[ld] = 0; continue; }
        }
        uint64_t b0 = c->off64 ? (uint64_t)c->off64[rd] : (uint64_t)(uint32_t)c->off32[rd];
        uint64_t b1 = c->off64 ? (uint64_t)c->off64[rd + 1] : (uint64_t)(uint32_t)c->off32[rd + 1];
        size_t slen = (size_t)(b1 - b0);
        if (slen == 0) { dlens[ld] = 0; continue; }
        uint32_t dlen = 0;
        int rc = encode_doc_direct(j->t, tc, c->str_bytes + b0, slen, tok_limit,
            j->append_eos, j->eos_id, j->post_eos_cap, &toks, &tok_cap, &tok_cur, &dlen);
        if (rc < 0) { free(dlens); free(toks); free(fbs); j->rc = -2; return; }
        if (rc == 1) {
            if (fb_cnt == fb_cap) {
                fb_cap = fb_cap ? fb_cap * 2 : 64;
                FallbackDoc *nf = (FallbackDoc *)realloc(fbs, fb_cap * sizeof(FallbackDoc));
                if (!nf) { free(dlens); free(toks); free(fbs); j->rc = -3; return; }
                fbs = nf;
            }
            fbs[fb_cnt++] = (FallbackDoc){gd, ck, rd};
            dlens[ld] = DOC_FALLBACK_SENTINEL;
        } else {
            dlens[ld] = dlen;
            if (dlen > 0) valid_cnt++;
        }
    }
    j->tokens = toks; j->n_tokens = tok_cur; j->doc_lens = dlens;
    j->n_valid_docs = valid_cnt; j->fallbacks = fbs; j->n_fallbacks = fb_cnt; j->rc = 0;
}

static void *encode_worker(void *arg) {
    EncodeQueue *q = (EncodeQueue *)arg;
    void *storage = NULL;
    ThreadCache *tc = NULL;
    for (;;) {
        uint32_t i = atomic_fetch_add_explicit(&q->next, 1, memory_order_relaxed);
        if (i >= q->count) break;
        if (!tc) {
            storage = calloc(1, sizeof(ThreadCache) + 63u);
            if (!storage) { q->jobs[i].rc = -1; break; }
            tc = (ThreadCache *)(((uintptr_t)storage + 63u) & ~(uintptr_t)63u);
            tc->shared = q->shared;
        }
        encode_shard(&q->jobs[i], tc);
        if (q->jobs[i].rc) break;
    }
    free(storage);
    return NULL;
}

int bpe_encode_chunks_parallel(
    const BpeTables *t, const ChunkDesc *chunks, uint32_t n_chunks, uint32_t total_docs,
    int64_t raw_cap, int64_t post_eos_cap, int append_eos, int32_t eos_id,
    uint32_t num_threads, uint32_t n_jobs, EncodeShardOut *out_shards, uint32_t *out_n_shards
) {
    if (total_docs == 0 || n_chunks == 0) { *out_n_shards = 0; return 0; }
    if (num_threads == 0) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if (n_jobs == 0 || n_jobs > total_docs) return -4;
    uint32_t eff_t = num_threads < n_jobs ? num_threads : n_jobs;
    EncodeJob *jobs = (EncodeJob *)calloc(n_jobs, sizeof(EncodeJob));
    if (!jobs) return -1;

    uint64_t total_bytes = 0;
    for (uint32_t c = 0; c < n_chunks; c++) {
        uint32_t nd = chunks[c].n_docs;
        if (nd == 0) continue;
        uint64_t b0 = chunks[c].off64 ? (uint64_t)chunks[c].off64[0] : (uint64_t)(uint32_t)chunks[c].off32[0];
        uint64_t b1 = chunks[c].off64 ? (uint64_t)chunks[c].off64[nd] : (uint64_t)(uint32_t)chunks[c].off32[nd];
        total_bytes += (b1 - b0);
    }

    SharedMemo memo = {0};
    void *memo_storage = NULL;
    if (eff_t > 1) {
        uint32_t slots = 1u << 12;
        while (slots < total_bytes / 128u && slots < (1u << 20)) slots <<= 1;
        memo_storage = calloc(slots + 1u, sizeof(MemoSlot));
        if (memo_storage) {
            uintptr_t mask = sizeof(MemoSlot) - 1u;
            memo.slots = (MemoSlot *)(((uintptr_t)memo_storage + mask) & ~mask);
            memo.mask = slots - 1u;
        }
    }

    /* Shard indices fix output order independently of which worker finishes first. */
    pthread_t tids[64];
    uint32_t cur_doc = 0, cur_ck = 0; uint64_t rem_bytes = total_bytes;
    for (uint32_t w = 0; w < n_jobs; w++) {
        jobs[w].first_chunk = cur_ck;
        uint32_t rem_w = n_jobs - w, d0 = cur_doc, d1 = total_docs; uint64_t w_bytes = 0;
        if (rem_w == 1) { d1 = total_docs; w_bytes = rem_bytes; }
        else {
            uint64_t target = rem_bytes / rem_w; uint32_t max_d1 = total_docs - (rem_w - 1);
            d1 = d0;
            while (d1 < max_d1 && (d1 == d0 || w_bytes < target)) {
                while (cur_ck + 1 < n_chunks && d1 >= chunks[cur_ck].global_doc_start + chunks[cur_ck].n_docs) cur_ck++;
                const ChunkDesc *c = &chunks[cur_ck];
                uint32_t rd = d1 - c->global_doc_start, step = c->n_docs - rd;
                if (step > 8) step = 8;
                if (d1 + step > max_d1) step = max_d1 - d1;
                uint64_t b0 = c->off64 ? (uint64_t)c->off64[rd] : (uint64_t)(uint32_t)c->off32[rd];
                uint64_t b1 = c->off64 ? (uint64_t)c->off64[rd + step] : (uint64_t)(uint32_t)c->off32[rd + step];
                w_bytes += (b1 - b0); d1 += step;
            }
            rem_bytes = (w_bytes < rem_bytes) ? (rem_bytes - w_bytes) : 0;
        }
        cur_doc = d1;
        jobs[w].t = t; jobs[w].chunks = chunks; jobs[w].n_chunks = n_chunks;
        jobs[w].g_start = d0; jobs[w].g_end = d1; jobs[w].est_bytes = w_bytes;
        jobs[w].raw_cap = raw_cap; jobs[w].post_eos_cap = post_eos_cap;
        jobs[w].append_eos = append_eos; jobs[w].eos_id = eos_id;
    }
    EncodeQueue queue = {.jobs = jobs, .shared = memo.slots ? &memo : NULL, .count = n_jobs};
    atomic_init(&queue.next, 0);
    uint32_t started = 1;
    for (; started < eff_t; started++) {
        if (pthread_create(&tids[started], NULL, encode_worker, &queue) != 0) break;
    }
    if (started == eff_t) encode_worker(&queue);
    for (uint32_t k = 1; k < started; k++) pthread_join(tids[k], NULL);
    free(memo_storage);
    int rc = started == eff_t ? 0 : -10;
    for (uint32_t w = 0; w < n_jobs && !rc; w++) rc = jobs[w].rc;
    if (rc) {
        for (uint32_t k = 0; k < n_jobs; k++) {
            free(jobs[k].tokens); free(jobs[k].doc_lens); free(jobs[k].fallbacks);
        }
        free(jobs);
        return rc;
    }
    for (uint32_t w = 0; w < n_jobs; w++) {
        out_shards[w] = (EncodeShardOut){
            (uint64_t)(uintptr_t)jobs[w].tokens, jobs[w].n_tokens,
            (uint64_t)(uintptr_t)jobs[w].doc_lens, jobs[w].n_docs,
            jobs[w].n_valid_docs, jobs[w].g_start, jobs[w].n_fallbacks,
            (uint64_t)(uintptr_t)jobs[w].fallbacks
        };
    }
    free(jobs);
    *out_n_shards = n_jobs;
    return 0;
}

#if defined(__clang__)
#pragma clang optimize on
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

"""

# ---------------------------------------------------------------------------
# ByteLevel encoder
# ---------------------------------------------------------------------------

_BYTELEVEL_OPT = "-O3"
_C_ENCODE_BL_SRC = (
    _C_ENCODE_SHARED
    + r"""
#if defined(__clang__)
#pragma clang optimize off
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("O0")
#endif
static inline uint8_t ucp_class(const BpeTables *t, uint32_t cp) {
    if (cp < 65536u) {
        uint8_t pi = t->bmp_table[cp >> 8];
        uint32_t lo = cp & 0xFFu;
        uint8_t bv = t->bmp_table[256u + ((uint32_t)pi << 7) + (lo >> 1)];
        return (bv >> ((lo & 1u) << 2)) & 0xFu;
    }
    uint32_t lo = 0, hi = t->n_astral_runs;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (cp > t->astral_runs[mid].end) lo = mid + 1;
        else if (cp < t->astral_runs[mid].start) hi = mid;
        else return (uint8_t)t->astral_runs[mid].cls;
    }
    return 7u;
}

static inline int next_cp_cls(const BpeTables *t, const uint8_t *s, size_t pos, size_t n, uint32_t *cp_out, size_t *clen_out, uint8_t *cls_out) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80) {
        *cp_out = b0; *clen_out = 1;
        *cls_out = t->ascii_class[b0];
        return 0;
    }
    if (utf8_decode_cp(s, pos, n, cp_out, clen_out) != 0) return -1;
    *cls_out = ucp_class(t, *cp_out);
    return 0;
}

static __attribute__((noinline)) size_t match_contraction_utf8(const uint8_t *s, size_t p, size_t n) {
    if (p + 1 >= n || s[p] != '\'') return 0;
    uint8_t b1 = s[p + 1];
    if (b1 < 0x80) {
        uint8_t c1 = b1 | 0x20;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (p + 2 < n && s[p + 2] < 0x80) {
            uint8_t c2 = s[p + 2] | 0x20;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        return 0;
    }
    if (p + 2 < n && b1 == 0xC5 && s[p + 2] == 0xBF) return 3;
    return 0;
}

static inline __attribute__((always_inline)) int is_prefix_ok(uint8_t c) { return c == 1 || c == 5 || c == 7; }
static inline int is_A(uint8_t c)         { return c == 2 || c == 4 || c == 5; }
static inline int is_B(uint8_t c)         { return c == 3 || c == 4 || c == 5; }
static inline __attribute__((always_inline)) int is_L(uint8_t c)         { return c >= 2 && c <= 4; }
static inline int is_non_ws_ln(uint8_t c) { return c == 5 || c == 7; }

static size_t match_Astar_Bplus(const BpeTables *t, const uint8_t *s, size_t start, size_t n, int *err_out) {
    size_t q = start, last_b_end = 0;
    uint32_t cp = 0; size_t clen = 0; uint8_t cls = 0;
    while (q < n) {
        if (next_cp_cls(t, s, q, n, &cp, &clen, &cls) != 0) { *err_out = 1; return 0; }
        if (cls == 2) q += clen;
        else if (cls == 4 || cls == 5) { q += clen; last_b_end = q; }
        else break;
    }
    if (q < n && cls == 3) {
        q += clen;
        while (q < n) {
            if (next_cp_cls(t, s, q, n, &cp, &clen, &cls) != 0) { *err_out = 1; return 0; }
            if (!is_B(cls)) break;
            q += clen;
        }
        return q;
    }
    return last_b_end;
}

static size_t next_pretoken_utf8(const BpeTables *t, const uint8_t *s, size_t i, size_t n, int *err_out) {
    uint32_t cp0 = 0; size_t cl0 = 0; uint8_t c0 = 0;
    if (next_cp_cls(t, s, i, n, &cp0, &cl0, &c0) != 0) { *err_out = 1; return i; }

    if (t->pat_kind == 1) {
        if (is_prefix_ok(c0) && i + cl0 < n) {
            size_t e1 = match_Astar_Bplus(t, s, i + cl0, n, err_out);
            if (*err_out) return i;
            if (e1 > 0) return e1 + match_contraction_utf8(s, e1, n);
        }
        size_t e0 = match_Astar_Bplus(t, s, i, n, err_out);
        if (*err_out) return i;
        if (e0 > 0) return e0 + match_contraction_utf8(s, e0, n);

        uint32_t cp = 0; size_t cl = 0; uint8_t cls = 0;
        if (is_prefix_ok(c0) && i + cl0 < n) {
            if (next_cp_cls(t, s, i + cl0, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; }
            if (is_A(cls)) {
                size_t q = i + cl0 + cl;
                while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_A(cls)) break; q += cl; }
                while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_B(cls)) break; q += cl; }
                return q + match_contraction_utf8(s, q, n);
            }
        }
        if (is_A(c0)) {
            size_t q = i + cl0;
            while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_A(cls)) break; q += cl; }
            while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_B(cls)) break; q += cl; }
            return q + match_contraction_utf8(s, q, n);
        }
    } else {
        size_t clen_c = match_contraction_utf8(s, i, n);
        if (clen_c > 0) return i + clen_c;
        uint32_t cp = 0; size_t cl = 0; uint8_t cls = 0;
        if (is_prefix_ok(c0) && i + cl0 < n) {
            if (next_cp_cls(t, s, i + cl0, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; }
            if (is_L(cls)) {
                size_t q = i + cl0 + cl;
                while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_L(cls)) break; q += cl; }
                return q;
            }
        }
        if (is_L(c0)) {
            size_t q = i + cl0;
            while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_L(cls)) break; q += cl; }
            return q;
        }
    }

    if (c0 == 6) {
        size_t q = i + cl0;
        if (t->pat_kind != 3) {
            uint32_t cp = 0; size_t cl = 0; uint8_t cls = 0;
            for (int k = 1; k < 3 && q < n; k++) {
                if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; }
                if (cls != 6) break;
                q += cl;
            }
        }
        return q;
    }

    {
        uint32_t cp = 0; size_t cl = 0; uint8_t cls = 0;
        if (cp0 == ' ' && i + 1 < n) {
            if (next_cp_cls(t, s, i + 1, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; }
            if (is_non_ws_ln(cls)) {
                size_t q = i + 1 + cl;
                while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_non_ws_ln(cls)) break; q += cl; }
                if (t->pat_kind == 1) while (q < n && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                else while (q < n && (s[q] == '\r' || s[q] == '\n')) q++;
                return q;
            }
        }
        if (is_non_ws_ln(c0)) {
            size_t q = i + cl0;
            while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_non_ws_ln(cls)) break; q += cl; }
            if (t->pat_kind == 1) while (q < n && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
            else while (q < n && (s[q] == '\r' || s[q] == '\n')) q++;
            return q;
        }
    }

    {
        size_t q = i + cl0, prev_q = i, last_crlf_end = (c0 == 0) ? q : 0;
        uint32_t cp = 0; size_t cl = 0; uint8_t cls = 0;
        while (q < n) {
            if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; }
            if (cls != 0 && cls != 1) break;
            prev_q = q; q += cl;
            if (cls == 0) last_crlf_end = q;
        }
        if (last_crlf_end > 0) return last_crlf_end;
        if (q == n) return q;
        return (prev_q > i) ? prev_q : q;
    }
}

#if defined(__clang__)
#pragma clang optimize on
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
typedef struct { size_t end; uint32_t stops; } LowerScan;

static inline size_t skip_lowercase(const uint8_t *s, size_t p, size_t n, LowerScan *scan) {
#if defined(__AVX2__)
    /* A mask covers several short words. Reuse the suffix while scanning this span in order. */
    if (p < scan->end && scan->end - p <= 32) {
        uint32_t stops = scan->stops >> (32 - (scan->end - p));
        if (stops) return p + __builtin_ctz(stops);
        p = scan->end;
    }
    while (n - p >= 32) {
        typedef unsigned char Bytes __attribute__((vector_size(32)));
        typedef char Mask __attribute__((vector_size(32)));
        Bytes bytes;
        memcpy(&bytes, s + p, sizeof(bytes));
        scan->end = p + 32;
        scan->stops = (uint32_t)__builtin_ia32_pmovmskb256((Mask)((bytes - 'a') > 25));
        if (scan->stops) return p + __builtin_ctz(scan->stops);
        p += 32;
    }
#else
    (void)scan;
#endif
    if (n - p >= 8) {
        /* Mask off bit 7 before adding so no lane can carry into the next byte.
           Bit 7 marks bytes outside [a,z], including every non-ASCII byte. */
        uint64_t word = read_le64(s + p);
        uint64_t low = word & 0x7f7f7f7f7f7f7f7fULL;
        uint64_t stop = (word | ~(low + 0x1f1f1f1f1f1f1f1fULL) | (low + 0x0505050505050505ULL))
                        & 0x8080808080808080ULL;
        if (stop) return p + __builtin_ctzll(stop) / 8;
        p += 8;
    }
    while (p < n && (uint8_t)(s[p] - 'a') < 26u) p++;
    return p;
}

static inline size_t word_end(const uint8_t *s, size_t end, size_t n) {
    if (end < n && s[end] == '\'') return end + match_contraction_utf8(s, end, n);
    return end;
}

static inline size_t next_pretoken(
    const BpeTables *t, const uint8_t *s, size_t i, size_t n, LowerScan *scan, int *err
) {
    uint8_t fb = s[i];
    if (fb < 128 && t->pat_kind == 1) {
        size_t p = i;
        if (fb == ' ' && i + 1 < n && (uint8_t)(s[i + 1] - 'a') < 26u) {
            p += 2;
        } else {
            uint8_t cls = t->ascii_class[fb];
            if (is_prefix_ok(cls)) {
                if (i + 1 == n) return n;
                uint8_t next = s[i + 1];
                if (next < 128) {
                    uint8_t c = t->ascii_class[next];
                    if (is_L(c)) p++;
                    else if (c == 6 || (cls == 7 && c == 1)) return i + 1;
                    else if (c == 7 && (cls == 7 || fb == ' ')) {
                        size_t q = i + 2;
                        while (q < n && s[q] < 128 && t->ascii_class[s[q]] == 7) q++;
                        if (q == n || s[q] < 128) {
                            while (q < n && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                            return q;
                        }
                    }
                }
            } else if (cls == 6) {
                p++;
                while (p < n && p - i < 3 && (uint8_t)(s[p] - '0') < 10u) p++;
                if (p == n || p - i == 3 || s[p] < 128) return p;
            }
            if (cls == 6 || (p == i && !is_L(cls))) return next_pretoken_utf8(t, s, i, n, err);
            while (p < n && (uint8_t)(s[p] - 'A') < 26u) p++;
        }
        p = skip_lowercase(s, p, n, scan);
        /* A following Unicode letter or mark can extend either case run. */
        if (p == n || s[p] < 128) return word_end(s, p, n);
    }
    return next_pretoken_utf8(t, s, i, n, err);
}

static int encode_piece_miss(
    const BpeTables *t, const uint8_t *p, size_t len, uint64_t h, int32_t *out_ids, size_t max_out
) {
    if (t->ignore_merges) {
        int32_t vid = vocab_lookup(t, p, len, h);
        if (vid >= 0) {
            if (max_out > 0) out_ids[0] = vid;
            return 1;
        }
    }
    int32_t sw[256];
    int32_t *word = (len <= 256) ? sw : (int32_t *)malloc(len * sizeof(int32_t));
    if (!word) return -1;
    for (size_t i = 0; i < len; i++) word[i] = t->byte_ids[p[i]];
    int n = bpe_merge_syms(t, word, (int)len, p, out_ids, max_out);
    if (len > 256) free(word);
    return n;
}

static int encode_span_mode(
    const BpeTables *t, ThreadCache *tc, const uint8_t *s, size_t span_start, size_t span_end,
    uint64_t tok_limit, uint64_t *doc_toks_io, int32_t **out_buf_io, uint64_t *out_cap_io, uint64_t *out_cur_io
) {
    /* At most one id per byte, plus one spare for the last cache hit. */
    uint64_t left = tok_limit - *doc_toks_io;
    uint64_t bytes = span_end - span_start;
    if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + (bytes < left ? bytes : left) + 1) != 0) return -1;
    int32_t *dest = *out_buf_io + *out_cur_io;
    LowerScan scan = {0};
    size_t written = 0;
    for (size_t pos = span_start; pos < span_end && written < left;) {
        int err = 0;
        size_t next = next_pretoken(t, s, pos, span_end, &scan, &err);
        if (err || next <= pos) return 1;
        size_t len = next - pos, room = left - written;
        if (len == 1) {
            dest[written++] = t->byte_ids[s[pos]];
        } else {
            int k = encode_piece(t, tc, s + pos, len, span_end - pos, dest + written, room);
            if (k < 0) return -1;
            written += (size_t)k < room ? (size_t)k : room;
        }
        pos = next;
    }
    *out_cur_io += written;
    *doc_toks_io += written;
    return 0;
}
"""
    + _C_ENCODE_DRIVER_TAIL
)

# ---------------------------------------------------------------------------
# Gemma U+2581 encoder
# ---------------------------------------------------------------------------

_C_ENCODE_GEMMA_SRC = (
    _C_ENCODE_SHARED
    + r"""
static inline int cp_can_pre_u2581(const BpeTables *t, uint32_t cp) {
    if (cp < 65536) return (t->bmp_can_pre_u2581[cp >> 3] >> (cp & 7)) & 1;
    return t->nonbmp_can_pre_u2581;
}

static int encode_piece_miss(
    const BpeTables *t, const uint8_t *p, size_t len, uint64_t h, int32_t *out_ids, size_t max_out
) {
    (void)h;
    int32_t ss[256];
    int32_t *syms = (len <= 256) ? ss : (int32_t *)malloc(len * sizeof(int32_t));
    if (!syms) return -1;
    int n_syms = 0, all_ascii = 1; size_t i = 0;
    while (i < len) {
        uint8_t b = p[i];
        if (b < 0x80) {
            int32_t sid = t->ascii_sym[b];
            syms[n_syms++] = (sid >= 0) ? sid : t->byte_ids[b];
            i++;
        } else {
            all_ascii = 0;
            uint32_t cp = 0; size_t clen = 0;
            if (utf8_decode_cp(p, i, len, &cp, &clen) != 0) { if (len > 256) free(syms); return -4; }
            int32_t vid = vocab_lookup(t, p + i, clen, fast_hash(p + i, clen));
            if (vid >= 0) syms[n_syms++] = vid;
            else for (size_t k = 0; k < clen; k++) syms[n_syms++] = t->byte_ids[p[i + k]];
            i += clen;
        }
    }
    int out_n = bpe_merge_syms(t, syms, n_syms, all_ascii ? p : NULL, out_ids, max_out);
    if (len > 256) free(syms);
    return out_n;
}

static int encode_span_mode(
    const BpeTables *t, ThreadCache *tc, const uint8_t *s, size_t span_start, size_t span_end,
    uint64_t tok_limit, uint64_t *doc_toks_io, int32_t **out_buf_io, uint64_t *out_cap_io, uint64_t *out_cur_io
) {
    size_t pos = span_start;
    while (pos < span_end && *doc_toks_io < tok_limit) {
        uint32_t prev_cp = 0; size_t clen0 = 0;
        if (s[pos] < 0x80) {
            uint8_t b0 = s[pos];
            if (b0 != ' ' && t->ascii_sym[b0] < 0 && !t->has_bf_merge) {
                if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + 1) != 0) return -1;
                (*out_buf_io)[(*out_cur_io)++] = t->byte_ids[b0];
                (*doc_toks_io)++; pos++; continue;
            }
            prev_cp = b0; clen0 = 1;
        } else {
            if (utf8_decode_cp(s, pos, span_end, &prev_cp, &clen0) != 0) return 1;
            if (!t->has_bf_merge && vocab_lookup(t, s + pos, clen0, fast_hash(s + pos, clen0)) < 0) {
                size_t take = clen0 < (tok_limit - *doc_toks_io) ? clen0 : (size_t)(tok_limit - *doc_toks_io);
                if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + take) != 0) return -1;
                for (size_t k = 0; k < take; k++) (*out_buf_io)[(*out_cur_io)++] = t->byte_ids[s[pos + k]];
                *doc_toks_io += take; pos += clen0; continue;
            }
        }
        size_t p = pos + clen0;
        int prev_is_space = (prev_cp == ' ');
        while (p < span_end) {
            uint8_t b = s[p];
            if (b < 0x80) {
                if (b == ' ') {
                    if (!prev_is_space && !cp_can_pre_u2581(t, prev_cp)) break;
                    prev_cp = ' '; prev_is_space = 1; p++;
                } else {
                    if (t->ascii_sym[b] < 0 && !t->has_bf_merge) break;
                    if (prev_cp < 0x80 && !prev_is_space && !t->can_join_ascii[prev_cp][b]) break;
                    prev_cp = b; prev_is_space = 0; p++;
                }
            } else {
                uint32_t cp = 0; size_t clen = 0;
                if (utf8_decode_cp(s, p, span_end, &cp, &clen) != 0) return 1;
                if (!t->has_bf_merge && vocab_lookup(t, s + p, clen, fast_hash(s + p, clen)) < 0) break;
                prev_cp = cp; prev_is_space = 0; p += clen;
            }
        }
        size_t piece_len = p - pos;
        size_t max_emit = (size_t)(tok_limit - *doc_toks_io);
        if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + piece_len + 2) != 0) return -1;
        int k = encode_piece(t, tc, s + pos, piece_len, span_end - pos, (*out_buf_io) + *out_cur_io, max_emit);
        if (k < 0) return (k == -4) ? 1 : -1;
        size_t added = (size_t)k < max_emit ? (size_t)k : max_emit;
        *out_cur_io += added; *doc_toks_io += added; pos = p;
    }
    return 0;
}
"""
    + _C_ENCODE_DRIVER_TAIL
)

# ---------------------------------------------------------------------------
# Parallel packer
# ---------------------------------------------------------------------------

_C_PACK_BODY = r"""
#if defined(__clang__)
#pragma clang optimize off
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("O0")
#endif
typedef struct { const int32_t *tokens; const uint32_t *doc_lens; uint32_t n_docs; } TokShardIn;
typedef struct { const int32_t *ptr; uint32_t len; } ValidDocRef;
typedef struct {
    const ValidDocRef *vdocs; uint32_t n_valid; uint32_t batch_rows;
    uint32_t b0; uint32_t b1; uint32_t seq_length; int strategy; int offsets_is_64;
    int32_t *out_tokens; uint64_t n_tokens; void *out_roff; uint64_t roff_bytes;
    int32_t *out_slen; uint64_t n_frags; void *out_soff; uint64_t soff_bytes;
    uint32_t n_bins; int rc;
} PackJob;
typedef struct {
    uint64_t tokens_ptr; uint64_t n_tokens; uint64_t roff_ptr; uint64_t roff_bytes;
    uint64_t slen_ptr; uint64_t n_frags; uint64_t soff_ptr; uint64_t soff_bytes; uint32_t n_bins;
} PackShardOut;

static inline void write_off(void *arr, int is_64, uint32_t idx, int64_t val) {
    if (is_64) ((int64_t *)arr)[idx] = val;
    else       ((int32_t *)arr)[idx] = (int32_t)val;
}

static void *pack_worker(void *arg) {
    PackJob *j = (PackJob *)arg;
    uint32_t d_start = j->b0 * j->batch_rows, d_end = j->b1 * j->batch_rows;
    if (d_end > j->n_valid) d_end = j->n_valid;
    if (d_start >= d_end) { j->rc = 0; return NULL; }

    uint64_t max_toks = 0, max_frags = 0;
    uint32_t seq_len = j->seq_length;
    for (uint32_t d = d_start; d < d_end; d++) {
        uint32_t L = j->vdocs[d].len;
        if (j->strategy == 0) { if (L > seq_len) L = seq_len; max_toks += L; max_frags += 1; }
        else if (j->strategy == 1) { max_toks += L; max_frags += (L + seq_len - 1u) / seq_len; }
        else { max_toks += L; max_frags += (L / seq_len) + 2u; }
    }
    uint64_t max_bins = max_frags + (j->b1 - j->b0) + 16u;
    size_t off_elem = j->offsets_is_64 ? sizeof(int64_t) : sizeof(int32_t);
    int32_t *out_tok = (int32_t *)malloc((size_t)(max_toks + 16u) * sizeof(int32_t));
    void *out_roff = malloc((size_t)(max_bins + 1u) * off_elem);
    int32_t *out_slen = (int32_t *)malloc((size_t)(max_frags + 16u) * sizeof(int32_t));
    void *out_soff = malloc((size_t)(max_bins + 1u) * off_elem);
    if (!out_tok || !out_roff || !out_slen || !out_soff) {
        free(out_tok); free(out_roff); free(out_slen); free(out_soff); j->rc = -1; return NULL;
    }
    write_off(out_roff, j->offsets_is_64, 0, 0);
    write_off(out_soff, j->offsets_is_64, 0, 0);
    uint64_t tok_pos = 0, frag_pos = 0; uint32_t bin_pos = 0;

    if (j->strategy == 2) {
        for (uint32_t b = j->b0; b < j->b1; b++) {
            uint32_t bd0 = b * j->batch_rows, bd1 = bd0 + j->batch_rows;
            if (bd1 > j->n_valid) bd1 = j->n_valid;
            uint64_t batch_cur = 0;
            for (uint32_t d = bd0; d < bd1; d++) {
                uint32_t L = j->vdocs[d].len; if (L == 0) continue;
                memcpy(out_tok + tok_pos, j->vdocs[d].ptr, (size_t)L * sizeof(int32_t));
                uint32_t rem = L;
                while (rem > 0) {
                    uint32_t space = seq_len - (uint32_t)(batch_cur % seq_len);
                    uint32_t piece = rem < space ? rem : space;
                    out_slen[frag_pos++] = (int32_t)piece;
                    batch_cur += piece; tok_pos += piece; rem -= piece;
                    if (batch_cur % seq_len == 0) {
                        bin_pos++;
                        write_off(out_roff, j->offsets_is_64, bin_pos, (int64_t)tok_pos);
                        write_off(out_soff, j->offsets_is_64, bin_pos, (int64_t)frag_pos);
                    }
                }
            }
            if (batch_cur % seq_len != 0) {
                bin_pos++;
                write_off(out_roff, j->offsets_is_64, bin_pos, (int64_t)tok_pos);
                write_off(out_soff, j->offsets_is_64, bin_pos, (int64_t)frag_pos);
            }
        }
    } else {
        uint32_t tree_size = 1; while (tree_size < seq_len) tree_size <<= 1;
        uint32_t *tree = (uint32_t *)malloc(2u * tree_size * sizeof(uint32_t));
        uint32_t *counts = (uint32_t *)malloc((seq_len + 2u) * sizeof(uint32_t));
        int32_t *q_head = (int32_t *)malloc(seq_len * sizeof(int32_t));
        int32_t *q_tail = (int32_t *)malloc(seq_len * sizeof(int32_t));
        uint32_t fcap = j->batch_rows + 256u;
        const int32_t **frag_ptr = (const int32_t **)malloc(fcap * sizeof(const int32_t *));
        uint32_t *frag_len = (uint32_t *)malloc(fcap * sizeof(uint32_t));
        uint32_t *sorted_idx = (uint32_t *)malloc(fcap * sizeof(uint32_t));
        int32_t *bin_next_q = (int32_t *)malloc(fcap * sizeof(int32_t));
        int32_t *bin_first = (int32_t *)malloc(fcap * sizeof(int32_t));
        int32_t *bin_last = (int32_t *)malloc(fcap * sizeof(int32_t));
        int32_t *item_next = (int32_t *)malloc(fcap * sizeof(int32_t));
        if (!tree || !counts || !q_head || !q_tail || !frag_ptr || !frag_len || !sorted_idx ||
            !bin_next_q || !bin_first || !bin_last || !item_next) {
            free(tree); free(counts); free(q_head); free(q_tail);
            free(frag_ptr); free(frag_len); free(sorted_idx);
            free(bin_next_q); free(bin_first); free(bin_last); free(item_next);
            free(out_tok); free(out_roff); free(out_slen); free(out_soff); j->rc = -2; return NULL;
        }
        int split_ov = (j->strategy == 1);
        for (uint32_t b = j->b0; b < j->b1; b++) {
            uint32_t bd0 = b * j->batch_rows, bd1 = bd0 + j->batch_rows;
            if (bd1 > j->n_valid) bd1 = j->n_valid;
            uint32_t need_f = bd1 - bd0;
            if (split_ov) { need_f = 0; for (uint32_t d = bd0; d < bd1; d++) need_f += (j->vdocs[d].len + seq_len - 1u) / seq_len; }
            if (need_f > fcap) {
                fcap = need_f + 256u;
                free(frag_ptr); free(frag_len); free(sorted_idx);
                free(bin_next_q); free(bin_first); free(bin_last); free(item_next);
                frag_ptr = (const int32_t **)malloc(fcap * sizeof(const int32_t *));
                frag_len = (uint32_t *)malloc(fcap * sizeof(uint32_t));
                sorted_idx = (uint32_t *)malloc(fcap * sizeof(uint32_t));
                bin_next_q = (int32_t *)malloc(fcap * sizeof(int32_t));
                bin_first = (int32_t *)malloc(fcap * sizeof(int32_t));
                bin_last = (int32_t *)malloc(fcap * sizeof(int32_t));
                item_next = (int32_t *)malloc(fcap * sizeof(int32_t));
                if (!frag_ptr || !frag_len || !sorted_idx || !bin_next_q || !bin_first || !bin_last || !item_next) { j->rc = -3; break; }
            }
            uint32_t n_frags = 0;
            for (uint32_t d = bd0; d < bd1; d++) {
                const int32_t *ptr = j->vdocs[d].ptr; uint32_t L = j->vdocs[d].len;
                if (L == 0) continue;
                if (!split_ov) {
                    if (L > seq_len) L = seq_len;
                    frag_ptr[n_frags] = ptr; frag_len[n_frags++] = L;
                } else {
                    while (L > seq_len) { frag_ptr[n_frags] = ptr; frag_len[n_frags++] = seq_len; ptr += seq_len; L -= seq_len; }
                    if (L > 0) { frag_ptr[n_frags] = ptr; frag_len[n_frags++] = L; }
                }
            }
            if (n_frags == 0) continue;
            memset(counts, 0, (seq_len + 2u) * sizeof(uint32_t));
            for (uint32_t i = 0; i < n_frags; i++) counts[frag_len[i]]++;
            uint32_t pos = 0;
            for (uint32_t len = seq_len; len >= 1; len--) { uint32_t c = counts[len]; counts[len] = pos; pos += c; }
            for (uint32_t i = 0; i < n_frags; i++) sorted_idx[counts[frag_len[i]]++] = i;
            memset(tree, 0, 2u * tree_size * sizeof(uint32_t));
            {
                uint32_t ti = tree_size + seq_len - 1u; tree[ti] = seq_len;
                while (ti > 1u) { ti >>= 1; uint32_t l = tree[ti << 1], r = tree[(ti << 1) + 1u]; tree[ti] = l >= r ? l : r; }
            }
            memset(q_head, -1, seq_len * sizeof(int32_t));
            memset(q_tail, -1, seq_len * sizeof(int32_t));
            uint32_t n_bins = 0;
            for (uint32_t s_ord = 0; s_ord < n_frags; s_ord++) {
                uint32_t idx = sorted_idx[s_ord], length = frag_len[idx], ti = 1u;
                while (ti < tree_size) ti = (tree[ti << 1] >= length) ? (ti << 1) : ((ti << 1) + 1u);
                uint32_t space = tree[ti]; int32_t bn;
                if (space < seq_len) {
                    bn = q_head[space]; q_head[space] = bin_next_q[bn];
                    if (q_head[space] == -1) {
                        q_tail[space] = -1; uint32_t ri = tree_size + space - 1u; tree[ri] = 0;
                        while (ri > 1u) { ri >>= 1; uint32_t l = tree[ri << 1], r = tree[(ri << 1) + 1u]; tree[ri] = l >= r ? l : r; }
                    }
                } else { bn = (int32_t)(n_bins++); bin_first[bn] = -1; bin_last[bn] = -1; }
                item_next[idx] = -1;
                if (bin_last[bn] == -1) bin_first[bn] = (int32_t)idx; else item_next[bin_last[bn]] = (int32_t)idx;
                bin_last[bn] = (int32_t)idx;
                uint32_t new_space = space - length;
                if (new_space > 0) {
                    bin_next_q[bn] = -1;
                    if (q_tail[new_space] == -1) {
                        q_head[new_space] = bn; q_tail[new_space] = bn;
                        uint32_t ai = tree_size + new_space - 1u; tree[ai] = new_space;
                        while (ai > 1u) { ai >>= 1; uint32_t l = tree[ai << 1], r = tree[(ai << 1) + 1u]; tree[ai] = l >= r ? l : r; }
                    } else { bin_next_q[q_tail[new_space]] = bn; q_tail[new_space] = bn; }
                }
            }
            for (uint32_t bn = 0; bn < n_bins; bn++) {
                int32_t cur = bin_first[bn];
                while (cur != -1) {
                    uint32_t fl = frag_len[cur];
                    memcpy(out_tok + tok_pos, frag_ptr[cur], (size_t)fl * sizeof(int32_t));
                    tok_pos += fl; out_slen[frag_pos++] = (int32_t)fl; cur = item_next[cur];
                }
                bin_pos++;
                write_off(out_roff, j->offsets_is_64, bin_pos, (int64_t)tok_pos);
                write_off(out_soff, j->offsets_is_64, bin_pos, (int64_t)frag_pos);
            }
        }
        free(tree); free(counts); free(q_head); free(q_tail);
        free(frag_ptr); free(frag_len); free(sorted_idx);
        free(bin_next_q); free(bin_first); free(bin_last); free(item_next);
        if (j->rc != 0) { free(out_tok); free(out_roff); free(out_slen); free(out_soff); return NULL; }
    }
    j->out_tokens = out_tok; j->n_tokens = tok_pos;
    j->out_roff = out_roff; j->roff_bytes = (uint64_t)(bin_pos + 1u) * off_elem;
    j->out_slen = out_slen; j->n_frags = frag_pos;
    j->out_soff = out_soff; j->soff_bytes = (uint64_t)(bin_pos + 1u) * off_elem;
    j->n_bins = bin_pos; j->rc = 0;
    return NULL;
}

int pack_shards_parallel(
    const TokShardIn *shards, uint32_t n_in_shards, uint32_t batch_rows,
    uint32_t seq_length, int strategy, int offsets_is_64, uint32_t num_threads,
    PackShardOut *out_shards, uint32_t *out_n_shards
) {
    uint32_t total_valid = 0;
    for (uint32_t s = 0; s < n_in_shards; s++)
        for (uint32_t i = 0; i < shards[s].n_docs; i++) if (shards[s].doc_lens[i] > 0) total_valid++;
    if (total_valid == 0) { *out_n_shards = 0; return 0; }
    ValidDocRef *vdocs = (ValidDocRef *)malloc((size_t)total_valid * sizeof(ValidDocRef));
    if (!vdocs) return -1;
    uint32_t vi = 0;
    for (uint32_t s = 0; s < n_in_shards; s++) {
        uint64_t off = 0; const int32_t *tbase = shards[s].tokens; const uint32_t *dl = shards[s].doc_lens;
        for (uint32_t i = 0; i < shards[s].n_docs; i++) {
            uint32_t L = dl[i]; if (L > 0) { vdocs[vi++] = (ValidDocRef){ tbase + off, L }; off += L; }
        }
    }
    uint32_t num_batches = (total_valid + batch_rows - 1u) / batch_rows;
    if (num_threads == 0) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    uint32_t eff_p = num_threads < num_batches ? num_threads : num_batches;
    if (num_batches < 2) eff_p = 1;

    PackJob jobs[64]; pthread_t tids[64];
    for (uint32_t p = 0; p < eff_p; p++) {
        memset(&jobs[p], 0, sizeof(PackJob));
        jobs[p].vdocs = vdocs; jobs[p].n_valid = total_valid; jobs[p].batch_rows = batch_rows;
        jobs[p].b0 = (num_batches * p) / eff_p; jobs[p].b1 = (num_batches * (p + 1u)) / eff_p;
        jobs[p].seq_length = seq_length; jobs[p].strategy = strategy; jobs[p].offsets_is_64 = offsets_is_64;
    }
    uint32_t started = 1;
    for (; started < eff_p; started++) {
        if (pthread_create(&tids[started], NULL, pack_worker, &jobs[started]) != 0) break;
    }
    if (started == eff_p) pack_worker(&jobs[0]);
    else jobs[0].rc = -2;
    for (uint32_t k = 1; k < started; k++) pthread_join(tids[k], NULL);
    free(vdocs);
    for (uint32_t p = 0; p < eff_p; p++) {
        if (jobs[p].rc != 0) {
            int rc = jobs[p].rc;
            for (uint32_t k = 0; k < eff_p; k++) { free(jobs[k].out_tokens); free(jobs[k].out_roff); free(jobs[k].out_slen); free(jobs[k].out_soff); }
            return rc;
        }
    }
    for (uint32_t p = 0; p < eff_p; p++) {
        out_shards[p] = (PackShardOut){
            (uint64_t)(uintptr_t)jobs[p].out_tokens, jobs[p].n_tokens,
            (uint64_t)(uintptr_t)jobs[p].out_roff, jobs[p].roff_bytes,
            (uint64_t)(uintptr_t)jobs[p].out_slen, jobs[p].n_frags,
            (uint64_t)(uintptr_t)jobs[p].out_soff, jobs[p].soff_bytes, jobs[p].n_bins
        };
    }
    *out_n_shards = eff_p;
    return 0;
}

#if defined(__clang__)
#pragma clang optimize on
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

"""


_C_COLD_SRC = _C_SCAN_SRC + PARQUET_SOURCE
_C_FREE = "void native_free(void *p) { free(p); }\n"
_C_TABLES = _C_FREE + _C_WHITESPACE + _C_BUILD_SRC


class _ChunkDescStruct(ctypes.Structure):
    _fields_ = [
        ("off32", ctypes.c_void_p),
        ("off64", ctypes.c_void_p),
        ("str_bytes", ctypes.c_void_p),
        ("valid_bitmap", ctypes.c_void_p),
        ("bit_offset", ctypes.c_int64),
        ("n_docs", ctypes.c_uint32),
        ("global_doc_start", ctypes.c_uint32),
    ]


class _FallbackDocStruct(ctypes.Structure):
    _fields_ = [
        ("global_doc", ctypes.c_uint32),
        ("chunk_idx", ctypes.c_uint32),
        ("rel_doc", ctypes.c_uint32),
    ]


class _EncodeShardOutStruct(ctypes.Structure):
    _fields_ = [
        ("tokens_ptr", ctypes.c_uint64),
        ("n_tokens", ctypes.c_uint64),
        ("doc_lens_ptr", ctypes.c_uint64),
        ("n_docs", ctypes.c_uint32),
        ("n_valid_docs", ctypes.c_uint32),
        ("g_start", ctypes.c_uint32),
        ("n_fallbacks", ctypes.c_uint32),
        ("fallbacks_ptr", ctypes.c_uint64),
    ]


class _TokShardInStruct(ctypes.Structure):
    _fields_ = [
        ("tokens", ctypes.c_void_p),
        ("doc_lens", ctypes.c_void_p),
        ("n_docs", ctypes.c_uint32),
    ]


class _PackShardOutStruct(ctypes.Structure):
    _fields_ = [
        ("tokens_ptr", ctypes.c_uint64),
        ("n_tokens", ctypes.c_uint64),
        ("roff_ptr", ctypes.c_uint64),
        ("roff_bytes", ctypes.c_uint64),
        ("slen_ptr", ctypes.c_uint64),
        ("n_frags", ctypes.c_uint64),
        ("soff_ptr", ctypes.c_uint64),
        ("soff_bytes", ctypes.c_uint64),
        ("n_bins", ctypes.c_uint32),
    ]


class _NativeBakeRuntime:
    """Own the two in-flight libraries and process-local BPE tables."""

    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        self.cold_lock = threading.Lock()
        self.cold_error: BaseException | None = None
        self.sub_libs: dict[str, ctypes.CDLL] = {}
        self.sub_pending: dict[str, tuple[subprocess.Popen[bytes], Path]] = {}
        self.include_pack: bool = False
        self.prebuild: threading.Thread | None = None
        self.prebuild_error: BaseException | None = None
        self.prebuilt: tuple[bytes | mmap.mmap, tuple[int, int] | None] | None = None
        self.bpe_tables: dict[bytes, tuple[int, int, int, bytes]] = {}
        atexit.register(self._cleanup_tables)

    @property
    def pending_cc(self) -> tuple[subprocess.Popen[bytes], Path] | None:
        """Return the scanner compiler handle until the first reader joins it."""
        return self.sub_pending.get("json_scan")

    @pending_cc.setter
    def pending_cc(self, pending: tuple[subprocess.Popen[bytes], Path] | None) -> None:
        if pending is None:
            self.sub_pending.pop("json_scan", None)
        else:
            self.sub_pending["json_scan"] = pending

    def _cleanup_tables(self) -> None:
        abort_native_text_bake_compile()
        self.prebuilt = None
        for ptr, mode, _vc, _buf in self.bpe_tables.values():
            if ptr:
                self.sub_libs[_encoder_name(mode)].bpe_free(ptr)
        self.bpe_tables.clear()


_runtime = _NativeBakeRuntime()


def _bind_scan_signatures(lib: ctypes.CDLL) -> None:
    count_p = ctypes.POINTER(ctypes.c_uint32)
    size_p = ctypes.POINTER(ctypes.c_size_t)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    lib.json_locate_and_plan_model.restype = ctypes.c_int
    lib.json_locate_and_plan_model.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        u64_p,
        u64_p,
        size_p,
        size_p,
        count_p,
        count_p,
        u64_p,
        u64_p,
        size_p,
        size_p,
        count_p,
        count_p,
    ]


def _bind_build_signatures(lib: ctypes.CDLL) -> None:
    build_args = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    count_out = ctypes.POINTER(ctypes.c_uint32)
    split_args = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), count_out, ctypes.c_uint32]
    lib.bpe_create_from_json_plan.restype = ctypes.c_void_p
    lib.bpe_create_from_json_plan.argtypes = [*build_args, count_out, *split_args, *split_args]
    lib.bpe_free.restype = None
    lib.bpe_free.argtypes = [ctypes.c_void_p]


def _bind_encode_signatures(lib: ctypes.CDLL) -> None:
    lib.bpe_encode_chunks_parallel.restype = ctypes.c_int
    lib.bpe_encode_chunks_parallel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]


def _bind_buffer_release(lib: ctypes.CDLL) -> None:
    lib.native_free.restype = None
    lib.native_free.argtypes = [ctypes.c_void_p]


def _bind_pack_signatures(lib: ctypes.CDLL) -> None:
    _bind_buffer_release(lib)
    lib.pack_shards_parallel.restype = ctypes.c_int
    lib.pack_shards_parallel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]


def _bind_cold_signatures(lib: ctypes.CDLL) -> None:
    _bind_scan_signatures(lib)
    bind_parquet_signatures(lib)


def _bind_text_signatures(lib: ctypes.CDLL) -> None:
    _bind_build_signatures(lib)
    _bind_encode_signatures(lib)
    if hasattr(lib, "pack_shards_parallel"):
        _bind_pack_signatures(lib)
    else:
        _bind_buffer_release(lib)


def _unit_spec(name: str) -> tuple[str, str, Callable[[ctypes.CDLL], None]]:
    """Use the same source, optimization level and ABI for eager and on-demand loads."""
    match name:
        case "json_scan":
            return _C_COLD_SRC, "-O1", _bind_cold_signatures
        case "bpe_enc_bl":
            return _C_ENCODE_BL_SRC + "#define GEMMA 0\n" + _C_TABLES, _BYTELEVEL_OPT, _bind_text_signatures
        case "bpe_enc_gemma":
            return _C_ENCODE_GEMMA_SRC + "#define GEMMA 1\n" + _C_TABLES, "-O2", _bind_text_signatures
        case "pack":
            return _C_HEADERS + _C_FREE + _C_PACK_BODY, "-O1", _bind_pack_signatures
        case _:
            raise ValueError(f"Unknown native text unit {name!r}")


def _compile_unit(name: str, *, include_pack: bool = False) -> tuple[subprocess.Popen[bytes], Path]:
    source, level, _ = _unit_spec(name)
    if include_pack:
        source += _C_PACK_BODY
    return start_compiler(name, source, level)


def _load_unit(name: str, pending: tuple[subprocess.Popen[bytes], Path]) -> ctypes.CDLL:
    _, level, bind = _unit_spec(name)
    lib = _load_c_lib(finish_compiler(pending, level))
    bind(lib)
    return lib


def _start_sub_unit(name: str, *, include_pack: bool = False) -> None:
    if name not in _runtime.sub_libs and name not in _runtime.sub_pending and has_c_compiler():
        with_pack = bool(include_pack or (_runtime.include_pack and name.startswith("bpe_enc_")))
        _runtime.sub_pending[name] = _compile_unit(name, include_pack=with_pack)


def _start_c_compile() -> tuple[subprocess.Popen[bytes], Path]:
    """Start the scanner and page reader independently of the encoder."""
    return _compile_unit("json_scan")


def _ensure_sub_unit(name: str) -> ctypes.CDLL:
    if name not in _runtime.sub_libs:
        with_pack = bool(_runtime.include_pack and name.startswith("bpe_enc_"))
        pending = _runtime.sub_pending.pop(name, None) or _compile_unit(name, include_pack=with_pack)
        _runtime.sub_libs[name] = _load_unit(name, pending)
    return _runtime.sub_libs[name]


def _encoder_name(mode: int) -> str:
    return "bpe_enc_gemma" if mode == _MODE_GEMMA_U2581 else "bpe_enc_bl"


def start_native_encoder_compile(mode: int, *, include_pack: bool = False) -> None:
    """Compile only the selected tokenizer's encoder."""
    if mode in (_MODE_BYTELEVEL, _MODE_GEMMA_U2581):
        _start_sub_unit(_encoder_name(mode), include_pack=include_pack)


def _prebuild_bpe_tables(config: PreprocessingConfig, tokenizer: LazyLocalFastTokenizer) -> None:
    try:
        raw = tokenizer._raw_json_bytes
        resolved = _resolve_bpe_tables_with_mode(config, tokenizer, raw, num_threads=_PREBUILD_TABLE_THREADS)
        _runtime.prebuilt = (raw, resolved)
    except BaseException as exc:
        _runtime.prebuild_error = exc


def _join_native_prebuild(*, raise_error: bool) -> None:
    thread = _runtime.prebuild
    if thread is None:
        return
    thread.join()
    _runtime.prebuild = None
    error = _runtime.prebuild_error
    _runtime.prebuild_error = None
    if raise_error and error is not None:
        raise error


def _peek_local_encoder_mode(model_name_or_path: str) -> int | None:
    """Cheaply peek the header of a local ``tokenizer.json`` to kick off encoder compilation early."""
    if not model_name_or_path:
        return None
    tok_json = Path(model_name_or_path) / "tokenizer.json"
    if not tok_json.is_file():
        return None
    try:
        with tok_json.open("rb") as fh:
            head = fh.read(65536)
    except OSError:
        return None
    if (b'"\\u2581"' in head or b"\xe2\x96\x81" in head) and b'"MergedWithPrevious"' in head:
        return _MODE_GEMMA_U2581
    if b'"ByteLevel"' in head and b'"Sequence"' in head:
        return _MODE_BYTELEVEL
    return None


def start_native_text_bake_compile(
    config: PreprocessingConfig, tokenizer: Any = None, *, include_pack: bool = False
) -> None:
    """Overlap the selected encoder build and tokenizer scan with input loading."""
    if _runtime.prebuild is not None:
        return  # Only the worker consumes the BPE compiler handles until the join.
    if (
        getattr(config, "is_vlm", False)
        or getattr(config, "mode", None) != "text"
        or getattr(config, "train_on_completions_only", False)
        or (
            getattr(config, "pack_sequences", False)
            and getattr(config, "packing_strategy", None) not in _VALID_STRATEGIES
        )
        or launcher_global_world_size() > 1
    ):
        return
    is_gigatoken = (
        type(tokenizer) is GigatokenTokenizerProxy or getattr(config, "tokenizer_backend", "hf") == "gigatoken"
    )
    if tokenizer is not None and not (is_gigatoken or getattr(tokenizer, "is_fast", False)):
        return
    if not has_c_compiler():
        return
    _runtime.include_pack = bool(include_pack)
    try:
        if not is_gigatoken and tokenizer is None:
            early_mode = _peek_local_encoder_mode(getattr(config, "model_name_or_path", ""))
            if early_mode is not None:
                start_native_encoder_compile(early_mode, include_pack=include_pack)
        if _runtime.lib is None and _runtime.pending_cc is None:
            _runtime.pending_cc = _start_c_compile()
        set_parquet_loader(_ensure_native_lib)
        if isinstance(tokenizer, LazyLocalFastTokenizer):
            _runtime.prebuilt = None
            thread = threading.Thread(target=_prebuild_bpe_tables, args=(config, tokenizer), daemon=False)
            thread.start()
            _runtime.prebuild = thread
    except BaseException:
        abort_native_text_bake_compile()
        raise


def abort_native_text_bake_compile() -> None:
    """Join the table builder and drain all compiler drivers before returning."""
    _join_native_prebuild(raise_error=False)
    _runtime.include_pack = False
    set_parquet_loader(None)
    _runtime.cold_error = None
    abort_pending_compiles()
    while _runtime.sub_pending:
        _, pending = _runtime.sub_pending.popitem()
        reap_compiler(pending)


@contextlib.contextmanager
def native_text_bake_scope():
    """Join native workers on completion, including errors during input validation and staging."""
    try:
        yield
    finally:
        abort_native_text_bake_compile()


def _ensure_native_lib() -> ctypes.CDLL:
    """Share the cold library between the input loader and the parallel table builder."""
    with _runtime.cold_lock:
        if _runtime.cold_error is not None:
            raise _runtime.cold_error
        if _runtime.lib is None:
            pending = _runtime.pending_cc
            _runtime.pending_cc = None
            try:
                _runtime.lib = _load_unit("json_scan", pending or _start_c_compile())
            except BaseException as exc:
                # Only an eager compile has a second waiter. A standalone call can retry.
                if pending is not None:
                    _runtime.cold_error = exc
                raise
        return _runtime.lib


def _ensure_encoder_lib(mode: int) -> ctypes.CDLL:
    return _ensure_sub_unit(_encoder_name(mode))


def _untruncated_backend_tokenizer(tokenizer: PreTrainedTokenizer) -> Tokenizer:
    bt = tokenizer.backend_tokenizer
    if bt.truncation is not None or bt.padding is not None:
        bt = Tokenizer.from_str(bt.to_str())
        bt.no_truncation()
        bt.no_padding()
    return bt


def _extract_native_spec(header: dict[str, Any]) -> tuple[int, int, int] | None:
    norm = header.get("normalizer")
    model = header.get("model") or {}
    if (
        model.get("type") != "BPE"
        or model.get("dropout")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
    ):
        return None
    pre = header.get("pre_tokenizer") or {}

    if (
        norm == {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}
        and pre.get("type") == "Split"
        and pre.get("pattern") == {"String": " "}
        and pre.get("behavior") == "MergedWithPrevious"
        and pre.get("invert") is False
        and model.get("byte_fallback") is True
        and not model.get("ignore_merges")
    ):
        return (_MODE_GEMMA_U2581, 0, 0)

    if norm is not None and norm != {"type": "NFC"}:
        return None
    if model.get("byte_fallback") or model.get("unk_token") is not None:
        return None
    if pre.get("type") != "Sequence":
        return None
    steps = pre.get("pretokenizers") or []
    if len(steps) != 2:
        return None
    split_step, byte_step = steps[0], steps[1]
    if (
        split_step.get("type") != "Split"
        or split_step.get("behavior") != "Isolated"
        or split_step.get("invert") is not False
    ):
        return None
    pat_kind = _PAT_TO_KIND.get((split_step.get("pattern") or {}).get("Regex"))
    if pat_kind is None:
        return None
    if (
        byte_step.get("type") != "ByteLevel"
        or byte_step.get("add_prefix_space") is not False
        or byte_step.get("use_regex") is not False
    ):
        return None
    return (_MODE_BYTELEVEL, pat_kind, 1 if norm is not None else 0)


def _token_content_from_config(val: Any) -> str | None:
    if isinstance(val, str) and val:
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str) and val["content"]:
        return val["content"]
    return None


class LazyLocalFastTokenizer:
    """Lazy-hydrating fast tokenizer proxy for single-process local ``mode="text"`` preparation."""

    def __init__(
        self,
        *,
        model_name_or_path: str,
        trust_remote_code: bool,
        raw_json_bytes: bytes | mmap.mmap,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        pad_token_id: int | None,
        bos_token: str | None,
        bos_token_id: int | None,
        added_tokens: list[dict[str, Any]],
        vocab_size_hint: int | None = None,
    ) -> None:
        self.name_or_path = model_name_or_path
        self._trust_remote_code = trust_remote_code
        self._raw_json_bytes = raw_json_bytes
        self.eos_token = eos_token
        self.eos_token_id = eos_token_id
        self.pad_token = pad_token
        self.pad_token_id = pad_token_id
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        self.is_fast = True
        self._added_tokens = added_tokens
        self._exact_vocab_size: int | None = vocab_size_hint
        self._hydrated: PreTrainedTokenizer | None = None

    def _hydrate(self) -> PreTrainedTokenizer:
        if self._hydrated is None:
            tok = AutoTokenizer.from_pretrained(self.name_or_path, trust_remote_code=self._trust_remote_code)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            self._hydrated = tok
        return self._hydrated

    def __len__(self) -> int:
        if self._exact_vocab_size is not None:
            return self._exact_vocab_size
        return len(self._hydrate())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._hydrate()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._hydrate(), name)


def try_load_lazy_local_fast_tokenizer(config: PreprocessingConfig) -> LazyLocalFastTokenizer | None:
    """Return a lazy local fast tokenizer and start preparing its native encoder before input loads."""
    if (
        getattr(config, "is_vlm", False)
        or getattr(config, "mode", None) != "text"
        or getattr(config, "train_on_completions_only", False)
        or getattr(config, "tokenizer_backend", "hf") != "hf"
        or getattr(config, "pad_token", None)
        or getattr(config, "eos_token", None)
        or getattr(config, "bos_token", None)
        or getattr(config, "chat_template", None)
        or launcher_global_world_size() > 1
        or (shutil.which("gcc") is None and shutil.which("cc") is None)
    ):
        return None
    root = Path(config.model_name_or_path)
    tok_json = root / "tokenizer.json"
    tok_cfg_path = root / "tokenizer_config.json"
    if not (root.is_dir() and tok_json.is_file() and tok_cfg_path.is_file()):
        return None
    if (root / "added_tokens.json").is_file():
        return None

    try:
        tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        with tok_json.open("rb") as fh:
            raw_bytes = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        return None

    eos_str = _token_content_from_config(tcfg.get("eos_token"))
    pad_str = _token_content_from_config(tcfg.get("pad_token")) or eos_str
    bos_str = _token_content_from_config(tcfg.get("bos_token"))

    m_key = raw_bytes.find(b'"model"')
    if m_key < 0:
        return None
    prefix_head = raw_bytes[:m_key].rstrip()
    if prefix_head.endswith(b","):
        prefix_head = prefix_head[:-1]
    try:
        prefix_obj = json.loads(prefix_head + b"}")
    except ValueError:
        return None

    if prefix_obj.get("truncation") is not None or prefix_obj.get("padding") is not None:
        return None

    if _runtime.prebuild is None:
        norm = prefix_obj.get("normalizer")
        pre = prefix_obj.get("pre_tokenizer") or {}
        if norm == {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"} and pre.get("type") == "Split":
            start_native_encoder_compile(_MODE_GEMMA_U2581)
        elif pre.get("type") == "Sequence":
            start_native_encoder_compile(_MODE_BYTELEVEL)

    added_entries = prefix_obj.get("added_tokens") or []
    added_map = {
        a["content"]: int(a["id"])
        for a in added_entries
        if isinstance(a, dict) and isinstance(a.get("content"), str) and isinstance(a.get("id"), int)
    }

    eos_id = added_map.get(eos_str) if eos_str is not None else None
    pad_id = added_map.get(pad_str) if pad_str is not None else None
    bos_id = added_map.get(bos_str) if bos_str is not None else None
    if (eos_str is not None and eos_id is None) or (pad_str is not None and pad_id is None):
        return None
    if bos_str is not None and bos_id is None:
        return None

    tokenizer = LazyLocalFastTokenizer(
        model_name_or_path=config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
        raw_json_bytes=raw_bytes,
        eos_token=eos_str,
        eos_token_id=eos_id,
        pad_token=pad_str,
        pad_token_id=pad_id,
        bos_token=bos_str,
        bos_token_id=bos_id,
        added_tokens=added_entries,
    )
    # Direct users of load_tokenizer also need the overlap when they load their dataset next.
    start_native_text_bake_compile(config, tokenizer)
    return tokenizer


def _get_raw_tokenizer_json_bytes(tokenizer: Any) -> bytes | mmap.mmap | None:
    if isinstance(tokenizer, LazyLocalFastTokenizer):
        return tokenizer._raw_json_bytes
    if type(tokenizer) is GigatokenTokenizerProxy or not getattr(tokenizer, "is_fast", False):
        return None
    bt = _untruncated_backend_tokenizer(tokenizer)
    return bt.to_str().encode("utf-8")


class _JsonSplitPlan:
    __slots__ = ("address", "counts", "ends", "length", "parts", "starts")

    def __init__(
        self,
        address: int,
        length: int,
        starts: Any,
        ends: Any,
        counts: Any,
        parts: int,
    ) -> None:
        self.address = address
        self.length = length
        self.starts = starts
        self.ends = ends
        self.counts = counts
        self.parts = parts


@dataclass
class _BpeTablePlan:
    tokenizer: Any
    key: bytes
    raw: bytes | mmap.mmap  # Owns the memory addressed by both split plans.
    vocab: _JsonSplitPlan
    merges: _JsonSplitPlan
    spec: tuple[int, int, int]
    added_entries: list[dict[str, Any]]
    ignore_merges: bool


def _plan_bpe_tables(
    tokenizer: Any, raw_json_bytes: bytes | mmap.mmap | None, *, num_threads: int
) -> _BpeTablePlan | tuple[int, int] | None:
    """Return split ranges on a cache miss, cached tables on a hit, or None for unsupported JSON."""
    if raw_json_bytes is None:
        return None
    # Digest the mapping while the compiler runs. Unlike comparing memoryviews,
    # hashing releases the GIL and avoids a Python-level walk on repeated loads.
    key = (
        b"\x00" + hashlib.sha256(raw_json_bytes).digest() if isinstance(raw_json_bytes, mmap.mmap) else raw_json_bytes
    )
    cached = _runtime.bpe_tables.get(key)
    if cached is not None:
        ptr, mode, exact_vs, _buf = cached
        if isinstance(tokenizer, LazyLocalFastTokenizer) and exact_vs > 0:
            tokenizer._exact_vocab_size = exact_vs
        return (ptr, mode) if ptr else None

    scan = _ensure_native_lib()
    base_addr = pa.py_buffer(raw_json_bytes).address
    parts = max(1, min(num_threads, 16))
    vs = ctypes.c_uint64(0)
    ve = ctypes.c_uint64(0)
    ms = ctypes.c_uint64(0)
    me = ctypes.c_uint64(0)
    v_starts = (ctypes.c_size_t * parts)()
    v_ends = (ctypes.c_size_t * parts)()
    v_counts = (ctypes.c_uint32 * parts)()
    v_actual = ctypes.c_uint32(0)
    m_starts = (ctypes.c_size_t * parts)()
    m_ends = (ctypes.c_size_t * parts)()
    m_counts = (ctypes.c_uint32 * parts)()
    m_actual = ctypes.c_uint32(0)
    rc = scan.json_locate_and_plan_model(
        base_addr,
        len(raw_json_bytes),
        parts,
        ctypes.byref(vs),
        ctypes.byref(ve),
        v_starts,
        v_ends,
        v_counts,
        ctypes.byref(v_actual),
        ctypes.byref(ms),
        ctypes.byref(me),
        m_starts,
        m_ends,
        m_counts,
        ctypes.byref(m_actual),
    )
    if rc != 0:
        _runtime.bpe_tables[key] = (0, 0, 0, key)
        return None

    v_s, v_e, m_s, m_e = vs.value, ve.value, ms.value, me.value
    if v_s <= m_s:
        skeleton = raw_json_bytes[:v_s] + b"{}" + raw_json_bytes[v_e:m_s] + b"[]" + raw_json_bytes[m_e:]
    else:
        skeleton = raw_json_bytes[:m_s] + b"[]" + raw_json_bytes[m_e:v_s] + b"{}" + raw_json_bytes[v_e:]
    try:
        header = json.loads(skeleton)
    except ValueError:
        _runtime.bpe_tables[key] = (0, 0, 0, key)
        return None

    spec = _extract_native_spec(header)
    if spec is None:
        _runtime.bpe_tables[key] = (0, 0, 0, key)
        return None
    start_native_encoder_compile(spec[0])
    return _BpeTablePlan(
        tokenizer=tokenizer,
        key=key,
        raw=raw_json_bytes,
        vocab=_JsonSplitPlan(base_addr + v_s, v_e - v_s, v_starts, v_ends, v_counts, v_actual.value),
        merges=_JsonSplitPlan(base_addr + m_s, m_e - m_s, m_starts, m_ends, m_counts, m_actual.value),
        spec=spec,
        added_entries=header.get("added_tokens") or [],
        ignore_merges=bool(header["model"].get("ignore_merges")),
    )


def _build_bpe_tables(
    plan: _BpeTablePlan | tuple[int, int] | None, lib: ctypes.CDLL | Future[ctypes.CDLL]
) -> tuple[int, int] | None:
    if not isinstance(plan, _BpeTablePlan):
        return plan

    mode, pat_kind, has_nfc = plan.spec
    added_entries = plan.added_entries
    sp2: list[int] = []
    sp1: list[int] = []
    for added in added_entries:
        content_bytes = (added.get("content") or "").encode("utf-8")
        if len(content_bytes) == 1:
            sp1.append(content_bytes[0])
        elif len(content_bytes) >= 2:
            sp2.extend((content_bytes[0], content_bytes[1]))
    sp2_arr = np.array(sp2, dtype=np.uint8)
    sp1_arr = np.array(sp1, dtype=np.uint8)

    simple_added = [
        (a.get("content", "").encode("utf-8"), int(a["id"]))
        for a in added_entries
        if isinstance(a.get("content"), str) and isinstance(a.get("id"), int)
    ]
    all_simple_added = (
        len(simple_added) == len(added_entries)
        and len(simple_added) <= _MAX_SIMPLE_ADDED_TOKENS
        and all(
            not (a.get("single_word") or a.get("lstrip") or a.get("rstrip") or a.get("normalized"))
            for a in added_entries
        )
        and all(0 < len(b) <= _MAX_ADDED_TOKEN_BYTES for b, _ in simple_added)
    )
    if all_simple_added and simple_added:
        simple_added.sort(key=lambda pair: -len(pair[0]))
        ab_cat = b"".join(b for b, _ in simple_added)
        ab_buf = ctypes.create_string_buffer(ab_cat, len(ab_cat))
        alens_arr = np.array([len(b) for b, _ in simple_added], dtype=np.uint16)
        aids_arr = np.array([tid for _, tid in simple_added], dtype=np.int32)
        ab_ptr = ctypes.addressof(ab_buf)
        alens_ptr = alens_arr.ctypes.data
        aids_ptr = aids_arr.ctypes.data
        n_added = len(simple_added)
    else:
        ab_buf = alens_arr = aids_arr = None
        ab_ptr = alens_ptr = aids_ptr = None
        n_added = 0

    vocab, merges = plan.vocab, plan.merges
    bmp_buf, ast_buf, n_ast = get_unicode_class_buffers()
    vocab_count_c = ctypes.c_uint32(0)

    # Prepare added tokens and Unicode classes while the compiler is still running.
    if isinstance(lib, Future):
        lib = lib.result()
    elif lib is _runtime.lib:
        lib = _ensure_encoder_lib(mode)
    tables_ptr = lib.bpe_create_from_json_plan(
        vocab.address,
        vocab.length,
        merges.address,
        merges.length,
        sp2_arr.ctypes.data if len(sp2_arr) else None,
        len(sp2_arr) // 2,
        sp1_arr.ctypes.data if len(sp1_arr) else None,
        len(sp1_arr),
        ab_ptr,
        alens_ptr,
        aids_ptr,
        n_added,
        1 if all_simple_added else 0,
        pat_kind,
        plan.ignore_merges,
        has_nfc,
        ctypes.addressof(bmp_buf),
        ctypes.addressof(ast_buf),
        n_ast,
        ctypes.byref(vocab_count_c),
        vocab.starts,
        vocab.ends,
        vocab.counts,
        vocab.parts,
        merges.starts,
        merges.ends,
        merges.counts,
        merges.parts,
    )
    tokenizer = plan.tokenizer
    if not tables_ptr:
        if isinstance(tokenizer, LazyLocalFastTokenizer):
            _runtime.bpe_tables[plan.key] = (0, 0, 0, plan.key)
            return None
        raise RuntimeError(f"Failed to construct native BPE tables for {tokenizer.name_or_path!r}.")

    vc = int(vocab_count_c.value)
    extra_added = sum(1 for a in added_entries if isinstance(a.get("id"), int) and int(a["id"]) >= vc)
    exact_vs = vc + extra_added
    if isinstance(tokenizer, LazyLocalFastTokenizer):
        tokenizer._exact_vocab_size = exact_vs

    _runtime.bpe_tables[plan.key] = (tables_ptr, mode, exact_vs, plan.key)
    return (tables_ptr, mode)


def _resolve_bpe_tables_with_mode(
    config: PreprocessingConfig, tokenizer: Any, raw_json_bytes: bytes | mmap.mmap | None, *, num_threads: int
) -> tuple[int, int] | None:
    parts = min(num_threads, resolve_map_num_proc(config.num_proc))
    # Only the prebuild thread owns the encoder handle. Both the input reader
    # and the scanner may request the cold library while it is compiling.
    encoders = [name for name in tuple(_runtime.sub_pending) if name.startswith("bpe_enc_")]
    if not encoders or not isinstance(tokenizer, LazyLocalFastTokenizer):
        plan = _plan_bpe_tables(tokenizer, raw_json_bytes, num_threads=parts)
        return _build_bpe_tables(plan, _ensure_native_lib())

    with ThreadPoolExecutor(max_workers=1) as loader:
        name = encoders[0]
        # Keep the pending entry visible to the planner until it has selected a mode.
        loading = loader.submit(_load_unit, name, _runtime.sub_pending[name])
        try:
            plan = _plan_bpe_tables(tokenizer, raw_json_bytes, num_threads=parts)
            if isinstance(plan, _BpeTablePlan) and _encoder_name(plan.spec[0]) == name:
                resolved = _build_bpe_tables(plan, loading)
                _runtime.sub_libs[name] = loading.result()
                return resolved
            # A cache hit or a different tokenizer still needs to surface loader errors.
            _runtime.sub_libs[name] = loading.result()
            return _build_bpe_tables(plan, _ensure_native_lib())
        finally:
            _runtime.sub_pending.pop(name)


def _resolve_bpe_tables(
    lib: ctypes.CDLL, tokenizer: Any, raw_json_bytes: bytes | mmap.mmap | None, num_threads: int = 16
) -> int | None:
    """Compatibility wrapper returning only ``tables_ptr`` or ``None``."""
    plan = _plan_bpe_tables(tokenizer, raw_json_bytes, num_threads=num_threads)
    resolved = _build_bpe_tables(plan, lib)
    return resolved[0] if resolved is not None else None


def _resolve_arrow_string_column(dataset: Dataset, text_field: str) -> pa.ChunkedArray | None:
    if text_field not in dataset.column_names:
        return None
    if len(dataset) == 0:
        return pa.chunked_array([pa.array([], type=pa.string())])
    col = dataset._data.column(text_field)
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        return None
    if dataset._indices is not None:
        idx_arr = dataset._indices.column(0).combine_chunks()
        col = col.take(idx_arr)
    return col


def can_tokenize_text_natively(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    if config.is_vlm or config.mode != "text" or config.train_on_completions_only or launcher_global_world_size() > 1:
        return False
    is_gigatoken = type(tokenizer) is GigatokenTokenizerProxy or config.tokenizer_backend == "gigatoken"
    if not (is_gigatoken or getattr(tokenizer, "is_fast", False)):
        return False
    return _resolve_arrow_string_column(dataset, config.text_field) is not None


def can_bake_packed_text_natively(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    return config.pack_sequences and can_tokenize_text_natively(dataset, tokenizer, config)


@contextlib.contextmanager
def _pinned_worker_env():
    saved_rayon = os.environ.get("RAYON_NUM_THREADS")
    saved_tok = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        yield
    finally:
        if saved_rayon is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = saved_rayon
        if saved_tok is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = saved_tok


def _splice_fallbacks_into_shards(
    chunks: list[pa.Array],
    shard_records: list[dict[str, Any]],
    tokenizer: Any,
    add_eos: bool,
    eos_id: int,
    raw_cap: int,
    post_eos_cap: int,
) -> list[dict[str, Any]]:
    bt = _untruncated_backend_tokenizer(tokenizer)
    rebuilt: list[dict[str, Any]] = []
    for sh in shard_records:
        if sh["n_fallbacks"] == 0:
            rebuilt.append(sh)
            continue
        fb_arr = (_FallbackDocStruct * sh["n_fallbacks"]).from_address(sh["fallbacks_ptr"])
        fb_texts: list[str] = []
        fb_local_idx: list[int] = []
        for k in range(sh["n_fallbacks"]):
            ck = chunks[fb_arr[k].chunk_idx]
            val = ck[fb_arr[k].rel_doc].as_py()
            fb_texts.append(val or "")
            fb_local_idx.append(int(fb_arr[k].global_doc - sh["g_start"]))
        encs = bt.encode_batch_fast(fb_texts, add_special_tokens=False)
        fb_map: dict[int, list[int]] = {}
        for lidx, enc in zip(fb_local_idx, encs, strict=True):
            raw_ids = enc.ids
            if raw_cap >= 0:
                sliced = raw_ids[:raw_cap]
                ids = [*sliced, eos_id] if add_eos else sliced
            elif post_eos_cap > 0:
                if len(raw_ids) >= post_eos_cap:
                    ids = raw_ids[:post_eos_cap]
                elif add_eos:
                    ids = [*raw_ids, eos_id]
                else:
                    ids = raw_ids
            elif add_eos:
                ids = [*raw_ids, eos_id]
            else:
                ids = raw_ids
            fb_map[lidx] = ids

        orig_lens = np.ctypeslib.as_array((ctypes.c_uint32 * sh["n_docs"]).from_address(sh["doc_lens_ptr"]))
        orig_toks = (
            np.ctypeslib.as_array((ctypes.c_int32 * sh["n_tokens"]).from_address(sh["tokens_ptr"]))
            if sh["n_tokens"] > 0
            else np.zeros(0, dtype=np.int32)
        )
        new_lens = np.empty(sh["n_docs"], dtype=np.uint32)
        new_tok_chunks: list[np.ndarray] = []
        src_off = 0
        valid_cnt = 0
        for ld in range(sh["n_docs"]):
            ol = int(orig_lens[ld])
            if ol == 0xFFFFFFFF:
                ids = fb_map[ld]
                nl = len(ids)
                new_lens[ld] = nl
                if nl > 0:
                    new_tok_chunks.append(np.asarray(ids, dtype=np.int32))
                    valid_cnt += 1
            else:
                new_lens[ld] = ol
                if ol > 0:
                    new_tok_chunks.append(orig_toks[src_off : src_off + ol])
                    src_off += ol
                    valid_cnt += 1

        flat = np.concatenate(new_tok_chunks) if new_tok_chunks else np.zeros(0, dtype=np.int32)
        sh["tokens_owner"] = None
        sh["lens_owner"] = None
        sh["fb_owner"] = None
        rebuilt.append(
            {
                "np_tokens": flat,
                "np_lens": new_lens,
                "tokens_ptr": flat.ctypes.data,
                "n_tokens": int(len(flat)),
                "doc_lens_ptr": new_lens.ctypes.data,
                "n_docs": sh["n_docs"],
                "n_valid_docs": valid_cnt,
                "n_fallbacks": 0,
                "tokens_owner": flat,
                "lens_owner": new_lens,
            }
        )
    return rebuilt


def _encode_split_python_fallback(
    chunks: list[pa.Array],
    tokenizer: Any,
    is_gigatoken: bool,
    add_eos: bool,
    eos_id: int,
    raw_cap: int,
    post_eos_cap: int,
) -> list[dict[str, Any]]:
    bt = None if is_gigatoken else _untruncated_backend_tokenizer(tokenizer)
    shards: list[dict[str, Any]] = []
    for ck in chunks:
        py_strs = ck.to_pylist()
        n_docs = len(py_strs)
        valid_pos = [i for i, v in enumerate(py_strs) if isinstance(v, str) and v]
        dlens = np.zeros(n_docs, dtype=np.uint32)
        flat = array("i")
        if valid_pos:
            texts = [py_strs[i] for i in valid_pos]
            if is_gigatoken:
                encoded_lists = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
            else:
                encoded_lists = [enc.ids for enc in bt.encode_batch_fast(texts, add_special_tokens=False)]
            for rel_i, raw_ids in zip(valid_pos, encoded_lists, strict=True):
                if raw_cap >= 0:
                    sliced = raw_ids[:raw_cap]
                    ids = [*sliced, eos_id] if add_eos else sliced
                elif post_eos_cap > 0:
                    if len(raw_ids) >= post_eos_cap:
                        ids = raw_ids[:post_eos_cap]
                    elif add_eos:
                        ids = [*raw_ids, eos_id]
                    else:
                        ids = raw_ids
                elif add_eos:
                    ids = [*raw_ids, eos_id]
                else:
                    ids = raw_ids
                ln = len(ids)
                if ln > 0:
                    flat.extend(ids)
                    dlens[rel_i] = ln
        np_toks = np.frombuffer(flat, dtype=np.int32).copy()
        shards.append(
            {
                "np_tokens": np_toks,
                "np_lens": dlens,
                "tokens_ptr": np_toks.ctypes.data,
                "n_tokens": int(len(np_toks)),
                "doc_lens_ptr": dlens.ctypes.data,
                "n_docs": n_docs,
                "n_valid_docs": int(np.count_nonzero(dlens)),
                "n_fallbacks": 0,
                "tokens_owner": np_toks,
                "lens_owner": dlens,
            }
        )
    return shards


def _encode_split_to_shards(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    raw_cap: int,
    post_eos_cap: int,
) -> dict[str, Any]:
    _join_native_prebuild(raise_error=True)
    total_docs = len(dataset)
    col = _resolve_arrow_string_column(dataset, config.text_field)
    if col is None:
        raise ValueError(f"Column {config.text_field!r} is missing or not a string column.")
    num_proc = resolve_map_num_proc(config.num_proc)
    is_gigatoken = type(tokenizer) is GigatokenTokenizerProxy

    if _runtime.lib is None and _runtime.pending_cc is None:
        _runtime.pending_cc = _start_c_compile()
    raw_json_bytes = _get_raw_tokenizer_json_bytes(tokenizer)
    _ensure_native_lib()

    logger.info(f"Tokenizing {split_name} split ({total_docs} examples)...")
    chunks = list(col.chunks)
    add_eos = bool(config.append_eos and tokenizer.eos_token_id is not None)
    eos_id = int(tokenizer.eos_token_id) if add_eos else 0

    state: dict[str, Any] = {"add_eos": add_eos, "eos_id": eos_id, "num_proc": num_proc}

    def _stage1_tokenize() -> None:
        if total_docs == 0:
            state["shards"] = []
            state["total_valid_tokens"] = 0
            return

        with _pinned_worker_env():
            prebuilt = _runtime.prebuilt
            if prebuilt is not None and raw_json_bytes is prebuilt[0]:
                resolved = prebuilt[1]
            elif is_gigatoken:
                resolved = None
            else:
                resolved = _resolve_bpe_tables_with_mode(
                    config, tokenizer, raw_json_bytes, num_threads=_PREBUILD_TABLE_THREADS
                )
            if resolved is not None:
                tables_ptr, mode = resolved
                enc_lib = _ensure_encoder_lib(mode)
                if hasattr(enc_lib, "pack_shards_parallel"):
                    state["pack_lib"] = enc_lib
                c_descs = (_ChunkDescStruct * len(chunks))()
                g_doc = 0
                for idx, ck in enumerate(chunks):
                    bufs = ck.buffers()
                    is_large = pa.types.is_large_string(ck.type)
                    base_idx = ck.offset
                    c_descs[idx].off32 = None if is_large else (bufs[1].address + base_idx * 4)
                    c_descs[idx].off64 = (bufs[1].address + base_idx * 8) if is_large else None
                    c_descs[idx].str_bytes = bufs[2].address if bufs[2] is not None else 0
                    c_descs[idx].valid_bitmap = bufs[0].address if bufs[0] is not None else None
                    c_descs[idx].bit_offset = base_idx
                    c_descs[idx].n_docs = len(ck)
                    c_descs[idx].global_doc_start = g_doc
                    g_doc += len(ck)

                eff_t = max(1, min(num_proc, 64)) if total_docs >= 256 else 1
                # Keep small inputs contiguous and cap Python/Arrow overhead on large splits.
                jobs = min((total_docs + 127) // 128, col.nbytes // (512 * 1024), 64 * eff_t)
                n_jobs = max(eff_t, jobs) if eff_t > 1 else 1
                out_arr = (_EncodeShardOutStruct * n_jobs)()
                n_out_c = ctypes.c_uint32(0)
                rc = enc_lib.bpe_encode_chunks_parallel(
                    tables_ptr,
                    c_descs,
                    len(chunks),
                    total_docs,
                    raw_cap,
                    post_eos_cap,
                    1 if add_eos else 0,
                    eos_id,
                    eff_t,
                    n_jobs,
                    out_arr,
                    ctypes.byref(n_out_c),
                )
                if rc != 0:
                    raise RuntimeError(f"bpe_encode_chunks_parallel failed with rc={rc}")

                shard_records: list[dict[str, Any]] = []
                any_fb = False
                for s in range(n_out_c.value):
                    sh = out_arr[s]
                    tok_owner = OwnedCBuffer(sh.tokens_ptr, sh.n_tokens * 4, enc_lib.native_free)
                    lens_owner = OwnedCBuffer(sh.doc_lens_ptr, sh.n_docs * 4, enc_lib.native_free)
                    fb_owner = (
                        OwnedCBuffer(
                            sh.fallbacks_ptr,
                            sh.n_fallbacks * ctypes.sizeof(_FallbackDocStruct),
                            enc_lib.native_free,
                        )
                        if sh.fallbacks_ptr
                        else None
                    )
                    if sh.n_fallbacks > 0:
                        any_fb = True
                    shard_records.append(
                        {
                            "tokens_ptr": sh.tokens_ptr,
                            "n_tokens": int(sh.n_tokens),
                            "doc_lens_ptr": sh.doc_lens_ptr,
                            "n_docs": int(sh.n_docs),
                            "n_valid_docs": int(sh.n_valid_docs),
                            "g_start": int(sh.g_start),
                            "n_fallbacks": int(sh.n_fallbacks),
                            "fallbacks_ptr": sh.fallbacks_ptr,
                            "tokens_owner": tok_owner,
                            "lens_owner": lens_owner,
                            "fb_owner": fb_owner,
                        }
                    )
                if any_fb:
                    shard_records = _splice_fallbacks_into_shards(
                        chunks, shard_records, tokenizer, add_eos, eos_id, raw_cap, post_eos_cap
                    )
            else:
                shard_records = _encode_split_python_fallback(
                    chunks, tokenizer, is_gigatoken, add_eos, eos_id, raw_cap, post_eos_cap
                )

            filtered_len = sum(sh["n_valid_docs"] for sh in shard_records)
            if total_docs > 0 and filtered_len == 0:
                raise ValueError(
                    f"Every example in the '{split_name}' split was dropped during tokenization "
                    f"({total_docs} \u2192 0). The usual cause is a wrong field name (check conversation_field / "
                    f"text_field) or an assistant_message_template that does not match the rendered assistant "
                    f"turn, not max_length={config.max_length}. Inspect one raw example against the config."
                )
            report_rejected_rows(
                total_docs,
                filtered_len,
                f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
            )
            state["shards"] = shard_records
            state["total_valid_tokens"] = sum(sh["n_tokens"] for sh in shard_records)

    run_load_rank_first(_stage1_tokenize, f"map operation (tokenizing {split_name})")
    return state


@native_text_bake_scope()
def tokenize_text_split_natively(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Tokenize and filter empty rows of a raw-text split directly into zero-copy Arrow chunks."""
    if not isinstance(tokenizer, LazyLocalFastTokenizer):
        reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
        tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if len(dataset) == 0:
        return Dataset.from_dict({})

    add_eos = bool(config.append_eos and tokenizer.eos_token_id is not None)
    raw_cap = -1 if config.pack_sequences else max(0, int(config.max_length) - (1 if add_eos else 0))

    state = _encode_split_to_shards(
        dataset,
        tokenizer,
        config,
        split_name,
        raw_cap=raw_cap,
        post_eos_cap=-1,
    )
    shards: list[dict[str, Any]] = state["shards"]
    total_toks: int = state["total_valid_tokens"]
    offsets_is_64 = total_toks > _INT32_MAX_OFFSET
    list_cls = LargeList if offsets_is_64 else List
    features = Features({"input_ids": list_cls(Value("int32")), "attention_mask": list_cls(Value("int8"))})
    arrow_schema = features.arrow_schema
    pa_off_type = pa.int64() if offsets_is_64 else pa.int32()
    off_dtype = np.int64 if offsets_is_64 else np.int32
    arr_cls = pa.LargeListArray if offsets_is_64 else pa.ListArray

    max_w_toks = max((sh["n_tokens"] for sh in shards if sh["n_valid_docs"] > 0), default=0)
    ones_buf = np.ones(max_w_toks, dtype=np.int8)
    ones_mv = memoryview(ones_buf)

    ids_chunks = []
    mask_chunks = []
    for sh in shards:
        if sh["n_valid_docs"] == 0:
            continue
        if "np_lens" in sh:
            raw_lens = sh["np_lens"]
        else:
            raw_lens = np.ctypeslib.as_array((ctypes.c_uint32 * sh["n_docs"]).from_address(sh["doc_lens_ptr"]))
        w_valid_lens = raw_lens[raw_lens > 0]
        w_tok_cnt = sh["n_tokens"]
        offs = np.empty(len(w_valid_lens) + 1, dtype=off_dtype)
        offs[0] = 0
        np.cumsum(w_valid_lens, out=offs[1:])
        off_pa = pa.array(offs, type=pa_off_type)

        if isinstance(sh["tokens_owner"], OwnedCBuffer):
            tok_pa_buf = sh["tokens_owner"].as_arrow_buffer()
        else:
            tok_pa_buf = pa.py_buffer(memoryview(sh["np_tokens"]).cast("B"))
        ids_vals = pa.Array.from_buffers(pa.int32(), w_tok_cnt, [None, tok_pa_buf])
        mask_vals = pa.Array.from_buffers(pa.int8(), w_tok_cnt, [None, pa.py_buffer(ones_mv[:w_tok_cnt])])
        ids_chunks.append(arr_cls.from_arrays(off_pa, ids_vals, type=arrow_schema.field("input_ids").type))
        mask_chunks.append(arr_cls.from_arrays(off_pa, mask_vals, type=arrow_schema.field("attention_mask").type))

    out_table = pa.Table.from_arrays(
        [pa.chunked_array(ids_chunks), pa.chunked_array(mask_chunks)],
        schema=arrow_schema,
    )
    fp_seed = (
        f"{dataset._fingerprint}|{split_name}|tok|{config.pack_sequences}|{config.max_length}|"
        f"{state['add_eos']}|{state['eos_id']}|{total_toks}"
    )
    fp = hashlib.md5(fp_seed.encode()).hexdigest()[:16]
    return Dataset(
        InMemoryTable(out_table),
        info=DatasetInfo(features=features),
        split=NamedSplit(split_name),
        fingerprint=fp,
    )


@native_text_bake_scope()
def bake_packed_text_split(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Tokenize, filter empty rows, and pack a raw-text split across parallel C11 ``pthreads``."""
    if not isinstance(tokenizer, LazyLocalFastTokenizer):
        reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
        tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.packing_strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"Invalid packing strategy {config.packing_strategy!r}: TRL packs with one of {sorted(_VALID_STRATEGIES)}."
        )
    _join_native_prebuild(raise_error=True)
    seq_length = int(config.max_length)
    post_eos_cap = seq_length if config.packing_strategy == "bfd" else -1

    state = _encode_split_to_shards(
        dataset,
        tokenizer,
        config,
        split_name,
        raw_cap=-1,
        post_eos_cap=post_eos_cap,
    )
    num_proc: int = state["num_proc"]
    add_eos: bool = state["add_eos"]
    eos_id: int = state["eos_id"]

    def _stage2_pack() -> Dataset:
        shards: list[dict[str, Any]] = state["shards"]
        total_valid_toks: int = state["total_valid_tokens"]
        if not shards or total_valid_toks == 0:
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

        pack_lib = state.get("pack_lib") or _ensure_sub_unit("pack")
        strat_code = {"bfd": 0, "bfd_split": 1, "wrapped": 2}[config.packing_strategy]
        offsets_is_64 = 1 if total_valid_toks > _INT32_MAX_OFFSET else 0

        in_arr = (_TokShardInStruct * len(shards))()
        for idx, sh in enumerate(shards):
            in_arr[idx].tokens = sh["tokens_ptr"]
            in_arr[idx].doc_lens = sh["doc_lens_ptr"]
            in_arr[idx].n_docs = sh["n_docs"]

        eff_p = max(1, min(num_proc, 64))
        out_arr = (_PackShardOutStruct * eff_p)()
        n_out_c = ctypes.c_uint32(0)

        rc = pack_lib.pack_shards_parallel(
            in_arr,
            len(shards),
            _PACK_BATCH_ROWS,
            seq_length,
            strat_code,
            offsets_is_64,
            eff_p,
            out_arr,
            ctypes.byref(n_out_c),
        )
        shards.clear()
        if rc != 0:
            raise RuntimeError(f"pack_shards_parallel failed with rc={rc}")

        list_cls = LargeList if offsets_is_64 else List
        features = Features({"input_ids": list_cls(Value("int32")), "seq_lengths": list_cls(Value("int32"))})
        arrow_schema = features.arrow_schema
        pa_off_type = pa.int64() if offsets_is_64 else pa.int32()
        arr_cls = pa.LargeListArray if offsets_is_64 else pa.ListArray

        ids_chunks = []
        slen_chunks = []
        total_bins = 0
        total_packed_toks = 0
        for p in range(n_out_c.value):
            sh = out_arr[p]
            if sh.n_bins == 0:
                if sh.tokens_ptr:
                    pack_lib.native_free(sh.tokens_ptr)
                if sh.roff_ptr:
                    pack_lib.native_free(sh.roff_ptr)
                if sh.slen_ptr:
                    pack_lib.native_free(sh.slen_ptr)
                if sh.soff_ptr:
                    pack_lib.native_free(sh.soff_ptr)
                continue
            tok_buf = OwnedCBuffer(sh.tokens_ptr, sh.n_tokens * 4, pack_lib.native_free).as_arrow_buffer()
            roff_buf = OwnedCBuffer(sh.roff_ptr, sh.roff_bytes, pack_lib.native_free).as_arrow_buffer()
            slen_buf = OwnedCBuffer(sh.slen_ptr, sh.n_frags * 4, pack_lib.native_free).as_arrow_buffer()
            soff_buf = OwnedCBuffer(sh.soff_ptr, sh.soff_bytes, pack_lib.native_free).as_arrow_buffer()

            ids_vals = pa.Array.from_buffers(pa.int32(), sh.n_tokens, [None, tok_buf])
            roff_arr = pa.Array.from_buffers(pa_off_type, sh.n_bins + 1, [None, roff_buf])
            slen_vals = pa.Array.from_buffers(pa.int32(), sh.n_frags, [None, slen_buf])
            soff_arr = pa.Array.from_buffers(pa_off_type, sh.n_bins + 1, [None, soff_buf])

            ids_chunks.append(arr_cls.from_arrays(roff_arr, ids_vals, type=arrow_schema.field("input_ids").type))
            slen_chunks.append(arr_cls.from_arrays(soff_arr, slen_vals, type=arrow_schema.field("seq_lengths").type))
            total_bins += int(sh.n_bins)
            total_packed_toks += int(sh.n_tokens)

        out_table = pa.Table.from_arrays(
            [pa.chunked_array(ids_chunks), pa.chunked_array(slen_chunks)],
            schema=arrow_schema,
        )
        fp_seed = (
            f"{dataset._fingerprint}|{split_name}|{config.packing_strategy}|{seq_length}|"
            f"{add_eos}|{eos_id}|{total_bins}|{total_packed_toks}"
        )
        fp = hashlib.md5(fp_seed.encode()).hexdigest()[:16]
        return Dataset(
            InMemoryTable(out_table),
            info=DatasetInfo(features=features),
            split=NamedSplit(split_name),
            fingerprint=fp,
        )

    return run_load_rank_first(_stage2_pack, f"packing the {split_name} split")
