"""Parallel C11 raw-text tokenization, sequence packing, and lazy local fast-tokenizer loading."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import inspect
import json
import logging
import os
import shutil as shutil
import subprocess as subprocess
import threading
from array import array
from concurrent.futures import ThreadPoolExecutor, wait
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
    PendingCompile,
    abort_compile_unit,
    abort_pending_compiles,
    finish_compile_unit,
    has_c_compiler,
    load_compiled_lib,
    start_compile_unit,
)
from halo.data.preprocessed._unicode_tables import get_unicode_class_buffers
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources._parquet_native import start_native_parquet_compile
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_tokenizer_backend
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort
from halo.runtime.ranks import launcher_global_world_size

logger = logging.getLogger(__name__)

_PACK_BATCH_ROWS: int = inspect.signature(Dataset.map).parameters["batch_size"].default
_VALID_STRATEGIES = frozenset({"bfd", "bfd_split", "wrapped"})
_INT32_MAX_OFFSET = 2_147_483_647
_MAX_SIMPLE_ADDED_TOKENS = 65536
_MAX_ADDED_TOKEN_BYTES = 64
_PREBUILD_TABLE_THREADS = 4
_TOKENIZER_PROBE_BYTES = 16384
# Keep a short cold build without paying the per-byte cost of unoptimized C.
_FAST_COMPILE_OPT = "-Og"

_O200K_PAT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CL100K_PAT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_QWEN_PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_TEKKEN_PAT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_PAT_TO_KIND = {
    _O200K_PAT: 1,
    _CL100K_PAT: 2,
    _QWEN_PAT: 3,
    _TEKKEN_PAT: 4,
}

_MODE_BYTELEVEL = 1
_MODE_GEMMA_U2581 = 2

# ---------------------------------------------------------------------------
# Shared C11 ABI Header (~90 lines) used across independent parallel-compiled units
# ---------------------------------------------------------------------------

_C_COMMON_HDR = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ADDED_4B_BUCKETS 4096u
#define ADDED_4B_MASK    (ADDED_4B_BUCKETS - 1u)
#define DOC_FALLBACK_SENTINEL 0xFFFFFFFFu

typedef struct {
    uint32_t hash;
    uint32_t offset;
    uint16_t len;
    uint16_t used;
    int32_t token_id;
} VocabSlot;

_Static_assert(sizeof(VocabSlot) == 16, "four vocabulary probes per cache line");

typedef struct {
    uint64_t pair;
    uint32_t rank;
    int32_t new_id;
} MergeSlot;

typedef struct { uint32_t rank; int32_t replacement; } InitialMerge;

typedef struct {
    uint32_t can_join[256][8];
    uint8_t has_bf_merge;
} BoundaryRules;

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
    int mode;
    int pat_kind;
    int ignore_merges;
    int has_nfc;
    int16_t cp_to_byte[512];
    const uint8_t *bmp_table;
    const AstralRun *astral_runs;
    uint32_t n_astral_runs;
    int32_t ascii_sym[128];
    int32_t u2581_id;
    BoundaryRules rules;
    InitialMerge initial[128][128];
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
    if (n <= 8) {
        uint64_t v = 0;
        /* Overlapping fixed-width loads avoid a variable-sized copy for short pieces. */
        if (n >= 4) {
            uint32_t first, last;
            memcpy(&first, p, 4);
            memcpy(&last, p + n - 4, 4);
            v = first | ((uint64_t)last << ((n - 4) * 8));
        } else if (n) {
            v = p[0] | ((uint64_t)p[n >> 1] << 8) | ((uint64_t)p[n - 1] << 16);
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

static inline InitialMerge merge_candidate(const BpeTables *t, int32_t left, int32_t right) {
    MergeSlot m = merge_lookup(t, left, right);
    return (InitialMerge){m.rank, m.new_id};
}

static inline int32_t vocab_lookup(const BpeTables *t, const uint8_t *p, size_t len, uint64_t h) {
    if (len > 0xFFFF) return -1;
    uint32_t slot = (uint32_t)h & t->vocab_mask;
    while (t->vocab[slot].used) {
        if (t->vocab[slot].hash == (uint32_t)h && t->vocab[slot].len == len &&
            memcmp(t->vocab_blob + t->vocab[slot].offset, p, len) == 0) {
            return t->vocab[slot].token_id;
        }
        slot = (slot + 1) & t->vocab_mask;
    }
    return -1;
}
"""

_C_SKIP_WS = r"""
static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static inline uint64_t json_word(const uint8_t *p) {
    uint64_t x;
    memcpy(&x, p, sizeof(x));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    x = __builtin_bswap64(x);
#endif
    return x;
}

/* Index of the first quote or escape. A borrow can only flag another
   byte after the first match, which is why the word is little endian. */
static inline unsigned json_plain_bytes(const uint8_t *p) {
    uint64_t x = json_word(p);
    uint64_t q = x ^ 0x2222222222222222ULL, e = x ^ 0x5c5c5c5c5c5c5c5cULL;
    uint64_t low = 0x0101010101010101ULL;
    uint64_t mask = (((q - low) & ~q) | ((e - low) & ~e)) & 0x8080808080808080ULL;
    return mask ? __builtin_ctzll(mask) >> 3 : 8;
}

static inline void skip_ws(const uint8_t *s, size_t *p, size_t end) {
    while (*p < end) {
        uint8_t c = s[*p];
        if (c == ' ' && end - *p >= 8) {
            uint64_t word = json_word(s + *p) ^ 0x2020202020202020ULL;
            *p += word ? __builtin_ctzll(word) >> 3 : 8;
        } else if (c == ' ' || c == '\n' || c == '\r' || c == '\t') (*p)++;
        else break;
    }
}
"""

# Compile the symbol parsers alongside the planner so the hash-table unit can build concurrently.
_C_SCAN_SRC = (
    r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
"""
    + _C_SKIP_WS
    + r"""
typedef struct {
    const uint8_t *address;
    size_t length, starts[16], ends[16];
    uint32_t counts[16], parts;
} JsonSplitPlan;

static inline int json_skip_string(const uint8_t *s, size_t *p, size_t end) {
    size_t pos = *p + 1;
    while (pos < end) {
        if (end - pos >= 8) {
            unsigned n = json_plain_bytes(s + pos);
            pos += n;
            if (n == 8) continue;
        }
        uint8_t c = s[pos++];
        if (c == '"') { *p = pos; return 0; }
        if (c == '\\') { if (pos >= end) return -1; pos++; }
    }
    return -1;
}

/* The table length isn't known until its closing delimiter. Retain a bounded
   sample of top-level commas, thinning by two whenever the sample fills.
   Each cut still has an exact entry index, even for rules the builder skips. */
static int json_scan_value(
    const uint8_t *s, size_t *p, size_t end, JsonSplitPlan *plan, uint32_t workers
) {
    size_t start = *p;
    uint8_t open = s[start];
    if (open == '"') return json_skip_string(s, p, end);
    if (open != '{' && open != '[') {
        while (*p < end && s[*p] != ',' && s[*p] != '}' && s[*p] != ']') (*p)++;
        return *p == start ? -1 : 0;
    }

    size_t cuts[1024], depth = 1;
    uint32_t commas = 0, stride = 1, saved = 0;
    size_t pos = start + 1;
    skip_ws(s, &pos, end);
    size_t first = pos;
    while (pos < end) {
        uint8_t c = s[pos];
        if (c == '"') {
            if (json_skip_string(s, &pos, end)) return -1;
            continue;
        }
        if (c == ' ') {
            skip_ws(s, &pos, end);
            continue;
        }
        if (c == '[' || c == '{') depth++;
        else if (c == ']' || c == '}') {
            if (--depth == 0) break;
        } else if (plan && depth == 1 && c == ',') {
            if (++commas == UINT32_MAX) return -1;
            if (workers > 1 && !(commas & (stride - 1))) {
                cuts[saved++] = pos - start;
                if (saved == 1024) {
                    saved /= 2;
                    for (uint32_t i = 0; i < saved; i++) cuts[i] = cuts[2*i + 1];
                    stride *= 2;
                }
            }
        }
        pos++;
    }
    if (pos >= end || s[pos] != (open == '[' ? ']' : '}')) return -1;
    size_t close = pos;
    *p = pos + 1;
    if (!plan) return 0;
    plan->address = s + start;
    plan->length = close + 1 - start;
    uint32_t entries = commas + (first != close);
    uint32_t parts = (close - start - 1 < 32768) ? 1 : workers;
    if (parts > saved + 1) parts = saved + 1;
    plan->parts = parts;
    plan->starts[0] = 1;
    uint32_t previous = 0;
    for (uint32_t i = 1; i < parts; i++) {
        uint32_t cut = (saved + 1) * i / parts;
        plan->ends[i - 1] = cuts[cut - 1];
        plan->starts[i] = cuts[cut - 1] + 1;
        plan->counts[i - 1] = cut * stride - previous;
        previous = cut * stride;
    }
    plan->ends[parts - 1] = close - start;
    plan->counts[parts - 1] = entries - previous;
    return 0;
}

static int json_scan_object(
    const uint8_t *s, size_t *p, size_t end, int in_model,
    JsonSplitPlan *vocab, JsonSplitPlan *merges, uint32_t workers
) {
    if (*p >= end || s[(*p)++] != '{') return -1;
    skip_ws(s, p, end);
    while (*p < end && s[*p] != '}') {
        size_t key = *p + 1;
        if (s[*p] != '"' || json_skip_string(s, p, end)) return -1;
        size_t len = *p - 1 - key;
        skip_ws(s, p, end);
        if (*p >= end || s[(*p)++] != ':') return -1;
        skip_ws(s, p, end);
        if (*p == end) return -1;
        if (!in_model && len == 5 && !memcmp(s + key, "model", 5)) {
            if (vocab->address || json_scan_object(s, p, end, 1, vocab, merges, workers)) return -1;
            if (!vocab->address || !merges->address) return -1;
        } else {
            JsonSplitPlan *plan = NULL;
            if (in_model && len == 5 && !memcmp(s + key, "vocab", 5)) {
                if (s[*p] != '{') return -1;
                plan = vocab;
            } else if (in_model && len == 6 && !memcmp(s + key, "merges", 6)) {
                if (s[*p] != '[') return -1;
                plan = merges;
            }
            if ((plan && plan->address) || json_scan_value(s, p, end, plan, workers)) return -1;
        }
        skip_ws(s, p, end);
        if (*p >= end || s[*p] != ',') break;
        (*p)++;
        skip_ws(s, p, end);
    }
    return (*p < end && s[(*p)++] == '}') ? 0 : -1;
}

int json_locate_and_plan_model(
    const uint8_t *s, size_t len, uint32_t workers, JsonSplitPlan *vocab, JsonSplitPlan *merges
) {
    if (!s || !workers || workers > 16 || !vocab || !merges) return -1;
    size_t p = 0;
    skip_ws(s, &p, len);
    if (json_scan_object(s, &p, len, 0, vocab, merges, workers)) return -1;
    skip_ws(s, &p, len);
    return (p == len && vocab->address && merges->address) ? 0 : -1;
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

int parse_json_utf8_str(
    const uint8_t *json, size_t *pos_io, size_t end,
    const int16_t *cp_to_byte, uint8_t *out, size_t max_out
) {
    (void)cp_to_byte;
    size_t p = *pos_io, out_n = 0;
    while (p < end) {
        if (end - p >= 8 && max_out - out_n >= 8) {
            unsigned n = json_plain_bytes(json + p);
            /* Only the plain prefix is committed. Escapes overwrite the lookahead. */
            memcpy(out + out_n, json + p, 8);
            p += n; out_n += n;
            if (n == 8) continue;
        }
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

int parse_json_gpt2_str(
    const uint8_t *json, size_t *pos_io, size_t end,
    const int16_t cp_to_byte[512], uint8_t *raw_out, size_t max_out
) {
    size_t p = *pos_io, ulen = 0;
    uint8_t utf8_tmp[2048];
    int non_gpt2 = 0;
    while (p < end) {
        uint8_t c = json[p++];
        if (c == '"') {
            *pos_io = p;
            if (non_gpt2) return -2;
            size_t i = 0, out_n = 0;
            while (i < ulen) {
                uint32_t cp = 0;
                uint8_t b0 = utf8_tmp[i];
                if (b0 < 0x80) { cp = b0; i += 1; }
                else if ((b0 & 0xE0) == 0xC0 && i + 1 < ulen) {
                    cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(utf8_tmp[i + 1] & 0x3F);
                    i += 2;
                } else return -2;
                if (cp >= 512 || cp_to_byte[cp] < 0 || out_n >= max_out) return -2;
                raw_out[out_n++] = (uint8_t)cp_to_byte[cp];
            }
            return (int)out_n;
        }
        if (c == '\\') {
            if (p >= end) return -1;
            uint8_t esc = json[p++];
            uint32_t cp = 0;
            if (esc == '"' || esc == '\\' || esc == '/') {
                if (ulen + 1 < sizeof(utf8_tmp)) utf8_tmp[ulen++] = esc; else non_gpt2 = 1;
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
            } else return -1;
            if (cp < 0x80) { if (ulen + 1 < sizeof(utf8_tmp)) utf8_tmp[ulen++] = (uint8_t)cp; else non_gpt2 = 1; }
            else if (cp < 0x800) {
                if (ulen + 2 < sizeof(utf8_tmp)) { utf8_tmp[ulen++] = (uint8_t)(0xC0 | (cp >> 6)); utf8_tmp[ulen++] = (uint8_t)(0x80 | (cp & 0x3F)); }
                else non_gpt2 = 1;
            } else non_gpt2 = 1;
        } else {
            if (ulen + 1 < sizeof(utf8_tmp)) utf8_tmp[ulen++] = c; else non_gpt2 = 1;
        }
    }
    return -1;
}
"""
)

_C_BUILD_SRC = (
    _C_COMMON_HDR
    + _C_SKIP_WS
    + r"""
void native_free(void *p) { free(p); }

static void init_gpt2_cp_to_byte(int16_t cp_to_byte[512]) {
    for (int i = 0; i < 512; i++) cp_to_byte[i] = -1;
    int used[256] = {0};
    for (int b = 33; b <= 126; b++)  { cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    for (int b = 161; b <= 172; b++) { cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    for (int b = 174; b <= 255; b++) { cp_to_byte[b] = (int16_t)b; used[b] = 1; }
    int n = 0;
    for (int b = 0; b < 256; b++) if (!used[b]) cp_to_byte[256 + n++] = (int16_t)b;
}

static inline int is_u2581(const uint8_t *p) {
    return p[0] == 0xE2 && p[1] == 0x96 && p[2] == 0x81;
}

static inline void mark_join(BoundaryRules *rules, uint8_t left, uint8_t right) {
    rules->can_join[left][right >> 5] |= 1u << (right & 31);
}

/* Any merge crossing a cut must have these adjacent source bytes, even when
   both operands are composite. Either spelling of U+2581 can occur in input. */
static inline void record_boundary(BoundaryRules *rules, const uint8_t *a, int na, const uint8_t *b, int nb) {
    uint8_t left = a[na - 1], right = b[0];
    int left_space = na >= 3 && is_u2581(a + na - 3);
    int right_space = nb >= 3 && is_u2581(b);
    mark_join(rules, left, right);
    if (left_space) mark_join(rules, ' ', right);
    if (right_space) mark_join(rules, left, ' ');
    if (left_space && right_space) mark_join(rules, ' ', ' ');
}

static inline int is_gemma_byte_token(const uint8_t *s, size_t len, uint8_t *byte_out) {
    if (len == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>' && s[3] <= 'F' && s[4] <= 'F') {
        int h0 = hex_val(s[3]), h1 = hex_val(s[4]);
        if (h0 >= 0 && h1 >= 0) { *byte_out = (uint8_t)((h0 << 4) | h1); return 1; }
    }
    return 0;
}

void bpe_free(BpeTables *t) {
    if (!t) return;
    free(t->vocab); free(t->vocab_blob); free(t->merges); free(t->added); free(t);
}

typedef int (*JsonSymbol)(const uint8_t *, size_t *, size_t, const int16_t *, uint8_t *, size_t);

typedef struct {
    JsonSymbol parse;
    const uint8_t *buf; size_t start; size_t end; int mode; const int16_t *cp_to_byte;
    VocabSlot *items; uint32_t n_items; uint8_t *blob; uint32_t blob_len; uint32_t expected;
    int32_t byte_ids[256]; int32_t ascii_sym[128]; int32_t u2581_id; int rc;
} VocabJob;

static void *vocab_parse_worker(void *arg) {
    VocabJob *j = (VocabJob *)arg;
    for (int i = 0; i < 256; i++) j->byte_ids[i] = -1;
    for (int i = 0; i < 128; i++) j->ascii_sym[i] = -1;
    j->u2581_id = -1;
    uint32_t parsed = 0;
    size_t blob_cap = j->end - j->start;
    j->items = calloc(j->expected ? j->expected : 1, sizeof(*j->items));
    j->blob = malloc(blob_cap ? blob_cap : 1);
    if (!j->items || !j->blob) { j->rc = -1; return NULL; }
    size_t p = j->start;
    while (p < j->end) {
        skip_ws(j->buf, &p, j->end);
        if (p >= j->end || j->buf[p] == '}') break;
        if (j->buf[p] == ',') { p++; skip_ws(j->buf, &p, j->end); }
        if (p >= j->end || j->buf[p] == '}') break;
        if (j->buf[p] != '"' || parsed == j->expected) { j->rc = -2; return NULL; }
        p++;
        /* Unescaping never expands the JSON bytes, so parse into the final slice. */
        uint8_t *raw_tok = j->blob + j->blob_len;
        size_t room = blob_cap - j->blob_len;
        if (room > 2048) room = 2048;
        int rlen = j->parse(j->buf, &p, j->end, j->cp_to_byte, raw_tok, room);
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
        parsed++;
        if (rlen < 0) continue;
        if (j->mode == 2) {
            uint8_t bv = 0;
            if (is_gemma_byte_token(raw_tok, (size_t)rlen, &bv)) { j->byte_ids[bv] = tid; continue; }
            if (rlen == 3 && is_u2581(raw_tok)) {
                j->u2581_id = tid; j->ascii_sym[' '] = tid;
            } else if (rlen == 1 && raw_tok[0] < 128 && raw_tok[0] != ' ') {
                j->ascii_sym[raw_tok[0]] = tid;
            }
        } else if (rlen == 1) {
            j->byte_ids[raw_tok[0]] = tid;
        }
        if ((uint32_t)rlen > UINT32_MAX - j->blob_len || (size_t)rlen > blob_cap - j->blob_len) {
            j->rc = -6; return NULL;
        }
        j->items[j->n_items++] = (VocabSlot){ (uint32_t)fast_hash(raw_tok, (size_t)rlen), j->blob_len, (uint16_t)rlen, 1, tid };
        j->blob_len += (uint32_t)rlen;
    }
    j->rc = parsed == j->expected ? 0 : -7;
    return NULL;
}

typedef struct {
    JsonSymbol parse;
    const BpeTables *t; const uint8_t *buf; size_t start; size_t end; uint32_t start_rank;
    MergeSlot *items; uint32_t n_items; uint32_t expected;
    BoundaryRules rules;
    int rc;
} MergeJob;

static inline int32_t merge_operand(const BpeTables *t, const uint8_t *p, size_t len) {
    /* These entries still hold -1 for absent symbols until init_gemma_pairs.
       A literal space and the normalizer's replacement have distinct spellings. */
    if (t->mode == 2) {
        if (len == 1 && *p < 128 && *p != ' ') return t->ascii_sym[*p];
        if (len == 3 && is_u2581(p)) return t->u2581_id;
    } else if (len == 1) return t->byte_ids[*p];
    return vocab_lookup(t, p, len, fast_hash(p, len));
}

static void *merge_parse_worker(void *arg) {
    MergeJob *j = (MergeJob *)arg;
    const BpeTables *t = j->t;
    j->items = calloc(j->expected ? j->expected : 1, sizeof(*j->items));
    if (!j->items) { j->rc = -1; return NULL; }
    size_t p = j->start;
    uint32_t parsed = 0;
    enum { PART_LIMIT = 1024 };
    uint8_t joined[2 * PART_LIMIT];
    while (p < j->end) {
        skip_ws(j->buf, &p, j->end);
        if (p >= j->end || j->buf[p] == ']') break;
        if (j->buf[p] == ',') { p++; skip_ws(j->buf, &p, j->end); }
        if (p >= j->end || j->buf[p] == ']') break;
        if (parsed == j->expected) { j->rc = -9; return NULL; }
        uint32_t rank = j->start_rank + parsed++;
        int len1 = -1, pair_array = j->buf[p] == '[';
        if (pair_array) {
            p++; skip_ws(j->buf, &p, j->end);
            if (p >= j->end || j->buf[p] != '"') { j->rc = -2; return NULL; }
            p++;
            len1 = j->parse(j->buf, &p, j->end, t->cp_to_byte, joined, PART_LIMIT);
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
            uint8_t tmp_q[PART_LIMIT + 1];
            size_t seg1 = sp_pos - s_start;
            if (seg1 < sizeof(tmp_q)) {
                memcpy(tmp_q, j->buf + s_start, seg1); tmp_q[seg1] = '"';
                size_t z = 0;
                len1 = j->parse(tmp_q, &z, seg1 + 1, t->cp_to_byte, joined, PART_LIMIT);
            }
            p = sp_pos + 1;
        } else { j->rc = -8; return NULL; }

        uint8_t *part2 = joined + (len1 > 0 ? len1 : 0);
        int len2 = j->parse(j->buf, &p, j->end, t->cp_to_byte, part2, PART_LIMIT);
        if (len2 == -1) { j->rc = -5; return NULL; }
        if (pair_array) {
            skip_ws(j->buf, &p, j->end);
            if (p >= j->end || j->buf[p] != ']') { j->rc = -7; return NULL; }
            p++;
        }
        if (len1 <= 0 || len2 <= 0) continue;
        uint8_t b1, b2;
        int bf1 = t->mode == 2 && is_gemma_byte_token(joined, len1, &b1);
        int bf2 = t->mode == 2 && is_gemma_byte_token(part2, len2, &b2);
        int32_t id1 = bf1 ? t->byte_ids[b1] : merge_operand(t, joined, len1);
        int32_t id2 = bf2 ? t->byte_ids[b2] : merge_operand(t, part2, len2);
        if (id1 < 0 || id2 < 0) continue;
        /* A literal spelling of a byte token can itself be a merge result. */
        uint8_t byte;
        int32_t id_out = t->mode == 2 && is_gemma_byte_token(joined, len1 + len2, &byte)
            ? t->byte_ids[byte] : vocab_lookup(t, joined, len1 + len2, fast_hash(joined, len1 + len2));
        if (id_out < 0) continue;
        if (t->mode == 2) {
            if (bf1 || bf2) j->rules.has_bf_merge = 1;
            else record_boundary(&j->rules, joined, len1, part2, len2);
        }
        j->items[j->n_items++] = (MergeSlot){ ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2, rank, id_out };
    }
    j->rc = parsed == j->expected ? 0 : -9;
    return NULL;
}

static void init_gemma_pairs(BpeTables *t) {
    /* Never split a UTF-8 codepoint. Keep runs of letters intact so the
       scalar and vector scanners need only examine their outside edges. */
    for (int i = 0; i < 256; i++) {
        t->rules.can_join[i][4] = UINT32_MAX;
        t->rules.can_join[i][5] = UINT32_MAX;
    }
    for (int a = 0; a < 128; a++)
        if (t->ascii_sym[a] < 0) t->ascii_sym[a] = t->byte_ids[a];
    for (int a = 0; a < 128; a++) {
        for (int b = 0; b < 128; b++) {
            if ((unsigned)((a | 32) - 'a') < 26 && (unsigned)((b | 32) - 'a') < 26)
                mark_join(&t->rules, a, b);
            t->initial[a][b] = merge_candidate(t, t->ascii_sym[a], t->ascii_sym[b]);
        }
    }
}

static int valid_json_plan(
    size_t len, const size_t *starts, const size_t *ends, const uint32_t *counts, uint32_t parts
) {
    if (!starts || !ends || !counts || parts == 0 || parts > 16) return 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < parts; i++) {
        if (starts[i] > ends[i] || ends[i] > len) return 0;
        total += counts[i];
        if (counts[i] > ends[i] - starts[i] || total > UINT32_MAX) return 0;
    }
    return 1;
}

size_t table_capacity(size_t count) {
    if (count > SIZE_MAX / 2) return 0;
    size_t need = count * 2, cap = 16;
    while (cap < need) {
        if (cap > SIZE_MAX / 2 || cap > UINT32_MAX) return 0;
        cap <<= 1;
    }
    return cap;
}

// Use the caller for part zero. Every phase joins even after a partial launch.
static int run_parts(void *jobs, size_t stride, uint32_t parts, void *(*work)(void *)) {
    pthread_t threads[16];
    uint32_t k = 1;
    for (; k < parts; k++) {
        if (pthread_create(&threads[k], NULL, work, (uint8_t *)jobs + k * stride) != 0) break;
    }
    if (k == parts) work(jobs);
    for (uint32_t i = 1; i < k; i++) pthread_join(threads[i], NULL);
    return k == parts;
}

typedef struct {
    BpeTables *t;
    VocabSlot *vocab;
    MergeSlot *merges;
    void *scatter;
    uint32_t count, blob_off, parts, mask, bits;
    uint32_t cursor[16], begin, end;
    uint64_t last_slot;
} BucketJob;

static inline uint32_t bucket_for(const BucketJob *j, uint64_t hash) {
    return ((hash & j->mask) * j->parts) >> j->bits;
}

static void *bucket_histogram(void *arg) {
    BucketJob *j = arg;
    for (uint32_t i = 0; i < j->count; i++) {
        uint64_t h = j->vocab ? j->vocab[i].hash : mix64(j->merges[i].pair);
        j->cursor[bucket_for(j, h)]++;
    }
    return NULL;
}

static void *bucket_scatter(void *arg) {
    BucketJob *j = arg;
    if (j->vocab) {
        VocabSlot *out = j->scatter;
        for (uint32_t i = 0; i < j->count; i++) {
            VocabSlot item = j->vocab[i];
            item.offset += j->blob_off;
            out[j->cursor[bucket_for(j, item.hash)]++] = item;
        }
    } else {
        MergeSlot *out = j->scatter;
        for (uint32_t i = 0; i < j->count; i++) {
            MergeSlot item = j->merges[i];
            out[j->cursor[bucket_for(j, mix64(item.pair))]++] = item;
        }
    }
    return NULL;
}

// A probe cannot cross into another writer's range. Compact spills in place
// for ordered replay after all writers have joined, including wraparound.
static void *bucket_insert(void *arg) {
    BucketJob *j = arg;
    uint32_t spill = j->begin;
    if (j->vocab) {
        VocabSlot *src = j->scatter, *dst = j->t->vocab;
        for (uint32_t i = j->begin; i < j->end; i++) {
            uint32_t slot = (uint32_t)src[i].hash & j->mask;
            while (dst[slot].used && slot != j->last_slot) slot = (slot + 1) & j->mask;
            if (dst[slot].used) src[spill++] = src[i];
            else dst[slot] = src[i];
        }
    } else {
        MergeSlot *src = j->scatter, *dst = j->t->merges;
        for (uint32_t i = j->begin; i < j->end; i++) {
            uint64_t pair = src[i].pair;
            uint32_t slot = (uint32_t)mix64(pair) & j->mask;
            while (dst[slot].rank && dst[slot].pair != pair && slot != j->last_slot) slot = (slot + 1) & j->mask;
            if (!dst[slot].rank) dst[slot] = src[i];
            else if (dst[slot].pair != pair) src[spill++] = src[i];
        }
    }
    j->end = spill;
    return NULL;
}

static int insert_table(BpeTables *t, BucketJob *jobs, uint32_t parts, uint32_t count, size_t cap) {
    if (!count) return 1;
    uint32_t bits = 0;
    for (size_t n = cap; n > 1; n >>= 1) bits++;
    for (uint32_t k = 0; k < parts; k++) {
        jobs[k].t = t; jobs[k].parts = parts;
        jobs[k].mask = (uint32_t)(cap - 1); jobs[k].bits = bits;
    }
    if (parts == 1) {
        jobs->scatter = jobs->vocab ? (void *)jobs->vocab : (void *)jobs->merges;
        jobs->end = count; jobs->last_slot = UINT64_MAX;
        bucket_insert(jobs);
        return 1;
    }
    if (!run_parts(jobs, sizeof(*jobs), parts, bucket_histogram)) return 0;
    void *scatter = calloc(count, jobs->vocab ? sizeof(VocabSlot) : sizeof(MergeSlot));
    if (!scatter) return 0;
    // Prefix in parser order, so equal keys always encounter the first rank first.
    uint32_t offset = 0;
    for (uint32_t b = 0; b < parts; b++) {
        jobs[b].scatter = scatter;
        jobs[b].begin = offset;
        for (uint32_t k = 0; k < parts; k++) {
            uint32_t n = jobs[k].cursor[b];
            jobs[k].cursor[b] = offset;
            offset += n;
        }
        jobs[b].end = offset;
        jobs[b].last_slot = ((uint64_t)(b + 1) * cap - 1) / parts;
    }
    int ok = run_parts(jobs, sizeof(*jobs), parts, bucket_scatter)
          && run_parts(jobs, sizeof(*jobs), parts, bucket_insert);
    if (ok) {
        for (uint32_t b = 0; b < parts; b++) {
            if (jobs[b].begin == jobs[b].end) continue;
            jobs[b].last_slot = UINT64_MAX;
            bucket_insert(&jobs[b]);
        }
    }
    free(scatter);
    return ok;
}

static int build_vocab(BpeTables *t, const VocabJob *vjobs, uint32_t v_parts) {
    BucketJob jobs[16] = {0};
    uint32_t total_items = 0, total_blob = 0;
    for (uint32_t k = 0; k < v_parts; k++) {
        if (vjobs[k].rc || vjobs[k].blob_len > UINT32_MAX - total_blob) return 0;
        jobs[k].vocab = vjobs[k].items; jobs[k].count = vjobs[k].n_items;
        jobs[k].blob_off = total_blob;
        total_items += vjobs[k].n_items; total_blob += vjobs[k].blob_len;
        t->vocab_count += vjobs[k].expected;
        for (int b = 0; b < 256; b++) if (vjobs[k].byte_ids[b] >= 0) t->byte_ids[b] = vjobs[k].byte_ids[b];
        for (int b = 0; b < 128; b++) if (vjobs[k].ascii_sym[b] >= 0) t->ascii_sym[b] = vjobs[k].ascii_sym[b];
        if (vjobs[k].u2581_id >= 0) t->u2581_id = vjobs[k].u2581_id;
    }
    for (int b = 0; b < 256; b++) if (t->byte_ids[b] < 0) return 0;
    if (t->mode == 2 && t->u2581_id < 0) return 0;

    size_t vcap = table_capacity(total_items);
    if (!vcap || vcap > SIZE_MAX / sizeof(VocabSlot)) return 0;
    t->vocab = calloc(vcap, sizeof(VocabSlot));
    t->vocab_blob = malloc(total_blob ? total_blob : 1);
    if (!t->vocab || !t->vocab_blob) return 0;
    t->vocab_mask = (uint32_t)(vcap - 1);
    for (uint32_t k = 0; k < v_parts; k++) {
        memcpy(t->vocab_blob + jobs[k].blob_off, vjobs[k].blob, vjobs[k].blob_len);
    }
    return insert_table(t, jobs, v_parts, total_items, vcap);
}

static int build_merges(BpeTables *t, const MergeJob *mjobs, uint32_t m_parts) {
    BucketJob jobs[16] = {0};
    uint32_t total_merges = 0;
    for (uint32_t k = 0; k < m_parts; k++) {
        if (mjobs[k].rc) return 0;
        jobs[k].merges = mjobs[k].items; jobs[k].count = mjobs[k].n_items;
        total_merges += mjobs[k].n_items;
        if (t->mode == 2) {
            for (int a = 0; a < 256; a++) for (int b = 0; b < 8; b++)
                t->rules.can_join[a][b] |= mjobs[k].rules.can_join[a][b];
            t->rules.has_bf_merge |= mjobs[k].rules.has_bf_merge;
        }
    }
    size_t mcap = table_capacity(total_merges);
    if (!mcap || mcap > SIZE_MAX / sizeof(MergeSlot)) return 0;
    t->merges = calloc(mcap, sizeof(MergeSlot));
    if (!t->merges) return 0;
    t->merge_mask = (uint32_t)(mcap - 1);
    return insert_table(t, jobs, m_parts, total_merges, mcap);
}

BpeTables *bpe_create_from_json_plan(
    JsonSymbol parse,
    const uint8_t *vocab_json, size_t vocab_json_len,
    const uint8_t *merges_json, size_t merges_json_len,
    const uint8_t *special_first2, uint32_t n_special2,
    const uint8_t *special_single, uint32_t n_special1,
    const uint8_t *added_bytes, const uint16_t *added_lens, const int32_t *added_ids, uint32_t n_added,
    uint8_t all_simple_added, int mode, int pat_kind, int ignore_merges, int has_nfc,
    const uint8_t *bmp_table, const AstralRun *astral_runs, uint32_t n_astral_runs,
    uint32_t *out_vocab_count,
    const size_t *v_starts, const size_t *v_ends, const uint32_t *v_counts, uint32_t v_parts,
    const size_t *m_starts, const size_t *m_ends, const uint32_t *m_counts, uint32_t m_parts
) {
    if (!parse || !vocab_json || !merges_json ||
        !valid_json_plan(vocab_json_len, v_starts, v_ends, v_counts, v_parts) ||
        !valid_json_plan(merges_json_len, m_starts, m_ends, m_counts, m_parts)) return NULL;
    BpeTables *t = (BpeTables *)calloc(1, sizeof(BpeTables));
    if (!t) return NULL;
    t->mode = mode; t->pat_kind = pat_kind; t->ignore_merges = ignore_merges; t->has_nfc = has_nfc;
    t->bmp_table = bmp_table; t->astral_runs = astral_runs; t->n_astral_runs = n_astral_runs;
    t->single_first_byte = -1; t->u2581_id = -1;
    init_gpt2_cp_to_byte(t->cp_to_byte);
    for (int i = 0; i < 256; i++) t->byte_ids[i] = -1;
    for (int i = 0; i < 128; i++) t->ascii_sym[i] = -1;
    for (uint32_t i = 0; i < ADDED_4B_BUCKETS; i++) t->added_4b_head[i] = -1;
    for (uint32_t i = 0; i < 256; i++) t->added_short_head[i] = -1;
    VocabJob vjobs[16] = {0};
    for (uint32_t k = 0; k < v_parts; k++) {
        vjobs[k].parse = parse;
        vjobs[k].buf = vocab_json; vjobs[k].start = v_starts[k]; vjobs[k].end = v_ends[k];
        vjobs[k].mode = mode; vjobs[k].cp_to_byte = t->cp_to_byte; vjobs[k].expected = v_counts[k];
    }
    int ok = run_parts(vjobs, sizeof(*vjobs), v_parts, vocab_parse_worker) && build_vocab(t, vjobs, v_parts);
    for (uint32_t k = 0; k < v_parts; k++) { free(vjobs[k].items); free(vjobs[k].blob); }
    if (!ok) { bpe_free(t); return NULL; }

    MergeJob *mjobs = calloc(m_parts, sizeof(*mjobs));
    if (!mjobs) { bpe_free(t); return NULL; }
    uint64_t rank_acc = 1;
    for (uint32_t k = 0; k < m_parts; k++) {
        mjobs[k].parse = parse;
        mjobs[k].t = t; mjobs[k].buf = merges_json; mjobs[k].start = m_starts[k];
        mjobs[k].end = m_ends[k]; mjobs[k].expected = m_counts[k];
        mjobs[k].start_rank = (uint32_t)rank_acc; rank_acc += m_counts[k];
    }
    ok = run_parts(mjobs, sizeof(*mjobs), m_parts, merge_parse_worker) && build_merges(t, mjobs, m_parts);
    for (uint32_t k = 0; k < m_parts; k++) free(mjobs[k].items);
    free(mjobs);
    if (!ok) { bpe_free(t); return NULL; }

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
    if (mode == 2) init_gemma_pairs(t);
    if (out_vocab_count) *out_vocab_count = t->vocab_count;
    return t;
}
"""
)

# ---------------------------------------------------------------------------
# Shared Hot-Encoder Skeleton (32-byte 32K L2 HotCache + 2K LongCache + Worker)
# ---------------------------------------------------------------------------

_C_ENCODE_SHARED = (
    _C_COMMON_HDR
    + r"""
#include <stdatomic.h>

#define HOT_SLOTS  32768u
#define HOT_MASK   (HOT_SLOTS - 1u)
#define LONG_SLOTS 2048u
#define LONG_MASK  (LONG_SLOTS - 1u)

/* 32 bytes exact -> 32768 slots = 1.0 MiB L2-resident (2 slots per 64B cache line). */
typedef struct {
    uint64_t hash;
    uint8_t byte_len;
    uint8_t n_ids;
    uint8_t bytes[14];
    int32_t ids[2];
} HotCacheSlot;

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
#define MEMO_PROBES 8u

typedef struct {
    MemoSlot *slots;
    uint32_t mask;
} SharedMemo;

#define SHORT_PIECE 24
_Static_assert(SHORT_PIECE <= 32, "active edges must fit a uint32_t");

typedef struct {
    uint32_t rank;
    int32_t replacement;
    int16_t previous, next;
} Edge;

typedef struct { int32_t previous, next; uint32_t generation; } Neighbor;
typedef struct { uint64_t key; uint32_t generation; int32_t replacement; } HeapItem;

typedef struct {
    HotCacheSlot hot[HOT_SLOTS];
    LongCacheSlot lng[LONG_SLOTS];
    SharedMemo *shared;
    int32_t short_syms[SHORT_PIECE];
    int32_t *syms;
    Neighbor *links;
    HeapItem *heap;
    size_t capacity;
} ThreadCache;

static void free_thread_cache(ThreadCache *tc) {
    if (tc) free(tc->syms);
    free(tc);
}

static inline int32_t *piece_symbols(ThreadCache *tc, size_t len) {
    if (len <= SHORT_PIECE) return tc->short_syms;
    if (len > INT32_MAX) return NULL;
    if (len > tc->capacity) {
        /* Each accepted heap entry removes one symbol and adds at most two
           edges, so the number queued can never reach twice the input length. */
        size_t stride = sizeof(int32_t) + sizeof(Neighbor) + 2 * sizeof(HeapItem);
        size_t cap = 32;
        while (cap < len) {
            if (cap > SIZE_MAX / stride / 2) return NULL;
            cap *= 2;
        }
        int32_t *buf = malloc(cap * stride);
        if (!buf) return NULL;
        free(tc->syms);
        tc->syms = buf;
        tc->links = (Neighbor *)(buf + cap);
        tc->heap = (HeapItem *)(tc->links + cap);
        tc->capacity = cap;
    }
    return tc->syms;
}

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

static inline void store_hot(HotCacheSlot *slot, const uint8_t *p, size_t len, uint64_t h,
                             const int32_t *ids, int n) {
    slot->hash = h;
    slot->byte_len = (uint8_t)len;
    slot->n_ids = (uint8_t)n;
    memcpy(slot->bytes, p, len);
    memcpy(slot->ids, ids, (size_t)n * sizeof(*ids));
}

static inline void store_private(
    ThreadCache *tc, const uint8_t *p, size_t len, uint64_t h, const int32_t *ids, int n
) {
    if (len <= sizeof(tc->hot[0].bytes) && n <= 2) {
        store_hot(&tc->hot[(uint32_t)h & HOT_MASK], p, len, h, ids, n);
    } else if (len <= sizeof(tc->lng[0].bytes) && n <= 6) {
        LongCacheSlot *slot = &tc->lng[(uint32_t)h & LONG_MASK];
        slot->hash = h;
        slot->byte_len = (uint16_t)len;
        slot->n_ids = (uint16_t)n;
        memcpy(slot->bytes, p, len);
        memcpy(slot->ids, ids, (size_t)n * sizeof(*ids));
    }
}

static inline int __attribute__((always_inline)) read_hot(const HotCacheSlot *hot, int32_t *out, size_t max_out) {
    if (max_out && hot->n_ids) out[0] = hot->ids[0];
    if (max_out >= 2 && hot->n_ids == 2) out[1] = hot->ids[1];
    return hot->n_ids;
}

static inline int long_cache_find(
    ThreadCache *tc, const uint8_t *p, size_t len, uint64_t h, int32_t *out, size_t max_out
) {
    if (len <= sizeof(tc->lng[0].bytes)) {
        const LongCacheSlot *slot = &tc->lng[(uint32_t)h & LONG_MASK];
        if (slot->hash == h && slot->byte_len == len && memcmp(slot->bytes, p, len) == 0)
            return copy_cached_ids(out, max_out, slot->ids, slot->n_ids);
    }
    const MemoSlot *slot = memo_find(tc->shared, p, len, h, out, max_out);
    if (!slot) return -1;
    store_private(tc, p, len, h, slot->ids, slot->n_ids);
    return slot->n_ids;
}

static inline int piece_cache_find(
    ThreadCache *tc, const uint8_t *p, size_t len, uint64_t h, int32_t *out, size_t max_out
) {
    if (len <= sizeof(tc->hot[0].bytes)) {
        const HotCacheSlot *hot = &tc->hot[(uint32_t)h & HOT_MASK];
        if (hot->hash == h && hot->byte_len == len && memcmp(hot->bytes, p, len) == 0)
            return read_hot(hot, out, max_out);
    }
    return long_cache_find(tc, p, len, h, out, max_out);
}

static inline void piece_cache_store(
    ThreadCache *tc, const uint8_t *p, size_t len, uint64_t h, const int32_t *ids, int n
) {
    store_private(tc, p, len, h, ids, n);
    memo_publish(tc->shared, p, len, h, ids, n);
}

static inline InitialMerge first_edge(const BpeTables *t, const uint8_t *ascii, const int32_t *syms, int i) {
    if (ascii) return t->initial[ascii[i]][ascii[i + 1]];
    return merge_candidate(t, syms[i], syms[i + 1]);
}

static inline void set_edge(Edge *edges, uint32_t *active, int i, InitialMerge m) {
    edges[i].rank = m.rank;
    edges[i].replacement = m.replacement;
    if (m.rank) *active |= 1u << i;
    else *active &= ~(1u << i);
}

static int merge_short(const BpeTables *t, const uint8_t *ascii, int32_t *syms, int n,
                       int32_t *out_ids, size_t max_out) {
    Edge edges[SHORT_PIECE];
    uint32_t active = 0;
    for (int i = 0; i < n - 1; i++) {
        edges[i].previous = i - 1;
        edges[i].next = i + 1;
        set_edge(edges, &active, i, first_edge(t, ascii, syms, i));
    }
    edges[n - 1].next = -1;
    while (active) {
        /* Original indices stay ordered. A tie keeps the leftmost candidate. */
        int i = __builtin_ctz(active);
        for (uint32_t bits = active & (active - 1); bits; bits &= bits - 1) {
            int k = __builtin_ctz(bits);
            if (edges[k].rank < edges[i].rank) i = k;
        }
        int j = edges[i].next, prev = edges[i].previous, next = edges[j].next;
        syms[i] = edges[i].replacement;
        edges[i].next = next;
        active &= ~((1u << i) | (1u << j));
        if (prev >= 0) set_edge(edges, &active, prev, merge_candidate(t, syms[prev], syms[i]));
        if (next >= 0) {
            edges[next].previous = i;
            set_edge(edges, &active, i, merge_candidate(t, syms[i], syms[next]));
        }
    }
    int count = 0;
    for (int i = 0; i >= 0; i = edges[i].next) {
        if ((size_t)count < max_out) out_ids[count] = syms[i];
        count++;
    }
    return count;
}

static inline void heap_push(HeapItem *heap, size_t *size, int pos, uint32_t generation, InitialMerge m) {
    if (!m.rank) return;
    uint64_t key = ((uint64_t)m.rank << 32) | (uint32_t)pos;
    size_t i = (*size)++;
    while (i > 0) {
        size_t parent = (i - 1) >> 1;
        if (heap[parent].key <= key) break;
        heap[i] = heap[parent];
        i = parent;
    }
    heap[i] = (HeapItem){key, generation, m.replacement};
}

static inline HeapItem heap_pop(HeapItem *heap, size_t *size) {
    HeapItem top = heap[0];
    size_t n = --(*size);
    HeapItem last = heap[n];
    size_t i = 0;
    while (i * 2 + 1 < n) {
        size_t child = i * 2 + 1;
        if (child + 1 < n && heap[child + 1].key < heap[child].key) child++;
        if (last.key <= heap[child].key) break;
        heap[i] = heap[child];
        i = child;
    }
    heap[i] = last;
    return top;
}

static int bpe_merge_syms(const BpeTables *t, ThreadCache *tc, const uint8_t *ascii, int32_t *syms,
                          int n, int32_t *out_ids, size_t max_out) {
    if (n <= 0) return 0;
    if (n == 1) { if (max_out > 0) out_ids[0] = syms[0]; return 1; }
    if (n <= SHORT_PIECE) return merge_short(t, ascii, syms, n, out_ids, max_out);

    Neighbor *links = tc->links;
    HeapItem *heap = tc->heap;
    size_t size = 0;
    for (int i = 0; i < n - 1; i++) {
        links[i] = (Neighbor){i - 1, i + 1, 0};
        heap_push(heap, &size, i, 0, first_edge(t, ascii, syms, i));
    }
    links[n - 1] = (Neighbor){n - 2, -1, 0};
    while (size) {
        HeapItem top = heap_pop(heap, &size);
        int i = (int)(uint32_t)top.key;
        if (top.generation != links[i].generation) continue;
        int j = links[i].next, prev = links[i].previous, next = links[j].next;
        syms[i] = top.replacement;
        links[i].next = next;
        links[i].generation++;
        links[j].generation++;
        if (prev >= 0) {
            links[prev].generation++;
            heap_push(heap, &size, prev, links[prev].generation, merge_candidate(t, syms[prev], syms[i]));
        }
        if (next >= 0) {
            links[next].previous = i;
            heap_push(heap, &size, i, links[i].generation, merge_candidate(t, syms[i], syms[next]));
        }
    }
    int count = 0;
    for (int i = 0; i >= 0; i = links[i].next) {
        if ((size_t)count < max_out) out_ids[count] = syms[i];
        count++;
    }
    return count;
}

static inline int grow_tok_buf(int32_t **buf, uint64_t *cap, uint64_t needed) {
    if (needed <= *cap) return 0;
    uint64_t nc = (*cap) ? (*cap) : 1024u;
    while (nc < needed) {
        if (nc > SIZE_MAX / 2) return -1;
        nc *= 2u;
    }
    if (nc > SIZE_MAX / sizeof(int32_t)) return -1;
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

#define TILES_PER_SHARD 16u

typedef struct {
    int32_t *tokens;
    uint64_t n_tokens, capacity;
    FallbackDoc *fallbacks;
    uint32_t n_fallbacks, n_valid;
    size_t fb_capacity;
} TileOutput;

typedef struct EncodeJob EncodeJob;
typedef struct {
    const BpeTables *t;
    const ChunkDesc *chunks;
    uint32_t n_chunks, n_jobs;
    SharedMemo *shared;
    uint64_t tok_limit;
    int64_t post_eos_cap;
    int append_eos;
    int32_t eos_id;
    EncodeJob *jobs;
    pthread_mutex_t lock;
    _Atomic int error;
} EncodePool;

struct EncodeJob {
    EncodePool *pool;
    uint32_t g_start, n_docs, *doc_lens;
    uint32_t head, tail, tile_size, stolen;
    TileOutput main, suffix[TILES_PER_SHARD];
};

typedef struct {
    uint64_t tokens_ptr; uint64_t n_tokens; uint64_t doc_lens_ptr;
    uint32_t n_docs; uint32_t n_valid_docs; uint32_t g_start; uint32_t n_fallbacks; uint64_t fallbacks_ptr;
} EncodeShardOut;
"""
)

_C_ENCODE_DRIVER_TAIL = r"""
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
    if (doc_toks >= DOC_FALLBACK_SENTINEL) return -1;
    *out_doc_len = (uint32_t)doc_toks;
    return 0;
}

static int reserve_fallbacks(TileOutput *out, uint32_t count) {
    if (count <= out->fb_capacity) return 0;
    size_t cap = out->fb_capacity ? out->fb_capacity : 64;
    while (cap < count) {
        if (cap > SIZE_MAX / 2) return -1;
        cap *= 2;
    }
    if (cap > SIZE_MAX / sizeof(FallbackDoc)) return -1;
    FallbackDoc *items = realloc(out->fallbacks, cap * sizeof(*items));
    if (!items) return -1;
    out->fallbacks = items;
    out->fb_capacity = cap;
    return 0;
}

static int encode_tile(EncodeJob *j, ThreadCache *tc, uint32_t begin, uint32_t end, TileOutput *out) {
    const EncodePool *pool = j->pool;
    uint32_t lo = 0, hi = pool->n_chunks;
    while (lo + 1 < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (pool->chunks[mid].global_doc_start <= begin) lo = mid;
        else hi = mid;
    }
    uint32_t ck = lo;
    for (uint32_t gd = begin; gd < end; gd++) {
        while (ck + 1 < pool->n_chunks && gd >= pool->chunks[ck + 1].global_doc_start) ck++;
        const ChunkDesc *c = &pool->chunks[ck];
        uint32_t rd = gd - c->global_doc_start, ld = gd - j->g_start;
        if (c->valid_bitmap) {
            int64_t idx = c->bit_offset + rd;
            if (!((c->valid_bitmap[idx >> 3] >> (idx & 7)) & 1)) continue;
        }
        uint64_t b0 = c->off64 ? (uint64_t)c->off64[rd] : (uint32_t)c->off32[rd];
        uint64_t b1 = c->off64 ? (uint64_t)c->off64[rd + 1] : (uint32_t)c->off32[rd + 1];
        if (b0 == b1) continue;
        uint32_t dlen = 0;
        int rc = encode_doc_direct(pool->t, tc, c->str_bytes + b0, (size_t)(b1 - b0), pool->tok_limit,
            pool->append_eos, pool->eos_id, pool->post_eos_cap,
            &out->tokens, &out->capacity, &out->n_tokens, &dlen);
        if (rc < 0) return -2;
        if (rc == 1) {
            if (reserve_fallbacks(out, out->n_fallbacks + 1)) return -3;
            out->fallbacks[out->n_fallbacks++] = (FallbackDoc){gd, ck, rd};
            j->doc_lens[ld] = DOC_FALLBACK_SENTINEL;
        } else {
            j->doc_lens[ld] = dlen;
            out->n_valid += dlen > 0;
        }
    }
    return 0;
}

/* An owner appends directly to its final Arrow buffer. Only unclaimed tails
   can be stolen, so joining requires copying just those suffixes, in reverse
   claim order. The lock covers range assignment, never encoding. */
static void *encode_worker(void *arg) {
    EncodeJob *owner = arg;
    EncodePool *pool = owner->pool;
    ThreadCache *tc = calloc(1, sizeof(*tc));
    if (!tc) { atomic_store(&pool->error, -1); return NULL; }
    tc->shared = pool->shared;
    while (!atomic_load(&pool->error)) {
        EncodeJob *j = owner;
        TileOutput *out;
        uint32_t begin, end;
        pthread_mutex_lock(&pool->lock);
        if (j->head == j->tail) {
            for (uint32_t i = 0; i < pool->n_jobs; i++) {
                EncodeJob *other = &pool->jobs[i];
                if (other->tail - other->head > j->tail - j->head) j = other;
            }
            if (j == owner) { pthread_mutex_unlock(&pool->lock); break; }
            end = j->tail;
            begin = end - j->head > j->tile_size ? end - j->tile_size : j->head;
            j->tail = begin;
            out = &j->suffix[j->stolen++];
        } else {
            begin = j->head;
            end = j->tail - begin > j->tile_size ? begin + j->tile_size : j->tail;
            j->head = end;
            out = &j->main;
        }
        pthread_mutex_unlock(&pool->lock);
        int rc = encode_tile(j, tc, begin, end, out);
        if (rc) atomic_store(&pool->error, rc);
    }
    free_thread_cache(tc);
    return NULL;
}

static int join_suffixes(EncodeJob *j) {
    TileOutput *out = &j->main;
    for (uint32_t i = j->stolen; i > 0; i--) {
        TileOutput *part = &j->suffix[i - 1];
        if (part->n_tokens) {
            if (part->n_tokens > UINT64_MAX - out->n_tokens ||
                grow_tok_buf(&out->tokens, &out->capacity, out->n_tokens + part->n_tokens)) return -1;
            memcpy(out->tokens + out->n_tokens, part->tokens, part->n_tokens * sizeof(*out->tokens));
            out->n_tokens += part->n_tokens;
        }
        if (part->n_fallbacks) {
            if (reserve_fallbacks(out, out->n_fallbacks + part->n_fallbacks)) return -1;
            memcpy(out->fallbacks + out->n_fallbacks, part->fallbacks, part->n_fallbacks * sizeof(*out->fallbacks));
            out->n_fallbacks += part->n_fallbacks;
        }
        out->n_valid += part->n_valid;
        free(part->tokens);
        free(part->fallbacks);
        j->stolen--;
    }
    return 0;
}

int bpe_encode_chunks_parallel(
    const BpeTables *t, const ChunkDesc *chunks, uint32_t n_chunks, uint32_t total_docs,
    int64_t raw_cap, int64_t post_eos_cap, int append_eos, int32_t eos_id,
    uint32_t num_threads, EncodeShardOut *out_shards, uint32_t *out_n_shards
) {
    if (total_docs == 0 || n_chunks == 0) { *out_n_shards = 0; return 0; }
    if (num_threads == 0) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    uint32_t eff_t = num_threads > total_docs ? total_docs : num_threads;
    if (total_docs < 256) eff_t = 1;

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
        while (slots < total_bytes / 128u && slots < (1u << 19)) slots <<= 1;
        memo_storage = calloc(slots + 1u, sizeof(MemoSlot));
        if (memo_storage) {
            uintptr_t mask = sizeof(MemoSlot) - 1u;
            memo.slots = (MemoSlot *)(((uintptr_t)memo_storage + mask) & ~mask);
            memo.mask = slots - 1u;
        }
    }

    EncodeJob jobs[64] = {0};
    pthread_t tids[64];
    uint64_t limit = raw_cap >= 0 ? (uint64_t)raw_cap : post_eos_cap >= 0 ? (uint64_t)post_eos_cap : INT64_MAX;
    EncodePool pool = {
        .t = t, .chunks = chunks, .n_chunks = n_chunks, .n_jobs = eff_t,
        .shared = memo.slots ? &memo : NULL, .tok_limit = limit,
        .post_eos_cap = post_eos_cap, .append_eos = append_eos, .eos_id = eos_id, .jobs = jobs
    };
    if (pthread_mutex_init(&pool.lock, NULL)) { free(memo_storage); return -1; }
    int rc = 0;
    uint32_t cur_doc = 0, cur_ck = 0; uint64_t rem_bytes = total_bytes;
    for (uint32_t w = 0; w < eff_t; w++) {
        uint32_t rem_w = eff_t - w, d0 = cur_doc, d1 = total_docs; uint64_t w_bytes = 0;
        if (rem_w == 1) { d1 = total_docs; w_bytes = rem_bytes; }
        else {
            uint64_t target = rem_bytes / rem_w; uint32_t max_d1 = total_docs - (rem_w - 1);
            d1 = d0;
            while (d1 < max_d1 && (d1 == d0 || w_bytes < target)) {
                while (cur_ck + 1 < n_chunks && d1 >= chunks[cur_ck].global_doc_start + chunks[cur_ck].n_docs) cur_ck++;
                const ChunkDesc *c = &chunks[cur_ck];
                uint32_t rd = d1 - c->global_doc_start, step = c->n_docs - rd;
                if (step > 64) step = 64;
                if (step > max_d1 - d1) step = max_d1 - d1;
                uint64_t b0 = c->off64 ? (uint64_t)c->off64[rd] : (uint64_t)(uint32_t)c->off32[rd];
                uint64_t b1 = c->off64 ? (uint64_t)c->off64[rd + step] : (uint64_t)(uint32_t)c->off32[rd + step];
                w_bytes += (b1 - b0); d1 += step;
            }
            rem_bytes = (w_bytes < rem_bytes) ? (rem_bytes - w_bytes) : 0;
        }
        cur_doc = d1;
        EncodeJob *j = &jobs[w];
        j->pool = &pool;
        j->g_start = j->head = d0;
        j->tail = d1;
        j->n_docs = d1 - d0;
        j->tile_size = 1 + (j->n_docs - 1) / TILES_PER_SHARD;
        j->doc_lens = calloc(j->n_docs, sizeof(*j->doc_lens));
        j->main.capacity = w_bytes / 2 + j->n_docs + 4096;
        if (j->main.capacity <= SIZE_MAX / sizeof(int32_t))
            j->main.tokens = malloc(j->main.capacity * sizeof(int32_t));
        if (!j->doc_lens || !j->main.tokens) { rc = -1; goto cleanup; }
    }
    uint32_t launched = 1;
    for (; launched < eff_t; launched++) {
        if (pthread_create(&tids[launched], NULL, encode_worker, &jobs[launched])) {
            atomic_store(&pool.error, -10);
            break;
        }
    }
    if (launched == eff_t) encode_worker(&jobs[0]);
    for (uint32_t k = 1; k < launched; k++) pthread_join(tids[k], NULL);
    rc = atomic_load(&pool.error);
    for (uint32_t w = 0; !rc && w < eff_t; w++) {
        if (jobs[w].stolen) rc = join_suffixes(&jobs[w]);
    }
cleanup:
    pthread_mutex_destroy(&pool.lock);
    free(memo_storage);
    for (uint32_t w = 0; w < eff_t; w++) {
        EncodeJob *j = &jobs[w];
        for (uint32_t k = 0; k < j->stolen; k++) {
            free(j->suffix[k].tokens);
            free(j->suffix[k].fallbacks);
        }
        if (rc) {
            free(j->main.tokens);
            free(j->main.fallbacks);
            free(j->doc_lens);
        } else {
            out_shards[w] = (EncodeShardOut){
                (uint64_t)(uintptr_t)j->main.tokens, j->main.n_tokens,
                (uint64_t)(uintptr_t)j->doc_lens, j->n_docs, j->main.n_valid, j->g_start,
                j->main.n_fallbacks, (uint64_t)(uintptr_t)j->main.fallbacks
            };
        }
    }
    *out_n_shards = rc ? 0 : eff_t;
    return rc;
}
"""

# ---------------------------------------------------------------------------
# Unit 2A: ByteLevel Encoder
# ---------------------------------------------------------------------------

_C_ENCODE_BL_SRC = (
    _C_ENCODE_SHARED
    + r"""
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
        uint8_t pi = t->bmp_table[0];
        uint8_t bv = t->bmp_table[256u + ((uint32_t)pi << 7) + (b0 >> 1)];
        *cls_out = (bv >> ((b0 & 1u) << 2)) & 0xFu;
        return 0;
    }
    if (utf8_decode_cp(s, pos, n, cp_out, clen_out) != 0) return -1;
    *cls_out = ucp_class(t, *cp_out);
    return 0;
}

static inline size_t match_contraction_utf8(const uint8_t *s, size_t p, size_t n) {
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

static inline int is_prefix_ok(uint8_t c) { return c == 1 || c == 5 || c == 7; }
static inline int is_A(uint8_t c)         { return c == 2 || c == 4 || c == 5; }
static inline int is_B(uint8_t c)         { return c == 3 || c == 4 || c == 5; }
static inline int is_L(uint8_t c)         { return c >= 2 && c <= 4; }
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

static inline size_t next_pretoken_utf8(const BpeTables *t, const uint8_t *s, size_t i, size_t n, int *err_out) {
    /* Ultra-fast ASCII branch BEFORE bmp_table lookup (hits ~90% of prose tokens in 4-6 instructions). */
    uint8_t fb = s[i];
    if (fb < 0x80 && (t->pat_kind == 1 || t->pat_kind == 4)) {
        if (fb == ' ' && i + 1 < n) {
            uint8_t b1 = s[i + 1];
            if ((b1 >= 'a' && b1 <= 'z') || (b1 >= 'A' && b1 <= 'Z')) {
                size_t p = i + 1;
                while (p < n && (uint8_t)(s[p] - 'A') < 26u) p++;
                while (p < n && (uint8_t)(s[p] - 'a') < 26u) p++;
                if (p == n || s[p] < 0x80) return p + (t->pat_kind == 1 ? match_contraction_utf8(s, p, n) : 0);
            }
        } else if ((uint8_t)(fb - 'a') < 26u || (uint8_t)(fb - 'A') < 26u) {
            size_t p = i;
            while (p < n && (uint8_t)(s[p] - 'A') < 26u) p++;
            while (p < n && (uint8_t)(s[p] - 'a') < 26u) p++;
            if (p == n || s[p] < 0x80) return p + (t->pat_kind == 1 ? match_contraction_utf8(s, p, n) : 0);
        } else if ((uint8_t)(fb - '0') < 10u) {
            if (t->pat_kind == 4) return i + 1;
            size_t p = i + 1;
            if (p < n && s[p] < 0x80) {
                if ((uint8_t)(s[p] - '0') < 10u) {
                    p++;
                    if (p < n && s[p] < 0x80 && (uint8_t)(s[p] - '0') < 10u) p++;
                }
                if (p == n || s[p] < 0x80) return p;
            } else if (p == n) return p;
        }
    }

    uint32_t cp0 = 0; size_t cl0 = 0; uint8_t c0 = 0;
    if (next_cp_cls(t, s, i, n, &cp0, &cl0, &c0) != 0) { *err_out = 1; return i; }

    if (t->pat_kind == 1 || t->pat_kind == 4) {
        if (is_prefix_ok(c0) && i + cl0 < n) {
            size_t e1 = match_Astar_Bplus(t, s, i + cl0, n, err_out);
            if (*err_out) return i;
            if (e1 > 0) return e1 + (t->pat_kind == 1 ? match_contraction_utf8(s, e1, n) : 0);
        }
        size_t e0 = match_Astar_Bplus(t, s, i, n, err_out);
        if (*err_out) return i;
        if (e0 > 0) return e0 + (t->pat_kind == 1 ? match_contraction_utf8(s, e0, n) : 0);

        uint32_t cp = 0; size_t cl = 0; uint8_t cls = 0;
        if (is_prefix_ok(c0) && i + cl0 < n) {
            if (next_cp_cls(t, s, i + cl0, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; }
            if (is_A(cls)) {
                size_t q = i + cl0 + cl;
                while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_A(cls)) break; q += cl; }
                while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_B(cls)) break; q += cl; }
                return q + (t->pat_kind == 1 ? match_contraction_utf8(s, q, n) : 0);
            }
        }
        if (is_A(c0)) {
            size_t q = i + cl0;
            while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_A(cls)) break; q += cl; }
            while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_B(cls)) break; q += cl; }
            return q + (t->pat_kind == 1 ? match_contraction_utf8(s, q, n) : 0);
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
        if (t->pat_kind != 3 && t->pat_kind != 4) {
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
                if (t->pat_kind == 1 || t->pat_kind == 4) while (q < n && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                else while (q < n && (s[q] == '\r' || s[q] == '\n')) q++;
                return q;
            }
        }
        if (is_non_ws_ln(c0)) {
            size_t q = i + cl0;
            while (q < n) { if (next_cp_cls(t, s, q, n, &cp, &cl, &cls) != 0) { *err_out = 1; return i; } if (!is_non_ws_ln(cls)) break; q += cl; }
            if (t->pat_kind == 1 || t->pat_kind == 4) while (q < n && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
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

static inline int bpe_encode_piece_bl(
    const BpeTables *t, ThreadCache *tc, const uint8_t *p, size_t len, int32_t *out_ids, size_t max_out
) {
    if (len == 0) return 0;
    if (len == 1) { if (max_out > 0) out_ids[0] = t->byte_ids[p[0]]; return 1; }
    uint64_t h = fast_hash(p, len);
    int cached = piece_cache_find(tc, p, len, h, out_ids, max_out);
    if (cached >= 0) return cached;
    if (t->ignore_merges) {
        int32_t vid = vocab_lookup(t, p, len, h);
        if (vid >= 0) {
            if (max_out > 0) out_ids[0] = vid;
            piece_cache_store(tc, p, len, h, &vid, 1);
            return 1;
        }
    }
    int32_t *word = piece_symbols(tc, len);
    if (!word) return -1;
    for (size_t i = 0; i < len; i++) word[i] = t->byte_ids[p[i]];
    int n = bpe_merge_syms(t, tc, NULL, word, (int)len, out_ids, max_out);
    if (n >= 0 && (size_t)n <= max_out) piece_cache_store(tc, p, len, h, out_ids, n);
    return n;
}

static int encode_span_mode(
    const BpeTables *t, ThreadCache *tc, const uint8_t *s, size_t span_start, size_t span_end,
    uint64_t tok_limit, uint64_t *doc_toks_io, int32_t **out_buf_io, uint64_t *out_cap_io, uint64_t *out_cur_io
) {
    size_t pos = span_start;
    while (pos < span_end && *doc_toks_io < tok_limit) {
        int err = 0;
        size_t next_p = next_pretoken_utf8(t, s, pos, span_end, &err);
        if (err || next_p <= pos) return 1;
        size_t piece_len = next_p - pos;
        size_t max_emit = (size_t)(tok_limit - *doc_toks_io);
        if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + piece_len + 2) != 0) return -1;
        int k = bpe_encode_piece_bl(t, tc, s + pos, piece_len, (*out_buf_io) + *out_cur_io, max_emit);
        if (k < 0) return -1;
        size_t added = (size_t)k < max_emit ? (size_t)k : max_emit;
        *out_cur_io += added; *doc_toks_io += added; pos = next_p;
    }
    return 0;
}
"""
    + _C_ENCODE_DRIVER_TAIL
)

# ---------------------------------------------------------------------------
# Unit 2B: Gemma U+2581 Encoder
# ---------------------------------------------------------------------------

_C_ENCODE_GEMMA_SRC = (
    _C_ENCODE_SHARED
    + r"""
#if defined(__AVX2__)
#define SCAN_WIDTH 32
#elif defined(__aarch64__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define SCAN_WIDTH 16
#endif

#ifdef SCAN_WIDTH
static inline uint32_t __attribute__((always_inline)) gemma_candidates(const uint8_t *s) {
    /* Keep a leading space in the word. The merge table still decides
       whether it merges. Bit zero checks the previous block's last byte. */
    typedef char Bytes __attribute__((vector_size(SCAN_WIDTH)));
    Bytes block;
    memcpy(&block, s, sizeof(block));
    Bytes lower = block | 32;
    Bytes letters = (Bytes)((lower >= 'a') & (lower <= 'z'));
    Bytes prefixes = letters | (Bytes)(block == ' ');
#ifdef __AVX2__
    uint32_t right = (uint32_t)__builtin_ia32_pmovmskb256(letters);
    uint32_t left = (uint32_t)__builtin_ia32_pmovmskb256(prefixes);
    return ~(right & (left << 1));
#else
    /* Gather the high bit of each comparison byte into the top byte. */
    uint64_t right[2], left[2];
    memcpy(right, &letters, sizeof(right));
    memcpy(left, &prefixes, sizeof(left));
    const uint64_t high = 0x8080808080808080ULL, gather = 0x0002040810204081ULL;
    uint64_t lo = ~(right[0] & (left[0] << 8));
    uint64_t hi = ~(right[1] & ((left[1] << 8) | (left[0] >> 56)));
    return (((lo & high) * gather) >> 56) | ((((hi & high) * gather) >> 56) << 8);
#endif
}
#endif

/* Keep the common short-piece hit inside the span loop even at -Og. */
static inline int __attribute__((always_inline)) encode_gemma_piece(
    const BpeTables *t, ThreadCache *tc, const uint8_t *p, size_t len, size_t readable, int32_t *out_ids, size_t max_out
) {
    if (len == 0) return 0;
    uint64_t h = 0;
    if (len <= sizeof(tc->hot[0].bytes) && readable >= 8) {
        /* Two overlapping words cover all 14 bytes. Mask any bytes beyond
           the piece and compare the length too, including for embedded NULs. */
        uint64_t prefix, suffix, head, tail;
        size_t delta = len > 8 ? len - 8 : 0;
        size_t extra = len < 8 ? 8 - len : 0;
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        uint64_t mask = UINT64_MAX << (8 * extra);
#else
        uint64_t mask = UINT64_MAX >> (8 * extra);
#endif
        memcpy(&prefix, p, sizeof(prefix));
        memcpy(&suffix, p + delta, sizeof(suffix));
        prefix &= mask;
        suffix &= mask;
        h = (prefix + (suffix << 17) + (suffix >> 47) + len) * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 45;
        const HotCacheSlot *hot = &tc->hot[(uint32_t)h & HOT_MASK];
        memcpy(&head, hot->bytes, sizeof(head));
        memcpy(&tail, hot->bytes + delta, sizeof(tail));
        uint64_t diff = ((prefix ^ head) | (suffix ^ tail)) & mask;
        if (__builtin_expect((diff | (hot->byte_len ^ len)) == 0, 1)) {
            if (max_out >= 2) memcpy(out_ids, hot->ids, sizeof(hot->ids));
            else if (max_out) out_ids[0] = hot->ids[0];
            return hot->n_ids;
        }
        int cached = long_cache_find(tc, p, len, h, out_ids, max_out);
        if (cached >= 0) return cached;
    } else if (len <= sizeof(tc->lng[0].bytes) || (tc->shared && len <= sizeof(tc->shared->slots->bytes))) {
        h = fast_hash(p, len);
        int cached = piece_cache_find(tc, p, len, h, out_ids, max_out);
        if (cached >= 0) return cached;
    }
    const uint8_t *ascii = p;
    int32_t *syms = piece_symbols(tc, len);
    if (!syms) return -1;
    int n_syms = 0; size_t i = 0;
    while (i < len) {
        uint8_t b = p[i];
        if (b < 0x80) {
            syms[n_syms++] = t->ascii_sym[b];
            i++;
        } else {
            uint32_t cp = 0; size_t clen = 0;
            ascii = NULL;
            if (utf8_decode_cp(p, i, len, &cp, &clen) != 0) return -4;
            int32_t vid = vocab_lookup(t, p + i, clen, fast_hash(p + i, clen));
            if (vid >= 0) syms[n_syms++] = vid;
            else for (size_t k = 0; k < clen; k++) syms[n_syms++] = t->byte_ids[p[i + k]];
            i += clen;
        }
    }
    int out_n = bpe_merge_syms(t, tc, ascii, syms, n_syms, out_ids, max_out);
    if (out_n >= 0 && (size_t)out_n <= max_out) piece_cache_store(tc, p, len, h, out_ids, out_n);
    return out_n;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O2")))
#endif
static int encode_span_mode(
    const BpeTables *t, ThreadCache *tc, const uint8_t *s, size_t span_start, size_t span_end,
    uint64_t tok_limit, uint64_t *doc_toks_io, int32_t **out_buf_io, uint64_t *out_cap_io, uint64_t *out_cur_io
) {
    /* Added tokens have already been consumed. A byte-fallback merge can
       cross a boundary absent from the UTF-8 spellings of both operands. */
    if (span_start >= span_end) return 0;
    /* Even UTF-8 fallback emits at most one id per source byte. */
    uint64_t remaining = tok_limit - *doc_toks_io;
    size_t room = span_end - span_start;
    if (remaining < room) room = (size_t)remaining;
    if (!room) return 0;
    if (room > UINT64_MAX - *out_cur_io ||
        grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + room) != 0) return -1;
    int32_t *out = *out_buf_io + *out_cur_io;
    size_t written = 0;
    const BoundaryRules *rules = &t->rules;
    size_t pos = span_start, scan = rules->has_bf_merge ? span_end : pos + 1;
    while (pos < span_end && written < room) {
        size_t base = scan;
        uint32_t candidates = 1;
#ifdef SCAN_WIDTH
        if (span_end - scan >= SCAN_WIDTH) {
            candidates = gemma_candidates(s + scan);
            scan += SCAN_WIDTH;
        } else
#endif
        {
            scan++;
        }
        while (candidates) {
            size_t cut = base + __builtin_ctz(candidates);
            candidates &= candidates - 1;
            if (cut < span_end) {
                uint8_t left = s[cut - 1], right = s[cut];
                if (rules->can_join[left][right >> 5] & (1u << (right & 31))) continue;
            }
            size_t len = cut - pos;
            size_t limit = room - written;
            int k = encode_gemma_piece(t, tc, s + pos, len, span_end - pos, out + written, limit);
            if (k < 0) return k == -4 ? 1 : -1;
            written += (size_t)k < limit ? (size_t)k : limit;
            if (written == room) break;
            pos = cut;
        }
    }
    *out_cur_io += written;
    *doc_toks_io += written;
    return 0;
}
"""
    + _C_ENCODE_DRIVER_TAIL
)

# ---------------------------------------------------------------------------
# Unit 3: Single-Pass Parallel Packer
# ---------------------------------------------------------------------------

_C_PACK_SRC = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void native_free(void *p) { free(p); }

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

static inline void update_space(uint32_t *tree, uint32_t size, uint32_t space, uint32_t value) {
    uint32_t i = size + space - 1u;
    tree[i] = value;
    while (i > 1u) {
        i >>= 1;
        uint32_t left = tree[i << 1], right = tree[(i << 1) + 1u];
        uint32_t max = left >= right ? left : right;
        if (tree[i] == max) break;
        tree[i] = max;
    }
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
        else if (j->strategy == 1) { max_toks += L; max_frags += 1u + (L - 1u) / seq_len; }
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
        size_t tree_bytes = 2 * (size_t)tree_size * sizeof(uint32_t);
        uint32_t *tree = (uint32_t *)malloc(tree_bytes);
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
            if (split_ov) { for (uint32_t d = bd0; d < bd1; d++) need_f += (j->vdocs[d].len - 1u) / seq_len; }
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
            memset(tree, 0, tree_bytes);
            update_space(tree, tree_size, seq_len, seq_len);
            memset(q_head, -1, seq_len * sizeof(int32_t));
            memset(q_tail, -1, seq_len * sizeof(int32_t));
            uint32_t n_bins = 0;
            for (uint32_t s_ord = 0; s_ord < n_frags; s_ord++) {
                uint32_t idx = sorted_idx[s_ord], length = frag_len[idx], space = seq_len;
                /* Descending lengths leave no bin that can take another long fragment. */
                if (length <= seq_len / 2) {
                    uint32_t ti = 1u;
                    while (ti < tree_size) ti = (tree[ti << 1] >= length) ? (ti << 1) : ((ti << 1) + 1u);
                    space = tree[ti];
                }
                int32_t bn;
                if (space < seq_len) {
                    bn = q_head[space]; q_head[space] = bin_next_q[bn];
                    if (q_head[space] == -1) {
                        q_tail[space] = -1;
                        update_space(tree, tree_size, space, 0);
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
                        update_space(tree, tree_size, new_space, new_space);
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
    uint32_t launched = 1;
    for (; launched < eff_p; launched++) {
        if (pthread_create(&tids[launched], NULL, pack_worker, &jobs[launched]) != 0) {
            jobs[launched].rc = -2;
            break;
        }
    }
    if (launched == eff_p) pack_worker(&jobs[0]);
    for (uint32_t p = 1; p < launched; p++) pthread_join(tids[p], NULL);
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
"""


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
    """Process-lifetime holder for the parallel-compiled C11 micro-units and BPE tables."""

    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        self.pending_cc: PendingCompile | None = None
        self.sub_libs: dict[str, ctypes.CDLL] = {}
        self.sub_pending: dict[str, PendingCompile] = {}
        self.prebuild: threading.Thread | None = None
        self.prebuild_error: BaseException | None = None
        self.prebuilt: tuple[bytes, tuple[int, int] | None] | None = None
        self.bpe_tables: dict[bytes, tuple[int, int, int, bytes]] = {}
        atexit.register(self._cleanup_tables)

    def _cleanup_tables(self) -> None:
        abort_native_text_bake_compile()
        self.prebuilt = None
        if self.lib is None:
            return
        for ptr, _mode, _vc, _buf in self.bpe_tables.values():
            if ptr:
                self.lib.bpe_free(ptr)
        self.bpe_tables.clear()


_runtime = _NativeBakeRuntime()


class _JsonSplitPlan(ctypes.Structure):
    _fields_ = [
        ("address", ctypes.c_void_p),
        ("length", ctypes.c_size_t),
        ("starts", ctypes.c_size_t * 16),
        ("ends", ctypes.c_size_t * 16),
        ("counts", ctypes.c_uint32 * 16),
        ("parts", ctypes.c_uint32),
    ]


def _bind_scan_signatures(lib: ctypes.CDLL) -> None:
    lib.json_locate_and_plan_model.restype = ctypes.c_int
    lib.json_locate_and_plan_model.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(_JsonSplitPlan),
        ctypes.POINTER(_JsonSplitPlan),
    ]


def _bind_build_signatures(lib: ctypes.CDLL) -> None:
    lib.table_capacity.restype = ctypes.c_size_t
    lib.table_capacity.argtypes = [ctypes.c_size_t]
    lib.native_free.restype = None
    lib.native_free.argtypes = [ctypes.c_void_p]
    build_args = [
        ctypes.c_void_p,  # JSON symbol parser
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
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]


def _bind_pack_signatures(lib: ctypes.CDLL) -> None:
    lib.native_free.restype = None
    lib.native_free.argtypes = [ctypes.c_void_p]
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


_load_c_lib = load_compiled_lib


def _start_c_compile() -> PendingCompile:
    """Launch non-blocking compilation of the core BPE builder unit."""
    return start_compile_unit("bpe_build", _C_BUILD_SRC, _FAST_COMPILE_OPT, extra_flags=("-fno-inline",))


def _start_sub_unit(name: str, source: str, opt_level: str) -> None:
    if name in _runtime.sub_libs or name in _runtime.sub_pending:
        return
    if not has_c_compiler():
        return
    _runtime.sub_pending[name] = start_compile_unit(name, source, opt_level)


def _ensure_sub_unit(name: str, source: str, opt_level: str, bind_fn: Any) -> ctypes.CDLL:
    if name in _runtime.sub_libs:
        return _runtime.sub_libs[name]
    if name not in _runtime.sub_pending:
        _runtime.sub_pending[name] = start_compile_unit(name, source, opt_level)
    lib = finish_compile_unit(_runtime.sub_pending.pop(name), bind_fn)
    _runtime.sub_libs[name] = lib
    return lib


def start_native_pack_compile() -> None:
    """Start non-blocking compilation of the parallel packer unit (for ``data-processing`` runs)."""
    _start_sub_unit("pack_native", _C_PACK_SRC, _FAST_COMPILE_OPT)


def start_native_encoder_compile(mode: int) -> None:
    """Start non-blocking compilation of ONLY the needed encoder unit (ByteLevel or Gemma)."""
    if mode == _MODE_GEMMA_U2581:
        _start_sub_unit("bpe_enc_gemma", _C_ENCODE_GEMMA_SRC, _FAST_COMPILE_OPT)
    elif mode == _MODE_BYTELEVEL:
        _start_sub_unit("bpe_enc_bl", _C_ENCODE_BL_SRC, "-O2")


def _tokenizer_prefix(raw: bytes) -> dict[str, Any] | None:
    model = raw.find(b'"model"')
    if model < 0:
        return None
    try:
        header = json.loads(raw[:model].rstrip().removesuffix(b",") + b"}")
    except ValueError:
        return None
    return header if isinstance(header, dict) else None


def _start_local_encoder(config: PreprocessingConfig) -> None:
    """Overlap the encoder build with reading the vocabulary. The complete model still selects the backend."""
    if not getattr(config, "model_name_or_path", None):
        return
    path = Path(config.model_name_or_path) / "tokenizer.json"
    if not path.is_file():
        return
    try:
        with path.open("rb") as stream:
            prefix = _tokenizer_prefix(stream.read(_TOKENIZER_PROBE_BYTES))
    except OSError:
        return
    if prefix is not None:
        _start_encoder_from_prefix(prefix)


def _start_encoder_from_prefix(prefix: dict[str, Any]) -> None:
    pre = prefix.get("pre_tokenizer")
    if not isinstance(pre, dict):
        return
    if pre.get("type") == "Split" and prefix.get("normalizer") == {
        "type": "Replace",
        "pattern": {"String": " "},
        "content": "\u2581",
    }:
        start_native_encoder_compile(_MODE_GEMMA_U2581)
    elif pre.get("type") == "Sequence":
        start_native_encoder_compile(_MODE_BYTELEVEL)


def _prebuild_bpe_tables(config: PreprocessingConfig, tokenizer: LazyLocalFastTokenizer) -> None:
    try:
        raw = tokenizer._raw_json_bytes
        resolved = _resolve_bpe_tables_with_mode(config, tokenizer, raw, num_threads=_PREBUILD_TABLE_THREADS)
        if resolved is not None:
            _ensure_encoder_lib(resolved[1])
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


def start_native_text_bake_compile(config: PreprocessingConfig, tokenizer: Any = None) -> None:
    """Start native compilation and overlap a lazy tokenizer's BPE table build with the input load."""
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
    try:
        if not is_gigatoken:
            _start_sub_unit("json_scan", _C_SCAN_SRC, _FAST_COMPILE_OPT)
        if _runtime.lib is None and _runtime.pending_cc is None:
            _runtime.pending_cc = _start_c_compile()
            if tokenizer is None and not is_gigatoken:
                _start_local_encoder(config)
        start_native_parquet_compile()
        if isinstance(tokenizer, LazyLocalFastTokenizer):
            _runtime.prebuilt = None
            thread = threading.Thread(target=_prebuild_bpe_tables, args=(config, tokenizer), daemon=False)
            thread.start()
            _runtime.prebuild = thread
    except BaseException:
        abort_native_text_bake_compile()
        raise


def abort_native_text_bake_compile() -> None:
    """Join the table builder and drain every unconsumed compiler."""
    _join_native_prebuild(raise_error=False)
    abort_pending_compiles()
    pending = list(_runtime.sub_pending.values())
    _runtime.sub_pending.clear()
    if _runtime.pending_cc is not None:
        pending.append(_runtime.pending_cc)
        _runtime.pending_cc = None
    for handle in pending:
        abort_compile_unit(handle)


@contextlib.contextmanager
def native_compile_scope(*, transfer_on_success: bool = False):
    """Reap workers on every exit unless a successful load hands them to the next preparation stage."""
    try:
        yield
    except BaseException:
        abort_native_text_bake_compile()
        raise
    if not transfer_on_success:
        abort_native_text_bake_compile()


def _ensure_native_lib() -> ctypes.CDLL:
    """Finish compiling and loading the core BPE builder library, failing loudly if compilation fails."""
    if _runtime.lib is not None:
        return _runtime.lib
    if _runtime.pending_cc is None:
        _runtime.pending_cc = _start_c_compile()
    pending, _runtime.pending_cc = _runtime.pending_cc, None
    _runtime.lib = finish_compile_unit(pending, _bind_build_signatures)
    return _runtime.lib


def _ensure_encoder_lib(mode: int) -> ctypes.CDLL:
    if mode == _MODE_GEMMA_U2581:
        return _ensure_sub_unit("bpe_enc_gemma", _C_ENCODE_GEMMA_SRC, _FAST_COMPILE_OPT, _bind_encode_signatures)
    return _ensure_sub_unit("bpe_enc_bl", _C_ENCODE_BL_SRC, "-O2", _bind_encode_signatures)


def _ensure_pack_lib() -> ctypes.CDLL:
    return _ensure_sub_unit("pack_native", _C_PACK_SRC, _FAST_COMPILE_OPT, _bind_pack_signatures)


def _untruncated_backend_tokenizer(tokenizer: PreTrainedTokenizer) -> Tokenizer:
    bt = tokenizer.backend_tokenizer
    if bt.truncation is not None or bt.padding is not None:
        bt = Tokenizer.from_str(bt.to_str())
        bt.no_truncation()
        bt.no_padding()
    return bt


def _is_supported_post_processor(post: Any, *, mode: int) -> bool:
    """Allow only post-processors that preserve raw token IDs 1-to-1 under ``add_special_tokens=False``."""
    if post is None:
        return True
    if not isinstance(post, dict):
        return False
    ptype = post.get("type")
    if ptype == "ByteLevel":
        return mode == _MODE_BYTELEVEL
    if ptype == "TemplateProcessing":
        single = post.get("single")
        if not isinstance(single, list):
            return False
        seq_items: list[dict[str, Any]] = []
        for item in single:
            if not isinstance(item, dict) or len(item) != 1:
                return False
            if "Sequence" in item:
                if not isinstance(item["Sequence"], dict):
                    return False
                seq_items.append(item["Sequence"])
            elif "SpecialToken" not in item:
                return False
        return len(seq_items) == 1 and seq_items[0].get("id") == "A"
    if ptype == "Sequence":
        procs = post.get("processors")
        return isinstance(procs, list) and all(_is_supported_post_processor(p, mode=mode) for p in procs)
    return False


def _is_supported_decoder(dec: Any, *, mode: int) -> bool:
    """Allow only decoders consistent with the vocabulary encoding assumed by ``mode``."""
    if dec is None:
        return True
    if not isinstance(dec, dict):
        return False
    dtype = dec.get("type")
    if mode == _MODE_BYTELEVEL:
        return dtype == "ByteLevel"
    if mode == _MODE_GEMMA_U2581:
        if dtype in {"ByteFallback", "Fuse", "Strip"}:
            return True
        if dtype == "Replace":
            return dec.get("pattern") == {"String": "\u2581"} and dec.get("content") == " "
        if dtype == "Sequence":
            steps = dec.get("decoders")
            return isinstance(steps, list) and all(_is_supported_decoder(s, mode=mode) for s in steps)
    return False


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
    post = header.get("post_processor")
    dec = header.get("decoder")

    if (
        norm == {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}
        and pre.get("type") == "Split"
        and pre.get("pattern") == {"String": " "}
        and pre.get("behavior") == "MergedWithPrevious"
        and pre.get("invert") is False
        and model.get("byte_fallback") is True
        and not model.get("ignore_merges")
    ):
        if not _is_supported_post_processor(post, mode=_MODE_GEMMA_U2581) or not _is_supported_decoder(
            dec, mode=_MODE_GEMMA_U2581
        ):
            return None
        return (_MODE_GEMMA_U2581, 0, 0)

    if norm is not None and norm != {"type": "NFC"}:
        return None
    if model.get("byte_fallback") or model.get("unk_token") is not None:
        return None
    if not _is_supported_post_processor(post, mode=_MODE_BYTELEVEL) or not _is_supported_decoder(
        dec, mode=_MODE_BYTELEVEL
    ):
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
        raw_json_bytes: bytes,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        pad_token_id: int | None,
        bos_token: str | None,
        bos_token_id: int | None,
        added_tokens: list[dict[str, Any]],
        vocab_size_hint: int | None = None,
        split_special_tokens: bool = False,
    ) -> None:
        self.name_or_path = model_name_or_path
        self._trust_remote_code = trust_remote_code
        self._raw_json_bytes = raw_json_bytes
        self._json_digest: bytes | None = None
        self.eos_token = eos_token
        self.eos_token_id = eos_token_id
        self.pad_token = pad_token
        self.pad_token_id = pad_token_id
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        self.is_fast = True
        self.split_special_tokens = split_special_tokens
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


@native_compile_scope(transfer_on_success=True)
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
        or not has_c_compiler()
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
        raw_bytes = tok_json.read_bytes()
    except (OSError, ValueError):
        return None

    if tcfg.get("split_special_tokens"):
        return None

    eos_str = _token_content_from_config(tcfg.get("eos_token"))
    pad_str = _token_content_from_config(tcfg.get("pad_token")) or eos_str
    bos_str = _token_content_from_config(tcfg.get("bos_token"))

    prefix_obj = _tokenizer_prefix(raw_bytes)
    if prefix_obj is None:
        return None

    if prefix_obj.get("truncation") is not None or prefix_obj.get("padding") is not None:
        return None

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
    # A large header may not have fit in the initial probe.
    if _runtime.prebuild is None:
        _start_encoder_from_prefix(prefix_obj)
    # Direct users of load_tokenizer also need the overlap when they load their dataset next.
    start_native_text_bake_compile(config, tokenizer)
    return tokenizer


def _get_raw_tokenizer_json_bytes(tokenizer: Any) -> bytes | None:
    if isinstance(tokenizer, LazyLocalFastTokenizer):
        return tokenizer._raw_json_bytes
    if type(tokenizer) is GigatokenTokenizerProxy or not getattr(tokenizer, "is_fast", False):
        return None
    bt = _untruncated_backend_tokenizer(tokenizer)
    return bt.to_str().encode("utf-8")


def _tokenizer_digest(tokenizer: Any, raw: bytes) -> bytes:
    if isinstance(tokenizer, LazyLocalFastTokenizer) and raw is tokenizer._raw_json_bytes:
        if tokenizer._json_digest is None:
            tokenizer._json_digest = hashlib.blake2b(raw, digest_size=16).digest()
        return tokenizer._json_digest
    return hashlib.blake2b(raw, digest_size=16).digest()


@dataclass
class _BpeTablePlan:
    tokenizer: Any
    raw: bytes  # Owns the memory addressed by both split plans.
    scan: ctypes.CDLL  # Owns the symbol parser for both sets of workers.
    digest: bytes
    vocab: _JsonSplitPlan
    merges: _JsonSplitPlan
    spec: tuple[int, int, int]
    added_entries: list[dict[str, Any]]
    ignore_merges: bool


def _plan_bpe_tables(
    tokenizer: Any, raw_json_bytes: bytes | None, *, num_threads: int, digest: bytes | None = None
) -> _BpeTablePlan | tuple[int, int] | None:
    """Return split ranges on a cache miss, cached tables on a hit, or None for unsupported JSON."""
    if raw_json_bytes is None:
        return None
    if digest is None:
        digest = _tokenizer_digest(tokenizer, raw_json_bytes)
    cached = _runtime.bpe_tables.get(digest)
    if cached is not None:
        ptr, mode, exact_vs, _buf = cached
        if isinstance(tokenizer, LazyLocalFastTokenizer) and exact_vs > 0:
            tokenizer._exact_vocab_size = exact_vs
        return (ptr, mode) if ptr else None

    scan = _ensure_sub_unit("json_scan", _C_SCAN_SRC, _FAST_COMPILE_OPT, _bind_scan_signatures)
    base_addr = ctypes.cast(ctypes.c_char_p(raw_json_bytes), ctypes.c_void_p).value
    assert base_addr is not None
    vocab, merges = _JsonSplitPlan(), _JsonSplitPlan()
    parts = max(1, min(num_threads, 16))
    rc = scan.json_locate_and_plan_model(
        base_addr, len(raw_json_bytes), parts, ctypes.byref(vocab), ctypes.byref(merges)
    )
    if rc != 0:
        _runtime.bpe_tables[digest] = (0, 0, 0, raw_json_bytes)
        return None

    v_s, m_s = vocab.address - base_addr, merges.address - base_addr
    v_e, m_e = v_s + vocab.length, m_s + merges.length
    if v_s <= m_s:
        skeleton = raw_json_bytes[:v_s] + b"{}" + raw_json_bytes[v_e:m_s] + b"[]" + raw_json_bytes[m_e:]
    else:
        skeleton = raw_json_bytes[:m_s] + b"[]" + raw_json_bytes[m_e:v_s] + b"{}" + raw_json_bytes[v_e:]
    try:
        header = json.loads(skeleton)
    except ValueError:
        _runtime.bpe_tables[digest] = (0, 0, 0, raw_json_bytes)
        return None

    spec = _extract_native_spec(header)
    if spec is None:
        _runtime.bpe_tables[digest] = (0, 0, 0, raw_json_bytes)
        return None
    start_native_encoder_compile(spec[0])
    return _BpeTablePlan(
        tokenizer=tokenizer,
        raw=raw_json_bytes,
        scan=scan,
        digest=digest,
        vocab=vocab,
        merges=merges,
        spec=spec,
        added_entries=header.get("added_tokens") or [],
        ignore_merges=bool(header["model"].get("ignore_merges")),
    )


def _build_bpe_tables(plan: _BpeTablePlan | tuple[int, int] | None, lib: ctypes.CDLL) -> tuple[int, int] | None:
    if not isinstance(plan, _BpeTablePlan):
        return plan

    mode, pat_kind, has_nfc = plan.spec
    added_entries = plan.added_entries
    sp2: list[int] = []
    sp1: list[int] = []
    for added in added_entries:
        content = added.get("content") or ""
        content_bytes = content.encode("utf-8")
        if mode == _MODE_GEMMA_U2581 and added.get("normalized") and (" " in content[:2] or "▁" in content[:2]):
            # A normalized token can match either spelling before the byte-level prefix check.
            sp1.extend((ord(" "), "▁".encode()[0]))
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
    if mode == _MODE_BYTELEVEL:
        bmp_buf, ast_buf, n_ast = get_unicode_class_buffers()
        bmp_addr, ast_addr = ctypes.addressof(bmp_buf), ctypes.addressof(ast_buf)
    else:
        bmp_addr, ast_addr, n_ast = None, None, 0
    vocab_count_c = ctypes.c_uint32(0)

    tables_ptr = lib.bpe_create_from_json_plan(
        plan.scan.parse_json_utf8_str if mode == _MODE_GEMMA_U2581 else plan.scan.parse_json_gpt2_str,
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
        mode,
        pat_kind,
        plan.ignore_merges,
        has_nfc,
        bmp_addr,
        ast_addr,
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
        _runtime.bpe_tables[plan.digest] = (0, 0, 0, plan.raw)
        return None

    vc = int(vocab_count_c.value)
    extra_added = sum(1 for a in added_entries if isinstance(a.get("id"), int) and int(a["id"]) >= vc)
    exact_vs = vc + extra_added
    if isinstance(tokenizer, LazyLocalFastTokenizer):
        tokenizer._exact_vocab_size = exact_vs

    _runtime.bpe_tables[plan.digest] = (tables_ptr, mode, exact_vs, plan.raw)
    return (tables_ptr, mode)


def _resolve_bpe_tables_with_mode(
    config: PreprocessingConfig,
    tokenizer: Any,
    raw_json_bytes: bytes | None,
    *,
    num_threads: int,
    digest: bytes | None = None,
) -> tuple[int, int] | None:
    parts = min(num_threads, resolve_map_num_proc(config.num_proc))
    plan = _plan_bpe_tables(tokenizer, raw_json_bytes, num_threads=parts, digest=digest)
    if isinstance(plan, _BpeTablePlan) and _runtime.pending_cc is not None and parts > 1:
        # The encoder and table builder own independent compiler handles.
        # Finish linking the selected encoder while the builder fills its tables.
        with ThreadPoolExecutor(max_workers=1) as pool:
            encoder = pool.submit(_ensure_encoder_lib, plan.spec[0])
            resolved = _build_bpe_tables(plan, _ensure_native_lib())
            if resolved is not None:
                encoder.result()
            return resolved
    return _build_bpe_tables(plan, _ensure_native_lib())


def _resolve_bpe_tables(
    lib: ctypes.CDLL, tokenizer: Any, raw_json_bytes: bytes | None, num_threads: int = 16
) -> int | None:
    """Compatibility wrapper returning only ``tables_ptr`` or ``None``."""
    plan = _plan_bpe_tables(tokenizer, raw_json_bytes, num_threads=num_threads)
    resolved = _build_bpe_tables(plan, lib)
    return resolved[0] if resolved is not None else None


def _resolve_arrow_string_column(dataset: Dataset, text_field: str) -> pa.ChunkedArray | None:
    if getattr(dataset, "_format_type", None) is not None or bool(getattr(dataset, "_format_kwargs", None)):
        return None
    if text_field not in dataset.column_names:
        return None
    if len(dataset) == 0:
        return pa.chunked_array([pa.array([], type=pa.string())])
    col = dataset._data.column(text_field)
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        return None
    return col


def can_tokenize_text_natively(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    if not has_c_compiler():
        return False
    if config.is_vlm or config.mode != "text" or config.train_on_completions_only or launcher_global_world_size() > 1:
        return False
    is_gigatoken = type(tokenizer) is GigatokenTokenizerProxy or config.tokenizer_backend == "gigatoken"
    if not (is_gigatoken or getattr(tokenizer, "is_fast", False)):
        return False
    if getattr(tokenizer, "split_special_tokens", False):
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
                if nl >= 0xFFFFFFFF:
                    raise OverflowError("Native tokenization requires fewer than 2**32 - 1 tokens per document.")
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
    # Gather only once, after dispatch. Eligibility checks use the physical column.
    if total_docs and dataset._indices is not None:
        col = col.take(dataset._indices.column(0).combine_chunks())
    num_proc = resolve_map_num_proc(config.num_proc)
    is_gigatoken = type(tokenizer) is GigatokenTokenizerProxy

    if _runtime.lib is None and _runtime.pending_cc is None:
        _runtime.pending_cc = _start_c_compile()
    raw_json_bytes = _get_raw_tokenizer_json_bytes(tokenizer)
    build_lib = _ensure_native_lib()

    logger.info(f"Tokenizing {split_name} split ({total_docs} examples)...")
    chunks = list(col.chunks)
    add_eos = bool(config.append_eos and tokenizer.eos_token_id is not None)
    eos_id = int(tokenizer.eos_token_id) if add_eos else 0

    digest = _tokenizer_digest(tokenizer, raw_json_bytes) if raw_json_bytes is not None else None
    tok_id = (
        digest.hex()
        if digest is not None
        else (
            f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}:"
            f"{getattr(tokenizer, 'name_or_path', '')}:{config.tokenizer_backend}"
        )
    )

    state: dict[str, Any] = {
        "build_lib": build_lib,
        "add_eos": add_eos,
        "eos_id": eos_id,
        "num_proc": num_proc,
        "tok_id": tok_id,
    }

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
                    config, tokenizer, raw_json_bytes, num_threads=_PREBUILD_TABLE_THREADS, digest=digest
                )
            if resolved is not None:
                tables_ptr, mode = resolved
                enc_lib = _ensure_encoder_lib(mode)
                if max(total_docs, len(chunks)) > 0xFFFFFFFF:
                    raise OverflowError("Native tokenization requires fewer than 2**32 rows and chunks per split.")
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

                eff_t = max(1, min(num_proc, 64))
                out_arr = (_EncodeShardOutStruct * eff_t)()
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
                    out_arr,
                    ctypes.byref(n_out_c),
                )
                if rc != 0:
                    raise RuntimeError(f"bpe_encode_chunks_parallel failed with rc={rc}")

                shard_records: list[dict[str, Any]] = []
                any_fb = False
                for s in range(n_out_c.value):
                    sh = out_arr[s]
                    tok_owner = OwnedCBuffer(sh.tokens_ptr, sh.n_tokens * 4, build_lib.native_free)
                    lens_owner = OwnedCBuffer(sh.doc_lens_ptr, sh.n_docs * 4, build_lib.native_free)
                    fb_owner = (
                        OwnedCBuffer(
                            sh.fallbacks_ptr,
                            sh.n_fallbacks * ctypes.sizeof(_FallbackDocStruct),
                            build_lib.native_free,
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


@native_compile_scope()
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
    ones_buf = pa.py_buffer(np.ones(max_w_toks, dtype=np.int8))

    ids_chunks = []
    mask_chunks = []
    for sh in shards:
        if sh["n_valid_docs"] == 0:
            continue
        if "np_lens" in sh:
            raw_lens = sh["np_lens"]
        else:
            raw_lens = np.ctypeslib.as_array((ctypes.c_uint32 * sh["n_docs"]).from_address(sh["doc_lens_ptr"]))
        w_valid_lens = raw_lens if sh["n_valid_docs"] == sh["n_docs"] else raw_lens[raw_lens > 0]
        w_tok_cnt = sh["n_tokens"]
        offs = np.empty(len(w_valid_lens) + 1, dtype=off_dtype)
        offs[0] = 0
        np.cumsum(w_valid_lens, dtype=off_dtype, out=offs[1:])
        off_pa = pa.array(offs, type=pa_off_type)

        if isinstance(sh["tokens_owner"], OwnedCBuffer):
            tok_pa_buf = sh["tokens_owner"].as_arrow_buffer()
        else:
            tok_pa_buf = pa.py_buffer(memoryview(sh["np_tokens"]).cast("B"))
        ids_vals = pa.Array.from_buffers(pa.int32(), w_tok_cnt, [None, tok_pa_buf])
        mask_vals = pa.Array.from_buffers(pa.int8(), w_tok_cnt, [None, ones_buf.slice(0, w_tok_cnt)])
        ids_chunks.append(arr_cls.from_arrays(off_pa, ids_vals, type=arrow_schema.field("input_ids").type))
        mask_chunks.append(arr_cls.from_arrays(off_pa, mask_vals, type=arrow_schema.field("attention_mask").type))

    out_table = pa.Table.from_arrays(
        [pa.chunked_array(ids_chunks), pa.chunked_array(mask_chunks)],
        schema=arrow_schema,
    )
    fp_seed = (
        f"{dataset._fingerprint}|{split_name}|{config.text_field}|{state['tok_id']}|tok|"
        f"{config.pack_sequences}|{config.max_length}|{state['add_eos']}|{state['eos_id']}|{total_toks}"
    )
    fp = hashlib.md5(fp_seed.encode()).hexdigest()[:16]
    return Dataset(
        InMemoryTable(out_table),
        info=DatasetInfo(features=features),
        split=NamedSplit(split_name),
        fingerprint=fp,
    )


@native_compile_scope()
def bake_packed_text_split(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    native_pool: ThreadPoolExecutor | None = None,
) -> Dataset:
    """Tokenize, filter empty rows, and pack a raw-text split across parallel C11 ``pthreads``."""
    if not isinstance(tokenizer, LazyLocalFastTokenizer):
        reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
        tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.packing_strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"Invalid packing strategy {config.packing_strategy!r}: TRL packs with one of {sorted(_VALID_STRATEGIES)}."
        )
    seq_length = int(config.max_length)
    if not 1 <= seq_length <= _INT32_MAX_OFFSET:
        raise ValueError(f"Packing requires a positive int32 max_length, got {seq_length}.")
    start_native_pack_compile()
    # Binding the packer can wait for the linker. It uses a different unit
    # from the tokenizer, so it can finish while the encoder is active.
    pending_pack = None
    if native_pool is not None and "pack_native" in _runtime.sub_pending:
        pending_pack = native_pool.submit(_ensure_pack_lib)
    post_eos_cap = seq_length if config.packing_strategy == "bfd" else -1

    try:
        state = _encode_split_to_shards(
            dataset,
            tokenizer,
            config,
            split_name,
            raw_cap=-1,
            post_eos_cap=post_eos_cap,
        )
    except BaseException:
        # The native scope must not reap a compiler still being consumed.
        if pending_pack is not None:
            wait([pending_pack])
        raise
    num_proc: int = state["num_proc"]
    add_eos: bool = state["add_eos"]
    eos_id: int = state["eos_id"]

    def _stage2_pack() -> Dataset:
        shards: list[dict[str, Any]] = state["shards"]
        total_valid_toks: int = state["total_valid_tokens"]
        # Consume an outstanding compiler even when filtering left no rows.
        pack_lib = pending_pack.result() if pending_pack is not None else _ensure_pack_lib()
        if not shards or total_valid_toks == 0:
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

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

        # Transfer every output to Arrow before scheduling any further
        # work. Releasing the encoder buffers can overlap the IPC write.
        if native_pool is not None and eff_p > 1:
            native_pool.submit(shards.clear)
        else:
            shards.clear()

        out_table = pa.Table.from_arrays(
            [pa.chunked_array(ids_chunks), pa.chunked_array(slen_chunks)],
            schema=arrow_schema,
        )
        fp_seed = (
            f"{dataset._fingerprint}|{split_name}|{config.text_field}|{state['tok_id']}|"
            f"{config.packing_strategy}|{seq_length}|{add_eos}|{eos_id}|{total_bins}|{total_packed_toks}"
        )
        fp = hashlib.md5(fp_seed.encode()).hexdigest()[:16]
        return Dataset(
            InMemoryTable(out_table),
            info=DatasetInfo(features=features),
            split=NamedSplit(split_name),
            fingerprint=fp,
        )

    return run_load_rank_first(_stage2_pack, f"packing the {split_name} split")
