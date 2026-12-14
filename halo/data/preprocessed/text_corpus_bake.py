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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, LargeList, List, NamedSplit, Value
from datasets.table import InMemoryTable
from tokenizers import Tokenizer

from halo.data.pipeline.coordinated_map import resolve_map_num_proc, run_load_rank_first
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed._native_c_runtime import (
    C_LARGE_BUFFER,
    OwnedCBuffer,
    ParallelCompile,
    abort_pending_compiles,
    cancel_compile,
    finish_compile_unit,
    has_c_compiler,
    load_shared_lib,
    start_compile_unit,
)
from halo.data.preprocessed._tokenizer_json import (
    C_TOKENIZER_HEADER,
    C_TOKENIZER_MAP,
    MappedTokenizer,
    bind_tokenizer_header,
    bind_tokenizer_mapping,
    read_bytelevel_header,
)
from halo.data.preprocessed._unicode_tables import get_unicode_class_buffers
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources._parquet_native import ParquetTextChunk, start_native_parquet_compile
from halo.data.sources.loading import RawTextColumn
from halo.env import is_single_process

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

_PACK_BATCH_ROWS: int = inspect.signature(Dataset.map).parameters["batch_size"].default
_VALID_STRATEGIES = frozenset({"bfd", "bfd_split", "wrapped"})
_INT32_MAX_OFFSET = 2_147_483_647
_MAX_SIMPLE_ADDED_TOKENS = 65536
_MAX_ADDED_TOKEN_BYTES = 64
_PREBUILD_TABLE_THREADS = 16
_BUILD_PARTS = (("BUILD_UNIT=1", "-O1"), ("BUILD_UNIT=2", "-O1"))
_BL_PARTS = (
    ("BL_UNIT=3", "-O2"),  # ASCII spans, piece caches and short merges
    ("BL_UNIT=1", "-O1"),  # scalar scanner, heap merges and shard driver
)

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
_NEMOTRON_PAT = _TEKKEN_PAT

_PAT_TO_KIND = {
    _O200K_PAT: 1,
    _CL100K_PAT: 2,
    _QWEN_PAT: 3,
    _TEKKEN_PAT: 4,
}

_MODE_BYTELEVEL = 1
_MODE_GEMMA_U2581 = 2

# ---------------------------------------------------------------------------
# Shared C11 types and lookups for the builder and both encoders
# ---------------------------------------------------------------------------

_C_COMMON_HDR = r"""
#if (!defined(BL_UNIT) && !defined(BUILD_UNIT)) || BL_UNIT == 1 || BUILD_UNIT == 2
#include <pthread.h>
#endif
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
void *malloc(size_t);
void *calloc(size_t, size_t);
void *realloc(void *, size_t);
void free(void *);

#define ADDED_4B_BUCKETS 4096u
#define ADDED_4B_MASK    (ADDED_4B_BUCKETS - 1u)
#define DOC_FALLBACK_SENTINEL 0xFFFFFFFFu

typedef struct {
    uint32_t tag;
    uint32_t offset;
    uint32_t len;
    int32_t token_id;
} VocabSlot;
_Static_assert(sizeof(VocabSlot) == 16, "four vocab slots per cache line");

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
    uint8_t *vocab_tags;
    uint32_t vocab_mask;
    uint8_t *vocab_blob;
    uint32_t vocab_count;
    uint32_t max_token_id;
    MergeSlot *merges;
    uint32_t merge_mask;
    int32_t byte_ids[256];
    uint64_t ascii_pair[128][128];
    int32_t ascii_pair_token[128][128];
    uint8_t special_pair[65536];
    uint8_t special_single[256];
    uint8_t special_first[256];
    int single_first_byte;
    uint8_t first_bytes[4];
    int n_first;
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
    uint8_t can_join_ascii[128][128];
    uint8_t bmp_can_pre_u2581[8192];
    uint8_t nonbmp_can_pre_u2581;
    uint8_t has_bf_merge;
} BpeTables;

static inline uint64_t mix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

/* The two loads cover every byte, overlap for non-powers of two, and never cross the slice. */
static inline uint64_t short_key(const uint8_t *p, size_t n) {
    if (n >= 4) {
        uint32_t first, last;
        memcpy(&first, p, 4);
        memcpy(&last, p + n - 4, 4);
        return first | ((uint64_t)last << 32);
    }
    if (n >= 2) {
        uint16_t first;
        memcpy(&first, p, 2);
        return first | ((uint64_t)p[n - 1] << 16);
    }
    return n ? p[0] : 0;
}

static inline uint64_t fast_hash(const uint8_t *p, size_t n) {
    if (n <= 8) {
        uint64_t v = short_key(p, n);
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

static inline uint32_t vocab_tag(uint64_t h) { return (uint32_t)(h >> 32) | 1u; }

static inline int32_t vocab_lookup(const BpeTables *t, const uint8_t *p, size_t len, uint64_t h) {
    uint32_t slot = (uint32_t)h & t->vocab_mask;
    for (uint32_t probe = 0; probe <= t->vocab_mask; probe++) {
#if defined(BL_UNIT) && BL_UNIT == 3
        /* Only ignore_merges encodes whole ByteLevel pieces. Check the compact
           tag array before touching a full slot, even after a tag collision. */
        uint8_t tag = t->vocab_tags[slot];
        if (!tag) break;
        if (tag != (uint8_t)vocab_tag(h)) {
            slot = (slot + 1) & t->vocab_mask;
            continue;
        }
#endif
        const VocabSlot *v = &t->vocab[slot];
        if (!v->tag) break;
        if (v->tag == vocab_tag(h) && v->len == len && memcmp(t->vocab_blob + v->offset, p, len) == 0)
            return v->token_id;
        slot = (slot + 1) & t->vocab_mask;
    }
    return -1;
}

static inline MergeSlot lookup_merge_pair(const BpeTables *t, uint64_t pair) {
    uint32_t slot = (uint32_t)mix64(pair) & t->merge_mask;
    for (uint32_t probe = 0; probe <= t->merge_mask; probe++) {
        if (!t->merges[slot].rank) break;
        if (t->merges[slot].pair == pair) return t->merges[slot];
        slot = (slot + 1) & t->merge_mask;
    }
    return (MergeSlot){0, 0, -1};
}
"""

_C_SKIP_WS = r"""
static inline void skip_ws(const uint8_t *s, size_t *p, size_t end) {
    while (*p < end) {
        uint8_t c = s[*p];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') (*p)++;
        else break;
    }
}
"""

_C_JSON_PLAN = rf"""
#define TABLE_PARTS {_PREBUILD_TABLE_THREADS}u
typedef struct {{
    uint32_t start, end, parts, entries;
    uint32_t starts[TABLE_PARTS], ends[TABLE_PARTS], counts[TABLE_PARTS];
}} JsonSplitPlan;
"""

_C_BUILD_SRC = (
    _C_COMMON_HDR
    + _C_SKIP_WS
    + _C_JSON_PLAN
    + """
#if !defined(BUILD_UNIT) || BUILD_UNIT == 1
"""
    + C_TOKENIZER_MAP
    + C_TOKENIZER_HEADER
    + r"""
static int json_skip_string(const uint8_t *s, size_t *p, size_t end) {
    if (*p >= end || s[*p] != '"') return -1;
    (*p)++;
    while (*p < end) {
        uint8_t c = s[(*p)++];
        if (c == '"') return 0;
        if (c == '\\') { if (*p >= end) return -1; (*p)++; }
    }
    return -1;
}

// Record top-level separators while skipping each table. Its length is unknown until the closing delimiter.
static int json_scan_collection(const uint8_t *s, size_t *p, size_t end, JsonSplitPlan *plan, uint32_t parts) {
    size_t start = (*p)++, inner = *p;
    skip_ws(s, &inner, end);
    uint32_t depth = 1, n = 0, cap = 0;
    uint32_t *cuts = NULL;
    while (*p < end) {
        uint8_t c = s[*p];
        if (c == '"') { if (json_skip_string(s, p, end)) break; continue; }
        (*p)++;
        if (c == '{' || c == '[') depth++;
        else if (c == '}' || c == ']') {
            if (--depth) continue;
            if (c != (s[start] == '{' ? '}' : ']')) break;
            if (plan) {
                plan->start = start; plan->end = *p;
                plan->entries = inner == *p - 1 ? 0 : n + 1;
                if (*p - start < 32768 || !plan->entries) parts = 1;
                else if (parts > plan->entries) parts = plan->entries;
                plan->parts = parts;
                for (uint32_t k = 0; k < parts; k++) {
                    uint32_t lo = (uint64_t)plan->entries * k / parts;
                    uint32_t hi = (uint64_t)plan->entries * (k + 1) / parts;
                    plan->starts[k] = lo ? cuts[lo - 1] + 1 : start + 1;
                    plan->ends[k] = k + 1 < parts ? cuts[hi - 1] : *p - 1;
                    plan->counts[k] = hi - lo;
                }
            }
            free(cuts);
            return 0;
        } else if (plan && c == ',' && depth == 1) {
            if (n == cap) {
                cap = cap ? cap * 2 : 1024;
                uint32_t *more = realloc(cuts, (size_t)cap * sizeof(*cuts));
                if (!more) break;
                cuts = more;
            }
            cuts[n++] = *p - 1;
        }
    }
    free(cuts);
    return -1;
}

int json_plan_model(
    const uint8_t *s, size_t end, uint32_t parts, JsonSplitPlan *vocab, JsonSplitPlan *merges
) {
    if (!s || !vocab || !merges || end > INT32_MAX || !parts || parts > TABLE_PARTS) return -1;
    size_t p = 0;
    skip_ws(s, &p, end);
    if (p >= end || s[p++] != '{') return -1;
    int in_model = 0, seen_model = 0;
    while (p < end) {
        skip_ws(s, &p, end);
        if (p >= end) return -1;
        if (s[p] == '}') {
            if (!in_model) break;
            in_model = 0;
            p++;
            continue;
        }
        if (s[p] == ',') { p++; skip_ws(s, &p, end); }
        size_t key = p + 1;
        if (json_skip_string(s, &p, end)) return -1;
        size_t len = p - key - 1;
        skip_ws(s, &p, end);
        if (p >= end || s[p++] != ':') return -1;
        skip_ws(s, &p, end);
        if (p >= end) return -1;
        if (!in_model && len == 5 && !memcmp(s + key, "model", 5)) {
            if (seen_model || s[p++] != '{') return -1;
            in_model = seen_model = 1;
            continue;
        }
        JsonSplitPlan *plan = NULL;
        if (in_model && len == 5 && !memcmp(s + key, "vocab", 5)) {
            if (vocab->parts || s[p] != '{') return -1;
            plan = vocab;
        } else if (in_model && len == 6 && !memcmp(s + key, "merges", 6)) {
            if (merges->parts || s[p] != '[') return -1;
            plan = merges;
        }
        if (s[p] == '{' || s[p] == '[') {
            if (json_scan_collection(s, &p, end, plan, parts)) return -1;
        } else if (s[p] == '"') {
            if (json_skip_string(s, &p, end)) return -1;
        } else {
            while (p < end && s[p] != ',' && s[p] != '}') p++;
        }
    }
    return vocab->parts && merges->parts ? 0 : -1;
}
#endif

#if !defined(BUILD_UNIT) || BUILD_UNIT == 2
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

#endif

static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

#if !defined(BUILD_UNIT) || BUILD_UNIT == 1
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

int parse_json_utf8_str(const uint8_t *json, size_t *pos_io, size_t end, uint8_t *out, size_t max_out) {
    size_t p = *pos_io, out_n = 0;
    while (p < end) {
        uint8_t c = json[p++];
        if (c == '"') { *pos_io = p; return (int)out_n; }
        if (c == '\\') {
            if (p >= end) return -1;
            uint8_t esc = json[p++];
            uint32_t cp = 0;
            if (esc == '"' || esc == '\\' || esc == '/') {
                if (out_n + 1 > max_out) return -1;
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
            if (utf8_encode_cp(cp, out, max_out, &out_n) != 0) return -1;
        } else {
            if (out_n + 1 > max_out) return -1;
            out[out_n++] = c;
        }
    }
    return -1;
}

int parse_json_gpt2_str(
    const uint8_t *json, size_t *pos_io, size_t end,
    const int16_t cp_to_byte[512], uint8_t *raw_out, size_t max_out
) {
    /* -2 is reserved for symbols outside ByteLevel's alphabet. A capacity error must reject
       the whole plan, since dropping even one valid token changes subsequent merge ranks. */
    uint8_t utf8_tmp[4096];
    int len = parse_json_utf8_str(json, pos_io, end, utf8_tmp, sizeof(utf8_tmp));
    if (len < 0) return -1;
    size_t out_n = 0;
    for (int i = 0; i < len;) {
        uint32_t cp = utf8_tmp[i++];
        if (cp >= 128) {
            if ((cp & 0xE0) != 0xC0 || i >= len || (utf8_tmp[i] & 0xC0) != 0x80) return -2;
            cp = ((cp & 0x1F) << 6) | (utf8_tmp[i++] & 0x3F);
        }
        if (cp >= 512 || cp_to_byte[cp] < 0) return -2;
        if (out_n >= max_out) return -1;
        raw_out[out_n++] = (uint8_t)cp_to_byte[cp];
    }
    return (int)out_n;
}

#else
int parse_json_utf8_str(const uint8_t *, size_t *, size_t, uint8_t *, size_t);
int parse_json_gpt2_str(const uint8_t *, size_t *, size_t, const int16_t *, uint8_t *, size_t);
#endif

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

#if !defined(BUILD_UNIT) || BUILD_UNIT == 2
void bpe_free(BpeTables *t) {
    if (!t) return;
    free(t->vocab); free(t->vocab_tags); free(t->vocab_blob); free(t->merges); free(t->added); free(t);
}

#endif

typedef union { VocabSlot word; MergeSlot merge; } TableItem;
typedef struct {
    BpeTables *t;
    const uint8_t *buf;
    TableItem *items;
    uint32_t *owners;
    uint32_t mask, start, end, first, count, duplicates, blob_off;
    int is_vocab, rc;
    int32_t byte_ids[256], ascii_sym[128], u2581_id;
    uint8_t can_join_ascii[128][128], bmp_can_pre_u2581[8192];
    uint8_t nonbmp_can_pre_u2581, has_bf_merge;
} TableJob;

static int same_table_key(const TableJob *j, uint32_t a, uint32_t b) {
    if (!j->is_vocab) return j->items[a].merge.pair == j->items[b].merge.pair;
    const VocabSlot *x = &j->items[a].word, *y = &j->items[b].word;
    return x->tag == y->tag && x->len == y->len &&
           !memcmp(j->t->vocab_blob + x->offset, j->t->vocab_blob + y->offset, x->len);
}

// Publish immutable records by one-based JSON index. A duplicate can only increase its slot's index.
// No reader ever waits on a partially initialized slot, even if a worker fails or the table is full.
static int insert_table_item(TableJob *j, uint32_t idx, uint64_t hash) {
    uint32_t slot = (uint32_t)hash & j->mask;
    for (uint32_t probe = 0; probe <= j->mask; probe++) {
        uint32_t *owner = j->owners + slot;
        uint32_t seen = __atomic_load_n(owner, __ATOMIC_ACQUIRE);
        while (!seen || same_table_key(j, idx, seen - 1)) {
            if (seen >= idx + 1) return 1;
            if (__atomic_compare_exchange_n(owner, &seen, idx + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                return seen != 0;
        }
        slot = (slot + 1) & j->mask;
    }
    return -1;
}

#if !defined(BUILD_UNIT) || BUILD_UNIT == 1
void *vocab_parse_worker(void *arg) {
    TableJob *j = arg;
    const BpeTables *t = j->t;
    for (int i = 0; i < 256; i++) j->byte_ids[i] = -1;
    for (int i = 0; i < 128; i++) j->ascii_sym[i] = -1;
    j->u2581_id = -1;
    size_t p = j->start;
    uint32_t parsed = 0, used = 0;
    uint8_t raw_tok[2048], norm_tok[2048];
    while (p < j->end) {
        skip_ws(j->buf, &p, j->end);
        if (p >= j->end) break;
        if (parsed) {
            if (j->buf[p++] != ',') { j->rc = -2; return NULL; }
            skip_ws(j->buf, &p, j->end);
        }
        if (p >= j->end || j->buf[p++] != '"') { j->rc = -2; return NULL; }
        int rlen = (t->mode == 2)
            ? parse_json_utf8_str(j->buf, &p, j->end, raw_tok, sizeof(raw_tok))
            : parse_json_gpt2_str(j->buf, &p, j->end, t->cp_to_byte, raw_tok, sizeof(raw_tok));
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
        if (parsed >= j->count) { j->rc = -5; return NULL; }
        uint32_t idx = j->first + parsed++;
        if (rlen < 0) continue;
        if (t->mode == 2) {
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
        if ((uint32_t)rlen > j->end - j->start - used) { j->rc = -6; return NULL; }
        uint32_t offset = j->blob_off + used;
        memcpy(t->vocab_blob + offset, raw_tok, (size_t)rlen);
        used += (uint32_t)rlen;
        uint64_t h = fast_hash(raw_tok, (size_t)rlen);
        j->items[idx].word = (VocabSlot){vocab_tag(h), offset, (uint32_t)rlen, tid};
        int duplicate = insert_table_item(j, idx, h);
        if (duplicate < 0) { j->rc = -7; return NULL; }
        j->duplicates += duplicate;
    }
    if (parsed != j->count) j->rc = -8;
    return NULL;
}

#endif

#if !defined(BUILD_UNIT) || BUILD_UNIT == 2
void *merge_parse_worker(void *arg) {
    TableJob *j = arg;
    const BpeTables *t = j->t;
    size_t p = j->start;
    uint32_t parsed = 0;
    uint8_t part1[1024], part2[1024], joined[2048], norm1[1024], norm2[1024];
    while (p < j->end) {
        skip_ws(j->buf, &p, j->end);
        if (p >= j->end) break;
        if (parsed) {
            if (j->buf[p++] != ',') { j->rc = -8; return NULL; }
            skip_ws(j->buf, &p, j->end);
        }
        if (p >= j->end || parsed >= j->count) { j->rc = -8; return NULL; }
        uint32_t idx = j->first + parsed++;
        int len1 = -1, len2 = -1;
        if (j->buf[p] == '[') {
            p++; skip_ws(j->buf, &p, j->end);
            if (p >= j->end || j->buf[p] != '"') { j->rc = -2; return NULL; }
            p++;
            len1 = (t->mode == 2) ? parse_json_utf8_str(j->buf, &p, j->end, part1, sizeof(part1))
                                  : parse_json_gpt2_str(j->buf, &p, j->end, t->cp_to_byte, part1, sizeof(part1));
            if (len1 == -1) { j->rc = -3; return NULL; }
            skip_ws(j->buf, &p, j->end);
            if (p >= j->end || j->buf[p++] != ',') { j->rc = -4; return NULL; }
            skip_ws(j->buf, &p, j->end);
            if (p >= j->end || j->buf[p] != '"') { j->rc = -4; return NULL; }
            p++;
            len2 = (t->mode == 2) ? parse_json_utf8_str(j->buf, &p, j->end, part2, sizeof(part2))
                                  : parse_json_gpt2_str(j->buf, &p, j->end, t->cp_to_byte, part2, sizeof(part2));
            if (len2 == -1) { j->rc = -5; return NULL; }
            skip_ws(j->buf, &p, j->end);
            if (p >= j->end || j->buf[p++] != ']') { j->rc = -5; return NULL; }
        } else if (j->buf[p] == '"') {
            size_t s_start = ++p, sp_pos = s_start;
            while (sp_pos < j->end && j->buf[sp_pos] != ' ' && j->buf[sp_pos] != '"') {
                if (j->buf[sp_pos] == '\\') sp_pos++;
                sp_pos++;
            }
            if (sp_pos >= j->end || j->buf[sp_pos] != ' ') { j->rc = -6; return NULL; }
            uint8_t tmp_q[1024];
            size_t seg1 = sp_pos - s_start;
            if (seg1 >= sizeof(tmp_q)) { j->rc = -6; return NULL; }
            memcpy(tmp_q, j->buf + s_start, seg1); tmp_q[seg1] = '"';
            size_t z = 0;
            len1 = (t->mode == 2) ? parse_json_utf8_str(tmp_q, &z, seg1 + 1, part1, sizeof(part1))
                                  : parse_json_gpt2_str(tmp_q, &z, seg1 + 1, t->cp_to_byte, part1, sizeof(part1));
            if (len1 == -1) { j->rc = -6; return NULL; }
            p = sp_pos + 1;
            len2 = (t->mode == 2) ? parse_json_utf8_str(j->buf, &p, j->end, part2, sizeof(part2))
                                  : parse_json_gpt2_str(j->buf, &p, j->end, t->cp_to_byte, part2, sizeof(part2));
            if (len2 == -1) { j->rc = -7; return NULL; }
        } else { j->rc = -8; return NULL; }

        if (len1 > 0 && len2 > 0 && len1 + len2 <= (int)sizeof(joined)) {
            int32_t id1 = -1, id2 = -1, id_out = -1;
            if (t->mode == 2) {
                uint8_t b1 = 0, b2 = 0;
                int bf1 = is_gemma_byte_token(part1, (size_t)len1, &b1);
                int bf2 = is_gemma_byte_token(part2, (size_t)len2, &b2);
                id1 = bf1 ? t->byte_ids[b1] : vocab_lookup(t, part1, (size_t)len1, fast_hash(part1, (size_t)len1));
                id2 = bf2 ? t->byte_ids[b2] : vocab_lookup(t, part2, (size_t)len2, fast_hash(part2, (size_t)len2));
                memcpy(joined, part1, (size_t)len1); memcpy(joined + len1, part2, (size_t)len2);
                id_out = vocab_lookup(t, joined, (size_t)(len1 + len2), fast_hash(joined, (size_t)(len1 + len2)));
                if (id1 >= 0 && id2 >= 0 && id_out >= 0) {
                    if (bf1 || bf2) j->has_bf_merge = 1;
                    else {
                        uint32_t raw_last_cp = 0; size_t rc1 = 0, rii = 0;
                        while (rii < (size_t)len1) { if (utf8_decode_cp(part1, rii, (size_t)len1, &raw_last_cp, &rc1) != 0) break; rii += rc1; }
                        int raw_ok = (rii == (size_t)len1);
                        int nl1 = gemma_norm_u2581_to_space(part1, (size_t)len1, norm1, sizeof(norm1));
                        int nl2 = gemma_norm_u2581_to_space(part2, (size_t)len2, norm2, sizeof(norm2));
                        if (nl1 > 0 && nl2 > 0) {
                            uint32_t last_cp = 0, first_cp = 0; size_t c1 = 0, c2 = 0, ii = 0;
                            while (ii < (size_t)nl1) { if (utf8_decode_cp(norm1, ii, (size_t)nl1, &last_cp, &c1) != 0) break; ii += c1; }
                            if (ii == (size_t)nl1 && utf8_decode_cp(norm2, 0, (size_t)nl2, &first_cp, &c2) == 0) {
                                if (first_cp == ' ') {
                                    if (last_cp < 65536) j->bmp_can_pre_u2581[last_cp >> 3] |= (uint8_t)(1u << (last_cp & 7));
                                    else j->nonbmp_can_pre_u2581 = 1;
                                    if (raw_ok) {
                                        if (raw_last_cp < 65536) j->bmp_can_pre_u2581[raw_last_cp >> 3] |= (uint8_t)(1u << (raw_last_cp & 7));
                                        else j->nonbmp_can_pre_u2581 = 1;
                                    }
                                    if (last_cp == ' ') j->bmp_can_pre_u2581[0x2581 >> 3] |= (uint8_t)(1u << (0x2581 & 7));
                                } else if (last_cp < 128 && first_cp < 128) {
                                    j->can_join_ascii[last_cp][first_cp] = 1;
                                }
                            }
                        }
                    }
                }
            } else {
                id1 = vocab_lookup(t, part1, (size_t)len1, fast_hash(part1, (size_t)len1));
                id2 = vocab_lookup(t, part2, (size_t)len2, fast_hash(part2, (size_t)len2));
                memcpy(joined, part1, (size_t)len1); memcpy(joined + len1, part2, (size_t)len2);
                id_out = vocab_lookup(t, joined, (size_t)(len1 + len2), fast_hash(joined, (size_t)(len1 + len2)));
            }
            if (id1 >= 0 && id2 >= 0 && id_out >= 0) {
                uint64_t pair = ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2;
                j->items[idx].merge = (MergeSlot){pair, idx + 1, id_out};
                if (insert_table_item(j, idx, mix64(pair)) < 0) { j->rc = -9; return NULL; }
            }
        }
    }
    if (parsed != j->count) j->rc = -10;
    return NULL;
}

void *vocab_parse_worker(void *);

static void *materialize_slots(void *arg) {
    TableJob *j = arg;
    for (uint32_t slot = j->start; slot < j->end; slot++) {
        uint32_t owner = __atomic_load_n(&j->owners[slot], __ATOMIC_RELAXED);
        if (!owner) continue;
        if (j->is_vocab) {
            VocabSlot word = j->items[owner - 1].word;
            j->t->vocab[slot] = word;
            if (j->t->vocab_tags) {
                j->t->vocab_tags[slot] = (uint8_t)word.tag;
                // Identical byte strings resolve to one owner before materialization.
                if (word.len == 2) {
                    const uint8_t *p = j->t->vocab_blob + word.offset;
                    if ((p[0] | p[1]) < 128) j->t->ascii_pair_token[p[0]][p[1]] = word.token_id;
                }
            }
        } else j->t->merges[slot] = j->items[owner - 1].merge;
    }
    return NULL;
}

static int run_table_jobs(TableJob *jobs, uint32_t count, void *(*fn)(void *)) {
    pthread_t threads[TABLE_PARTS];
    uint32_t started = 1;
    while (started < count && !pthread_create(&threads[started], NULL, fn, &jobs[started])) started++;
    if (started == count) fn(&jobs[0]);
    for (uint32_t i = 1; i < started; i++) pthread_join(threads[i], NULL);
    if (started != count) return -1;
    for (uint32_t i = 0; i < count; i++) if (jobs[i].rc) return -1;
    return 0;
}

static int build_table(BpeTables *t, const uint8_t *buf, size_t len, const JsonSplitPlan *plan, int is_vocab) {
    if (!plan || !plan->parts || plan->parts > TABLE_PARTS || plan->start >= plan->end ||
        plan->end > len || plan->entries > (1u << 30)) return -1;
    uint32_t parts = plan->parts, capacity = 2;
    while (capacity < plan->entries * 2u) capacity *= 2;
    if (is_vocab) {
        t->vocab_mask = capacity - 1;
        t->vocab = calloc(capacity, sizeof(VocabSlot));
        if (t->ignore_merges) {
            t->vocab_tags = calloc(capacity, sizeof(uint8_t));
            if (!t->vocab_tags) return -1;
        }
        t->vocab_blob = malloc(plan->end - plan->start);
        if (!t->vocab || !t->vocab_blob) return -1;
    } else {
        t->merge_mask = capacity - 1;
        t->merges = calloc(capacity, sizeof(MergeSlot));
        if (!t->merges) return -1;
    }
    int rc = -1;
    TableJob *jobs = calloc(parts, sizeof(TableJob));
    TableItem *items = malloc((size_t)(plan->entries + 1) * sizeof(TableItem));
    uint32_t *owners = calloc(capacity, sizeof(*owners));
    if (!jobs || !items || !owners) goto done;
    uint32_t first = 0, next = plan->start + 1;
    for (uint32_t k = 0; k < parts; k++) {
        TableJob *j = jobs + k;
        j->t = t; j->buf = buf; j->items = items; j->owners = owners;
        j->is_vocab = is_vocab; j->mask = capacity - 1;
        j->start = plan->starts[k]; j->end = plan->ends[k];
        j->first = first; j->count = plan->counts[k];
        if (j->start != next || j->start > j->end || j->end >= plan->end ||
            j->count > plan->entries - first) goto done;
        j->blob_off = j->start - plan->start;
        first += j->count; next = j->end + 1;
    }
    if (first != plan->entries || next != plan->end) goto done;
    if (run_table_jobs(jobs, parts, is_vocab ? vocab_parse_worker : merge_parse_worker)) goto done;
    for (uint32_t k = 0; k < parts; k++) {
        TableJob *j = jobs + k;
        if (is_vocab) {
            t->vocab_count += j->count - j->duplicates;
            for (int b = 0; b < 256; b++) if (j->byte_ids[b] >= 0) t->byte_ids[b] = j->byte_ids[b];
            for (int b = 0; b < 128; b++) if (j->ascii_sym[b] >= 0) t->ascii_sym[b] = j->ascii_sym[b];
            if (j->u2581_id >= 0) t->u2581_id = j->u2581_id;
        } else if (t->mode == 2) {
            for (int a = 0; a < 128; a++) for (int b = 0; b < 128; b++)
                t->can_join_ascii[a][b] |= j->can_join_ascii[a][b];
            for (int i = 0; i < 8192; i++) t->bmp_can_pre_u2581[i] |= j->bmp_can_pre_u2581[i];
            t->nonbmp_can_pre_u2581 |= j->nonbmp_can_pre_u2581;
            t->has_bf_merge |= j->has_bf_merge;
        }
        j->start = (uint64_t)capacity * k / parts;
        j->end = (uint64_t)capacity * (k + 1) / parts;
    }
    if (is_vocab) {
        for (int b = 0; b < 256; b++) if (t->byte_ids[b] < 0) goto done;
        if (t->mode == 2 && t->u2581_id < 0) goto done;
    }
    rc = run_table_jobs(jobs, parts, materialize_slots);
done:
    free(jobs); free(items); free(owners);
    return rc;
}

BpeTables *bpe_create_from_json_plan(
    const uint8_t *json, size_t json_len, const JsonSplitPlan *vocab, const JsonSplitPlan *merges,
    const uint8_t *special_first2, uint32_t n_special2,
    const uint8_t *special_single, uint32_t n_special1,
    const uint8_t *added_bytes, const uint16_t *added_lens, const int32_t *added_ids, uint32_t n_added,
    uint8_t all_simple_added, int mode, int pat_kind, int ignore_merges, int has_nfc,
    const uint8_t *bmp_table, const AstralRun *astral_runs, uint32_t n_astral_runs,
    uint32_t *out_vocab_count
) {
    if (!json || json_len > INT32_MAX) return NULL;
    BpeTables *t = (BpeTables *)calloc(1, sizeof(BpeTables));
    if (!t) return NULL;
    t->mode = mode; t->pat_kind = pat_kind; t->ignore_merges = ignore_merges; t->has_nfc = has_nfc;
    t->bmp_table = bmp_table; t->astral_runs = astral_runs; t->n_astral_runs = n_astral_runs;
    t->single_first_byte = -1; t->u2581_id = -1;
    init_gpt2_cp_to_byte(t->cp_to_byte);
    memset(t->ascii_pair_token, 0xff, sizeof(t->ascii_pair_token));
    for (int i = 0; i < 256; i++) t->byte_ids[i] = -1;
    for (int i = 0; i < 128; i++) t->ascii_sym[i] = -1;
    for (uint32_t i = 0; i < ADDED_4B_BUCKETS; i++) t->added_4b_head[i] = -1;
    for (uint32_t i = 0; i < 256; i++) t->added_short_head[i] = -1;
    if (build_table(t, json, json_len, vocab, 1) || build_table(t, json, json_len, merges, 0)) {
        bpe_free(t); return NULL;
    }
    if (mode == 1) {
        for (uint32_t a = 0; a < 128; a++) for (uint32_t b = 0; b < 128; b++) {
            uint64_t pair = ((uint64_t)(uint32_t)t->byte_ids[a] << 32) | (uint32_t)t->byte_ids[b];
            MergeSlot m = lookup_merge_pair(t, pair);
            t->ascii_pair[a][b] = ((uint64_t)m.rank << 32) | (uint32_t)m.new_id;
            if (t->ascii_pair_token[a][b] < 0) t->ascii_pair_token[a][b] = m.new_id;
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
        size_t off = 0;
        for (uint32_t i = 0; i < n_added; i++) {
            uint16_t alen = added_lens[i];
            if (alen == 0 || alen > 64) { bpe_free(t); return NULL; }
            memcpy(t->added[i].bytes, added_bytes + off, alen);
            t->added[i].len = alen; t->added[i].token_id = added_ids[i]; t->added[i].next_idx = -1;
            uint8_t b0 = t->added[i].bytes[0];
            if (!t->special_first[b0]) {
                t->special_first[b0] = 1;
                if (t->n_first < 4) t->first_bytes[t->n_first] = b0;
                t->n_first++;
            }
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
        if (t->n_first == 1) t->single_first_byte = t->first_bytes[0];
        if (t->n_first == 3) t->first_bytes[3] = t->first_bytes[2];
    }
    if (out_vocab_count) *out_vocab_count = t->vocab_count;
    return t;
}
#endif
"""
)

# ---------------------------------------------------------------------------
# Worker-local piece caches, split-local memo and merge operations
# ---------------------------------------------------------------------------

_C_ENCODE_SHARED = (
    _C_COMMON_HDR
    + r"""
#define PAIR_SLOTS 2048u
#define L1_BITS 9
#define L2_BITS 12
#define LONG_SLOTS 2048u
#define MEMO_PROBES 2u

typedef struct {
    uint64_t head, tail;
    int32_t ids[3];
    uint8_t len, count, victim;
} L1Hit, L2Hit;
_Static_assert(sizeof(L1Hit) == 32, "one two-way set per cache line");

typedef struct {
    uint8_t byte_len, n_ids;
    uint8_t bytes[30];
    int32_t ids[6];
} PieceValue;

typedef struct { uint64_t hash; PieceValue value; } LongCacheSlot;
typedef struct { _Atomic uint64_t tag; PieceValue value; } MemoSlot;
typedef struct { MemoSlot *slots; uint32_t mask; } SharedMemo;
_Static_assert(sizeof(LongCacheSlot) == 64, "one long piece per cache line");
_Static_assert(sizeof(MemoSlot) == 64, "one memo slot per cache line");

typedef struct {
    L1Hit l1[1u << L1_BITS];
    L2Hit l2[1u << L2_BITS][2];
    MergeSlot pairs[PAIR_SLOTS];
    LongCacheSlot lng[LONG_SLOTS];
    SharedMemo memo;
} ThreadCache;
_Static_assert(sizeof(ThreadCache) <= 432u * 1024u + 64u, "bound each worker's cache footprint");

#if !defined(BL_UNIT) || BL_UNIT == 3
typedef int (*PieceEncoder)(const BpeTables *, ThreadCache *, const uint8_t *, size_t, int32_t *, size_t);

static inline int encode_cached(
    const BpeTables *t, ThreadCache *tc, const uint8_t *p, size_t len, size_t readable,
    int32_t *out, size_t avail, PieceEncoder encode
) {
    if (len > 16 || readable < 8) return encode(t, tc, p, len, out, avail);
    /* Every piece is nonempty. Both loads are inside the span even at its last byte. */
    size_t prefix = len < 8 ? len : 8;
    uint64_t mask = UINT64_MAX >> ((8 - prefix) * 8);
    uint64_t head, tail;
    memcpy(&head, p, 8);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    head = __builtin_bswap64(head);
#endif
    head &= mask;
    uint64_t h = (head ^ ((uint64_t)len << 56)) * UINT64_C(0x9e3779b97f4a7c15);
    L1Hit *first = &tc->l1[h >> (64 - L1_BITS)];
    if (((first->head ^ head) | (first->len ^ len)) == 0) {
        out[0] = first->ids[0];
        return 1;
    }
    memcpy(&tail, p + len - prefix, 8);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    tail = __builtin_bswap64(tail);
#endif
    tail &= mask;
    L2Hit *set = tc->l2[h >> (64 - L2_BITS)];
    L2Hit *slot = set;
    if ((slot->head ^ head) | (slot->tail ^ tail) | (slot->len ^ len)) {
        slot++;
        if ((slot->head ^ head) | (slot->tail ^ tail) | (slot->len ^ len)) {
            int k = encode(t, tc, p, len, out, avail);
            /* Lower token IDs tend to occur more often in a BPE vocabulary. Only
               a miss can replace a resident entry or advance the L2 victim. */
            if (k == 1 && len <= 8 && (!first->len || out[0] < first->ids[0])) {
                first->head = head;
                first->len = (uint8_t)len;
                first->ids[0] = out[0];
            } else if (k > 0 && k <= 3 && (size_t)k <= avail) {
                slot = &set[set->victim];
                set->victim ^= 1;
                slot->head = head;
                slot->tail = tail;
                slot->len = (uint8_t)len;
                slot->count = (uint8_t)k;
                slot->ids[0] = out[0];
                if (k > 1) slot->ids[1] = out[1];
                if (k > 2) slot->ids[2] = out[2];
            }
            return k;
        }
    }
    out[0] = slot->ids[0];
    if (slot->count > 1 && avail > 1) {
        out[1] = slot->ids[1];
        if (slot->count == 3 && avail > 2) out[2] = slot->ids[2];
    }
    return slot->count;
}

static inline int piece_cache_find(
    ThreadCache *tc, const uint8_t *p, size_t len, uint64_t h, int32_t *out, size_t max_out, MemoSlot **vacant
) {
    LongCacheSlot *local = &tc->lng[(uint32_t)h & (LONG_SLOTS - 1u)];
    const PieceValue *v = &local->value;
    if (local->hash != h || v->byte_len != len || memcmp(v->bytes, p, len)) {
        if (!tc->memo.slots) return -1;
        uint32_t i = 0;
        for (; i < MEMO_PROBES; i++) {
            MemoSlot *slot = &tc->memo.slots[((uint32_t)h + i) & tc->memo.mask];
            uint64_t tag = atomic_load_explicit(&slot->tag, memory_order_acquire);
            /* Never skip a busy slot to publish a duplicate in the next one. */
            if (tag < 2) {
                if (!tag) *vacant = slot;
                return -1;
            }
            if (tag != (h | 2u) || slot->value.byte_len != len || memcmp(slot->value.bytes, p, len)) continue;
            /* Published values stay immutable until all workers join. Short hits
               go straight to L1 or L2 without another 64-byte copy. */
            v = &slot->value;
            break;
        }
        if (i == MEMO_PROBES) return -1;
    }
    if (v->n_ids == 1) out[0] = v->ids[0];
    else {
        size_t count = v->n_ids < max_out ? v->n_ids : max_out;
        memcpy(out, v->ids, count * sizeof(*out));
    }
    return v->n_ids;
}

static inline void piece_cache_store(
    ThreadCache *tc, const uint8_t *p, size_t len, uint64_t h, const int32_t *ids, int n, MemoSlot *vacant
) {
    LongCacheSlot *slot = &tc->lng[(uint32_t)h & (LONG_SLOTS - 1u)];
    if (len > sizeof(slot->value.bytes) || n > 6 || (!vacant && len <= 16 && n <= 3)) return;
    slot->hash = h;
    slot->value.byte_len = (uint8_t)len;
    slot->value.n_ids = (uint8_t)n;
    memcpy(slot->value.bytes, p, len);
    memcpy(slot->value.ids, ids, (size_t)n * sizeof(*ids));
    uint64_t empty = 0;
    if (vacant && atomic_compare_exchange_strong_explicit(&vacant->tag, &empty, 1,
                                                          memory_order_relaxed, memory_order_relaxed)) {
        vacant->value = slot->value;
        atomic_store_explicit(&vacant->tag, h | 2u, memory_order_release);
    }
}
#endif

static inline MergeSlot merge_lookup(const BpeTables *t, ThreadCache *tc, int32_t left, int32_t right) {
    uint64_t pair = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint32_t hash = (uint32_t)left * 0x9e3779b1u ^ (uint32_t)right * 0x85ebca6bu;
    MergeSlot *entry = &tc->pairs[hash & (PAIR_SLOTS - 1u)];
    /* Token IDs are nonnegative. Use the spare high bit to distinguish (0, 0) from an empty entry. */
    uint64_t tag = pair | (1ULL << 63);
    if (entry->pair != tag) {
        *entry = lookup_merge_pair(t, pair);
        entry->pair = tag;
    }
    return *entry;
}

static inline MergeSlot initial_pair(const BpeTables *t, ThreadCache *tc, const uint8_t *p,
                                     const int32_t *syms, int i) {
    if (p && (p[i] | p[i + 1]) < 128) {
        uint64_t pair = t->ascii_pair[p[i]][p[i + 1]];
        return (MergeSlot){0, (uint32_t)(pair >> 32), (int32_t)pair};
    }
    return merge_lookup(t, tc, syms[i], syms[i + 1]);
}

__attribute__((visibility("hidden")))
int merge_long_piece(const BpeTables *, ThreadCache *, const uint8_t *, int32_t *, int, int32_t *, size_t);

#if !defined(BL_UNIT) || BL_UNIT == 1
typedef struct { uint64_t key; } HeapItem;

static inline void heap_push(HeapItem *h, size_t *hsize, uint64_t key) {
    size_t i = (*hsize)++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (h[p].key <= key) break;
        h[i] = h[p]; i = p;
    }
    h[i].key = key;
}

static inline uint64_t heap_pop(HeapItem *h, size_t *hsize) {
    uint64_t top = h[0].key;
    size_t n = --(*hsize);
    if (n > 0) {
        uint64_t x = h[n].key;
        size_t i = 0;
        while ((i << 1) + 1 < n) {
            size_t l = (i << 1) + 1, r = l + 1;
            size_t c = (r < n && h[r].key < h[l].key) ? r : l;
            if (x <= h[c].key) break;
            h[i] = h[c]; i = c;
        }
        h[i].key = x;
    }
    return top;
}

int merge_long_piece(const BpeTables *t, ThreadCache *tc, const uint8_t *raw,
                   int32_t *syms, int n, int32_t *out_ids, size_t max_out) {
    int32_t sp[256], sn[256]; HeapItem sh[768];
    int32_t *prev = (n <= 256) ? sp : (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *next = (n <= 256) ? sn : (int32_t *)malloc((size_t)n * sizeof(int32_t));
    HeapItem *heap = (n <= 256) ? sh : (HeapItem *)malloc((3 * (size_t)n + 8) * sizeof(HeapItem));
    if (!prev || !next || !heap) { if (n > 256) { free(prev); free(next); free(heap); } return -1; }
    for (int i = 0; i < n; i++) { prev[i] = i - 1; next[i] = (i + 1 < n) ? (i + 1) : -1; }
    size_t hsize = 0;
    for (int i = 0; i < n - 1; i++) {
        MergeSlot ms = initial_pair(t, tc, raw, syms, i);
        if (ms.rank != 0) heap_push(heap, &hsize, ((uint64_t)ms.rank << 32) | (uint32_t)i);
    }
    while (hsize > 0) {
        uint64_t top = heap_pop(heap, &hsize);
        uint32_t rank = (uint32_t)(top >> 32); int i = (int)(uint32_t)top;
        if (syms[i] < 0) continue;
        int j = next[i]; if (j < 0 || syms[j] < 0) continue;
        MergeSlot ms = merge_lookup(t, tc, syms[i], syms[j]);
        if (ms.rank != rank) continue;
        syms[i] = ms.new_id; syms[j] = -1;
        int nj = next[j]; next[i] = nj; if (nj >= 0) prev[nj] = i;
        int pi = prev[i];
        if (pi >= 0) { MergeSlot ml = merge_lookup(t, tc, syms[pi], syms[i]); if (ml.rank != 0) heap_push(heap, &hsize, ((uint64_t)ml.rank << 32) | (uint32_t)pi); }
        if (nj >= 0) { MergeSlot mr = merge_lookup(t, tc, syms[i], syms[nj]); if (mr.rank != 0) heap_push(heap, &hsize, ((uint64_t)mr.rank << 32) | (uint32_t)i); }
    }
    int out_cnt = 0;
    for (int cur = 0; cur >= 0; cur = next[cur]) { if ((size_t)out_cnt < max_out) out_ids[out_cnt] = syms[cur]; out_cnt++; }
    if (n > 256) { free(prev); free(next); free(heap); }
    return out_cnt;
}

#endif

#if !defined(BL_UNIT) || BL_UNIT == 3
static inline __attribute__((always_inline)) int bpe_merge_syms(const BpeTables *t, ThreadCache *tc, const uint8_t *raw,
                   int32_t *syms, int n, int32_t *out_ids, size_t max_out) {
    if (n <= 0) return 0;
    if (n == 1) { if (max_out > 0) out_ids[0] = syms[0]; return 1; }
    if (n > 24) return merge_long_piece(t, tc, raw, syms, n, out_ids, max_out);
    /* Unaffected edges keep their ranks. Visit live positions in order for leftmost ties. */
    MergeSlot edges[24];
    uint32_t live = (1u << n) - 1u, candidates = 0;
    for (int i = 0; i + 1 < n; i++) {
        edges[i] = initial_pair(t, tc, raw, syms, i);
        if (edges[i].rank) candidates |= 1u << i;
    }
    while (candidates) {
        int i = __builtin_ctz(candidates);
        for (uint32_t bits = candidates & (candidates - 1); bits; bits &= bits - 1) {
            int k = __builtin_ctz(bits);
            if (edges[k].rank < edges[i].rank) i = k;
        }
        uint32_t before = live & ((1u << i) - 1u);
        uint32_t after = live & ~((2u << i) - 1u);
        uint32_t removed = after & -after;
        syms[i] = edges[i].new_id;
        live ^= removed;
        candidates &= ~(removed | (1u << i));
        after ^= removed;
        if (after) {
            edges[i] = merge_lookup(t, tc, syms[i], syms[__builtin_ctz(after)]);
            if (edges[i].rank) candidates |= 1u << i;
        }
        if (before) {
            int j = 31 - __builtin_clz(before);
            edges[j] = merge_lookup(t, tc, syms[j], syms[i]);
            candidates &= ~(1u << j);
            if (edges[j].rank) candidates |= 1u << j;
        }
    }
    int count = 0;
    for (; live; live &= live - 1) {
        if ((size_t)count < max_out) out_ids[count] = syms[__builtin_ctz(live)];
        count++;
    }
    return count;
}
#endif

static inline int grow_tok_buf(int32_t **buf, uint64_t *cap, uint64_t needed) {
    if (needed <= *cap) return 0;
    if (needed > SIZE_MAX / sizeof(int32_t)) return -1;
    uint64_t nc = (*cap) ? (*cap) : 65536u;
    while (nc < needed) nc *= 2u;
    if (nc > SIZE_MAX / sizeof(int32_t)) nc = needed;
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
typedef struct { int32_t *tokens; uint64_t used, capacity; } WorkerTokens;

typedef struct {
    const BpeTables *t; const ChunkDesc *chunks; uint32_t n_chunks;
    uint32_t g_start; uint32_t g_end; uint64_t token_start;
    int64_t raw_cap; int64_t post_eos_cap; int append_eos; int32_t eos_id;
    WorkerTokens *worker; uint64_t n_tokens; uint32_t *doc_lens; uint32_t n_docs; uint32_t n_valid_docs;
    FallbackDoc *fallbacks; uint32_t n_fallbacks; int rc;
} EncodeJob;

typedef struct {
    uint64_t tokens_ptr; uint64_t n_tokens; uint64_t doc_lens_ptr;
    uint32_t n_docs; uint32_t n_valid_docs; uint32_t g_start; uint32_t n_fallbacks; uint64_t fallbacks_ptr;
    uint64_t tokens_base; uint64_t worker_n_tokens;
} EncodeShardOut;
"""
)

_C_ENCODE_DRIVER_TAIL = r"""
#if !defined(BL_UNIT) || BL_UNIT == 1
static inline uint64_t byte_matches(uint64_t word, uint8_t b) {
    const uint64_t lo = 0x0101010101010101ULL;
    uint64_t x = word ^ (lo * b);
    return (x - lo) & ~x & (lo << 7);
}

static inline size_t find_added_start(const BpeTables *t, const uint8_t *s, size_t i, size_t n) {
    if (t->single_first_byte >= 0) {
        const uint8_t *hit = memchr(s + i, t->single_first_byte, n - i);
        return hit ? (size_t)(hit - s) : n;
    }
    if (t->n_first >= 2 && t->n_first <= 4) {
        const uint8_t *b = t->first_bytes;
#ifdef __AVX2__
        /* Use native vector types so the cold compiler needs no platform intrinsic headers. */
        typedef char Bytes32 __attribute__((vector_size(32)));
        while (n - i >= 32) {
            Bytes32 bytes;
            memcpy(&bytes, s + i, sizeof(bytes));
            Bytes32 found = (bytes == (char)b[0]) | (bytes == (char)b[1]);
            if (t->n_first > 2) found |= (bytes == (char)b[2]) | (bytes == (char)b[3]);
            unsigned mask = (unsigned)__builtin_ia32_pmovmskb256(found);
            if (mask) return i + __builtin_ctz(mask);
            i += 32;
        }
#endif
        while (n - i >= 8) {
            uint64_t word;
            memcpy(&word, s + i, sizeof(word));
            uint64_t found = byte_matches(word, b[0]) | byte_matches(word, b[1]);
            if (t->n_first > 2) found |= byte_matches(word, b[2]) | byte_matches(word, b[3]);
            if (found) break;
            i += 8;
        }
    }
    while (i < n && !t->special_first[s[i]]) i++;
    return i;
}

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
        while (i < n && doc_toks < tok_limit) {
            i = find_added_start(t, s, i, n);
            if (i == n) break;
            uint8_t b = s[i];
            int candidate = t->special_single[b] || (i + 1 < n && t->special_pair[((uint16_t)b << 8) | s[i + 1]]);
            int m = candidate ? match_added_at(t, s, i, n) : -1;
            if (m < 0) { i++; continue; }
            if (i > doc_pos) {
                int rc = encode_span_mode(t, tc, s, doc_pos, i, tok_limit, &doc_toks, out_buf_io, out_cap_io, out_cur_io);
                if (rc != 0) { *out_cur_io = saved_cur; return rc; }
            }
            if (doc_toks >= tok_limit) break;
            if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + 1) != 0) { *out_cur_io = saved_cur; return -1; }
            (*out_buf_io)[(*out_cur_io)++] = t->added[m].token_id;
            doc_toks++;
            i += t->added[m].len;
            doc_pos = i;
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

static void encode_shard(EncodeJob *j, ThreadCache *tc, WorkerTokens *output) {
    j->n_docs = j->g_end - j->g_start;
    j->token_start = output->used;
    uint32_t *dlens = j->doc_lens;
    uint32_t valid_cnt = 0;
    uint64_t tok_limit = (j->raw_cap >= 0) ? (uint64_t)j->raw_cap
                       : (j->post_eos_cap >= 0) ? (uint64_t)j->post_eos_cap
                       : (uint64_t)0x7FFFFFFFFFFFFFFFULL;
    FallbackDoc *fbs = NULL; uint32_t fb_cnt = 0, fb_cap = 0;
    uint32_t ck = 0;
    while (ck + 1 < j->n_chunks && j->chunks[ck].global_doc_start + j->chunks[ck].n_docs <= j->g_start) ck++;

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
        // A pretoken can span a whole LargeString document. Native symbol counts use int.
        int rc = slen > INT32_MAX ? 1 : encode_doc_direct(j->t, tc, c->str_bytes + b0, slen, tok_limit,
            j->append_eos, j->eos_id, j->post_eos_cap, &output->tokens, &output->capacity, &output->used, &dlen);
        if (rc < 0) { free(fbs); j->rc = -2; return; }
        if (rc == 1) {
            if (fb_cnt == fb_cap) {
                fb_cap = fb_cap ? fb_cap * 2 : 64;
                FallbackDoc *nf = (FallbackDoc *)realloc(fbs, fb_cap * sizeof(FallbackDoc));
                if (!nf) { free(fbs); j->rc = -3; return; }
                fbs = nf;
            }
            fbs[fb_cnt++] = (FallbackDoc){gd, ck, rd};
            dlens[ld] = DOC_FALLBACK_SENTINEL;
        } else {
            dlens[ld] = dlen;
            if (dlen > 0) valid_cnt++;
        }
    }
    j->n_tokens = output->used - j->token_start;
    j->n_valid_docs = valid_cnt; j->fallbacks = fbs; j->n_fallbacks = fb_cnt; j->rc = 0;
}

/* An atomic claim assigns each contiguous shard once. Worker caches survive the next
   claim. Only the order of execution changes, never the order of rows or pack batches. */
typedef struct {
    EncodeJob *jobs;
    uint32_t count, next, next_worker;
    uint64_t initial_capacity;
    SharedMemo memo;
    WorkerTokens workers[64];
} EncodeQueue;

static void *encode_worker(void *arg) {
    EncodeQueue *queue = arg;
    void *storage = calloc(1, sizeof(ThreadCache) + 63u);
    ThreadCache *tc = (ThreadCache *)(((uintptr_t)storage + 63u) & ~(uintptr_t)63u);
    if (!storage) {
        uint32_t k = __atomic_fetch_add(&queue->next, 1, __ATOMIC_RELAXED);
        if (k < queue->count) queue->jobs[k].rc = -1;
        return NULL;
    }
    tc->memo = queue->memo;
    uint32_t worker = __atomic_fetch_add(&queue->next_worker, 1, __ATOMIC_RELAXED);
    WorkerTokens output = {0};
    if (queue->initial_capacity && queue->initial_capacity <= SIZE_MAX / sizeof(int32_t)) {
        output.tokens = malloc(queue->initial_capacity * sizeof(int32_t));
        if (output.tokens) output.capacity = queue->initial_capacity;
    }
    for (;;) {
        uint32_t k = __atomic_fetch_add(&queue->next, 1, __ATOMIC_RELAXED);
        if (k >= queue->count) break;
        queue->jobs[k].worker = &queue->workers[worker];
        encode_shard(&queue->jobs[k], tc, &output);
        if (queue->jobs[k].rc) break;
    }
    /* Resolve offsets after the last realloc. Python retains the worker allocation
       for as long as any one of its (possibly nonconsecutive) shards is live. */
    if (!output.used) {
        free(output.tokens);
        output.tokens = NULL;
    } else if (output.capacity > output.used) {
        int32_t *trimmed = realloc(output.tokens, output.used * sizeof(int32_t));
        if (trimmed) output.tokens = trimmed;
    }
    queue->workers[worker] = output;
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
    uint32_t eff_t = num_threads > total_docs ? total_docs : num_threads;
    if (total_docs < 256) eff_t = 1;
    if (n_jobs > total_docs) n_jobs = total_docs;
    if (n_jobs < eff_t) return -1;

    uint64_t total_bytes = 0;
    for (uint32_t c = 0; c < n_chunks; c++) {
        uint32_t nd = chunks[c].n_docs;
        if (nd == 0) continue;
        uint64_t b0 = chunks[c].off64 ? (uint64_t)chunks[c].off64[0] : (uint64_t)(uint32_t)chunks[c].off32[0];
        uint64_t b1 = chunks[c].off64 ? (uint64_t)chunks[c].off64[nd] : (uint64_t)(uint32_t)chunks[c].off32[nd];
        total_bytes += (b1 - b0);
    }

    EncodeJob *jobs = calloc(n_jobs, sizeof(*jobs));
    uint32_t *doc_lens = malloc((size_t)total_docs * sizeof(*doc_lens));
    if (!jobs || !doc_lens) { free(jobs); free(doc_lens); return -1; }
    pthread_t tids[64];
    uint32_t cur_doc = 0, cur_ck = 0; uint64_t rem_bytes = total_bytes;
    for (uint32_t w = 0; w < n_jobs; w++) {
        uint32_t rem_w = n_jobs - w, d0 = cur_doc, d1 = total_docs; uint64_t w_bytes = 0;
        if (rem_w == 1) { d1 = total_docs; w_bytes = rem_bytes; }
        else {
            uint64_t target = rem_bytes / rem_w; uint32_t max_d1 = total_docs - (rem_w - 1);
            d1 = d0;
            while (d1 < max_d1 && (d1 == d0 || w_bytes < target)) {
                while (cur_ck + 1 < n_chunks && d1 >= chunks[cur_ck].global_doc_start + chunks[cur_ck].n_docs) cur_ck++;
                const ChunkDesc *c = &chunks[cur_ck];
                uint32_t rd = d1 - c->global_doc_start, step = c->n_docs - rd;
                if (step > 64) step = 64;
                if (d1 + step > max_d1) step = max_d1 - d1;
                uint64_t b0 = c->off64 ? (uint64_t)c->off64[rd] : (uint64_t)(uint32_t)c->off32[rd];
                uint64_t b1 = c->off64 ? (uint64_t)c->off64[rd + step] : (uint64_t)(uint32_t)c->off32[rd + step];
                w_bytes += (b1 - b0); d1 += step;
            }
            rem_bytes = (w_bytes < rem_bytes) ? (rem_bytes - w_bytes) : 0;
        }
        cur_doc = d1;
        jobs[w].t = t; jobs[w].chunks = chunks; jobs[w].n_chunks = n_chunks;
        jobs[w].g_start = d0; jobs[w].g_end = d1; jobs[w].doc_lens = doc_lens + d0;
        jobs[w].raw_cap = raw_cap; jobs[w].post_eos_cap = post_eos_cap;
        jobs[w].append_eos = append_eos; jobs[w].eos_id = eos_id;
    }
    uint64_t estimate = total_bytes / 3 + total_docs;
    uint64_t limit = raw_cap >= 0 ? (uint64_t)raw_cap + append_eos
                   : post_eos_cap >= 0 ? (uint64_t)post_eos_cap : UINT64_MAX;
    if (limit < estimate / total_docs) estimate = limit * total_docs;
    EncodeQueue queue = {.jobs = jobs, .count = n_jobs, .initial_capacity = estimate / eff_t};
    void *memo_storage = NULL;
    if (eff_t > 1) {
        uint32_t slots = 1u << 12;
        while (slots < total_bytes / 128u && slots < (1u << 19)) slots <<= 1;
        memo_storage = calloc(slots + 1u, sizeof(MemoSlot));
        if (!memo_storage) { free(jobs); free(doc_lens); return -1; }
        uintptr_t mask = sizeof(MemoSlot) - 1u;
        queue.memo.slots = (MemoSlot *)(((uintptr_t)memo_storage + mask) & ~mask);
        queue.memo.mask = slots - 1u;
    }
    uint32_t next_worker = 1;
    for (; next_worker < eff_t; next_worker++) {
        if (pthread_create(&tids[next_worker], NULL, encode_worker, &queue) != 0) break;
    }
    int rc = next_worker == eff_t ? 0 : -10;
    if (!rc) encode_worker(&queue);
    for (uint32_t k = 1; k < next_worker; k++) pthread_join(tids[k], NULL);
    free(memo_storage);
    for (uint32_t w = 0; w < n_jobs && !rc; w++) rc = jobs[w].rc;
    if (rc) {
        for (uint32_t k = 0; k < eff_t; k++) free(queue.workers[k].tokens);
        for (uint32_t k = 0; k < n_jobs; k++) free(jobs[k].fallbacks);
        free(doc_lens);
        free(jobs);
        return rc;
    }
    for (uint32_t w = 0; w < n_jobs; w++) {
        WorkerTokens *worker = jobs[w].worker;
        int32_t *tokens = jobs[w].n_tokens ? worker->tokens + jobs[w].token_start : NULL;
        out_shards[w] = (EncodeShardOut){
            (uint64_t)(uintptr_t)tokens, jobs[w].n_tokens,
            (uint64_t)(uintptr_t)jobs[w].doc_lens, jobs[w].n_docs,
            jobs[w].n_valid_docs, jobs[w].g_start, jobs[w].n_fallbacks,
            (uint64_t)(uintptr_t)jobs[w].fallbacks, (uintptr_t)worker->tokens, worker->used
        };
    }
    free(jobs);
    *out_n_shards = n_jobs;
    return 0;
}
#endif
"""

# ---------------------------------------------------------------------------
# ByteLevel encoder
# ---------------------------------------------------------------------------

_C_ENCODE_BL_SRC = (
    _C_ENCODE_SHARED
    + r"""
/* The same translation unit also builds as separate objects for parallel cold starts. */
__attribute__((visibility("hidden")))
size_t next_pretoken_utf8(const BpeTables *, const uint8_t *, size_t, size_t, int *);
__attribute__((visibility("hidden")))
int encode_span_mode(const BpeTables *, ThreadCache *, const uint8_t *, size_t, size_t, uint64_t,
                     uint64_t *, int32_t **, uint64_t *, uint64_t *);

#if !defined(BL_UNIT) || BL_UNIT == 1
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

/* The generic regex calls this at every state transition. Keep one Unicode decoder
   in the library and leave the ASCII branch in the pretoken loop. */
static int next_cp_cls(const BpeTables *t, const uint8_t *s, size_t pos, size_t n, uint32_t *cp_out, size_t *clen_out, uint8_t *cls_out) {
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

static size_t match_contraction_utf8(const uint8_t *s, size_t p, size_t n) {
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

static inline int ascii_letter(uint8_t b) { return (uint8_t)((b | 32u) - 'a') < 26u; }
static inline int ascii_digit(uint8_t b) { return (uint8_t)(b - '0') < 10u; }
static inline int ascii_ws(uint8_t b) { return b == ' ' || (uint8_t)(b - '\t') <= 4u; }
static inline int ascii_punct(uint8_t b) {
    return b < 128 && !ascii_letter(b) && !ascii_digit(b) && !ascii_ws(b);
}

size_t next_pretoken_utf8(const BpeTables *t, const uint8_t *s, size_t i, size_t n, int *err_out) {
    uint8_t fb = s[i];
    if (fb < 128 && (t->pat_kind == 1 || t->pat_kind == 4)) {
        size_t p = i;
        if (ascii_digit(fb)) {
            if (t->pat_kind == 4) return i + 1;
            p++;
            while (p < n && p - i < 3 && ascii_digit(s[p])) p++;
            if (p == n || p - i == 3 || s[p] < 128) return p;
        } else {
            /* A single punctuation or space prefix belongs to a following word, before the punctuation branch. */
            if (!ascii_letter(fb) && fb != '\r' && fb != '\n' && i + 1 < n) p++;
            if (ascii_letter(s[p])) {
                while (p < n && (uint8_t)(s[p] - 'A') < 26u) p++;
                while (p < n && (uint8_t)(s[p] - 'a') < 26u) p++;
                if (p == n || s[p] < 128) return p + (t->pat_kind == 1 ? match_contraction_utf8(s, p, n) : 0);
            } else if (s[p] < 128) {
                p = i + (fb == ' ');
                if (p < n && ascii_punct(s[p])) {
                    do { p++; } while (p < n && ascii_punct(s[p]));
                    if (p == n || s[p] < 128) {
                        while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) p++;
                        return p;
                    }
                } else if (ascii_ws(fb)) {
                    p = i;
                    size_t newline_end = 0;
                    do {
                        if (s[p] == '\r' || s[p] == '\n') newline_end = p + 1;
                        p++;
                    } while (p < n && ascii_ws(s[p]));
                    if (p == n || s[p] < 128) {
                        if (newline_end) return newline_end;
                        return p < n && p > i + 1 ? p - 1 : p;
                    }
                }
            }
        }
        /* A non-ASCII continuation can extend or change the match. Restart at the original position. */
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

#endif

#if !defined(BL_UNIT) || BL_UNIT == 3
/* Keep the merge scratch space off the stack of the span loop. */
static __attribute__((noinline)) int merge_bytelevel_word(
    const BpeTables *t, ThreadCache *tc, const uint8_t *p, size_t len, int32_t *out_ids, size_t max_out,
    uint64_t h, MemoSlot *vacant
) {
    int32_t sw[256];
    int32_t *word = (len <= 256) ? sw : (int32_t *)malloc(len * sizeof(int32_t));
    if (!word) return -1;
    for (size_t i = 0; i < len; i++) word[i] = t->byte_ids[p[i]];
    int n = bpe_merge_syms(t, tc, p, word, (int)len, out_ids, max_out);
    if (len > 256) free(word);
    if (n >= 0 && (size_t)n <= max_out) piece_cache_store(tc, p, len, h, out_ids, n, vacant);
    return n;
}

static inline __attribute__((always_inline)) int bpe_encode_piece_bl(
    const BpeTables *t, ThreadCache *tc, const uint8_t *p, size_t len, int32_t *out_ids, size_t max_out
) {
    if (len == 1) {
        out_ids[0] = t->byte_ids[p[0]];
        return 1;
    }
    if (len == 2 && (p[0] | p[1]) < 128) {
        int32_t id = t->ascii_pair_token[p[0]][p[1]];
        if (id >= 0) {
            out_ids[0] = id;
            return 1;
        }
    }
    MemoSlot *vacant = NULL;
    uint64_t h = (len <= sizeof(tc->lng[0].value.bytes) || t->ignore_merges) ? fast_hash(p, len) : 0;
    if (len <= sizeof(tc->lng[0].value.bytes)) {
        int cached = piece_cache_find(tc, p, len, h, out_ids, max_out, &vacant);
        if (cached >= 0) return cached;
    }
    if (t->ignore_merges) {
        int32_t vid = vocab_lookup(t, p, len, h);
        if (vid >= 0) {
            if (max_out > 0) {
                out_ids[0] = vid;
                piece_cache_store(tc, p, len, h, out_ids, 1, vacant);
            }
            return 1;
        }
    }
    return merge_bytelevel_word(t, tc, p, len, out_ids, max_out, h, vacant);
}

#ifdef __AVX2__
/* Mark ends of consecutive ASCII pieces. An ambiguous prefix, whitespace run or Unicode
   continuation invalidates the rest of the mask; resume from the first unfinished piece. */
static inline uint32_t tekken_ends(const uint8_t *s) {
    typedef char Bytes32 __attribute__((vector_size(32)));
    typedef unsigned char U8x32 __attribute__((vector_size(32)));
    U8x32 v;
    memcpy(&v, s, sizeof(v));
    uint32_t high = __builtin_ia32_pmovmskb256((Bytes32)v);
    uint32_t letter = __builtin_ia32_pmovmskb256((Bytes32)(((v | 32) - 'a') < 26));
    uint32_t lower = letter & __builtin_ia32_pmovmskb256((Bytes32)(v << 2));
    uint32_t digit = __builtin_ia32_pmovmskb256((Bytes32)((v - '0') < 10));
    uint32_t space = __builtin_ia32_pmovmskb256((Bytes32)(v == ' '));
    uint32_t ctrl = __builtin_ia32_pmovmskb256((Bytes32)((v - '\t') < 5));
    uint32_t stop = high | (high >> 1) | ctrl | 0x80000000u;
    uint32_t prefix = ~(letter | digit);
    uint32_t following = ((letter | digit) >> 1) | ((space >> 1) & ~space);
    stop |= prefix & ~following;
    uint32_t ends = digit | (letter & ~(letter >> 1)) | (lower & ((letter & ~lower) >> 1))
                  | (prefix & ((digit | space) >> 1));
    return ends & (stop - 1u) & ~stop;
}
#endif

int encode_span_mode(
    const BpeTables *t, ThreadCache *tc, const uint8_t *s, size_t span_start, size_t span_end,
    uint64_t tok_limit, uint64_t *doc_toks_io, int32_t **out_buf_io, uint64_t *out_cap_io, uint64_t *out_cur_io
) {
    /* ByteLevel starts from one symbol per byte. Merges only shrink that upper bound. */
    size_t remaining = tok_limit - *doc_toks_io;
    size_t capacity = span_end - span_start;
    if (capacity > remaining) capacity = remaining;
    if (grow_tok_buf(out_buf_io, out_cap_io, *out_cur_io + capacity) != 0) return -1;
    int32_t *out = *out_buf_io + *out_cur_io;
    size_t used = 0;
#ifdef __AVX2__
    uint32_t ends = 0;
    size_t base = 0;
#endif
    for (size_t pos = span_start; pos < span_end && used < capacity;) {
        int err = 0;
        size_t next;
#ifdef __AVX2__
        if (!ends && span_end - pos >= 32 && t->pat_kind == 4) {
            ends = tekken_ends(s + pos);
            base = pos;
        }
        if (ends) {
            next = base + __builtin_ctz(ends) + 1;
            ends &= ends - 1;
        } else
#endif
        {
            next = next_pretoken_utf8(t, s, pos, span_end, &err);
            if (err || next <= pos) return 1;
        }
        size_t avail = capacity - used;
        size_t len = next - pos;
        int k = encode_cached(t, tc, s + pos, len, span_end - pos, out + used, avail, bpe_encode_piece_bl);
        if (k < 0) return -1;
        used += (size_t)k < avail ? (size_t)k : avail;
        pos = next;
    }
    *out_cur_io += used;
    *doc_toks_io += used;
    return 0;
}
#endif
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

static inline int encode_gemma_piece(
    const BpeTables *t, ThreadCache *tc, const uint8_t *p, size_t len, int32_t *out_ids, size_t max_out
) {
    if (len == 0) return 0;
    if (len == 1 && p[0] < 128) {
        int32_t sid = t->ascii_sym[p[0]];
        if (max_out > 0) out_ids[0] = (sid >= 0) ? sid : t->byte_ids[p[0]];
        return 1;
    }
    uint64_t h = 0;
    MemoSlot *vacant = NULL;
    if (len <= sizeof(tc->lng[0].value.bytes)) {
        h = fast_hash(p, len);
        int cached = piece_cache_find(tc, p, len, h, out_ids, max_out, &vacant);
        if (cached >= 0) return cached;
    }
    int32_t ss[256];
    int32_t *syms = (len <= 256) ? ss : (int32_t *)malloc(len * sizeof(int32_t));
    if (!syms) return -1;
    int n_syms = 0; size_t i = 0;
    while (i < len) {
        uint8_t b = p[i];
        if (b < 0x80) {
            int32_t sid = t->ascii_sym[b];
            syms[n_syms++] = (sid >= 0) ? sid : t->byte_ids[b];
            i++;
        } else {
            uint32_t cp = 0; size_t clen = 0;
            if (utf8_decode_cp(p, i, len, &cp, &clen) != 0) { if (len > 256) free(syms); return -4; }
            int32_t vid = vocab_lookup(t, p + i, clen, fast_hash(p + i, clen));
            if (vid >= 0) syms[n_syms++] = vid;
            else for (size_t k = 0; k < clen; k++) syms[n_syms++] = t->byte_ids[p[i + k]];
            i += clen;
        }
    }
    int out_n = bpe_merge_syms(t, tc, NULL, syms, n_syms, out_ids, max_out);
    if (len > 256) free(syms);
    if (out_n >= 0 && (size_t)out_n <= max_out) piece_cache_store(tc, p, len, h, out_ids, out_n, vacant);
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
        int k = encode_cached(t, tc, s + pos, piece_len, span_end - pos,
                              (*out_buf_io) + *out_cur_io, max_emit, encode_gemma_piece);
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
# Parallel packer and Arrow IPC streams
# ---------------------------------------------------------------------------

_C_PACK_SRC = (
    C_LARGE_BUFFER
    + r"""
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

typedef struct { const int32_t *tokens; const uint32_t *doc_lens; uint32_t n_docs; } TokShardIn;
typedef struct { const int32_t *ptr; uint32_t len; } ValidDocRef;
typedef struct {
    uint64_t tokens_ptr; uint64_t n_tokens; uint64_t roff_ptr; uint64_t roff_bytes;
    uint64_t slen_ptr; uint64_t n_frags; uint64_t soff_ptr; uint64_t soff_bytes; uint32_t n_bins;
} PackShardOut;
typedef struct {
    int32_t *tokens, *lengths;
    void *row_offsets, *length_offsets;
    uint64_t n_tokens, n_frags;
    uint32_t n_bins;
    int wide;
} Packed;
typedef struct {
    const ValidDocRef *docs;
    uint32_t n_docs, batch_rows, seq_length;
    int strategy, rc;
    Packed out;
} PackJob;

typedef struct {
    const PackShardOut *batches;
    const char *const *paths;
    const void *schema;
    size_t schema_size;
    uint32_t n_batches, n_files, stride, file;
    int error;
} IpcJob;

static inline void write_offsets(Packed *out) {
    if (out->wide) {
        ((int64_t *)out->row_offsets)[out->n_bins] = out->n_tokens;
        ((int64_t *)out->length_offsets)[out->n_bins] = out->n_frags;
    } else {
        ((int32_t *)out->row_offsets)[out->n_bins] = (int32_t)out->n_tokens;
        ((int32_t *)out->length_offsets)[out->n_bins] = (int32_t)out->n_frags;
    }
}

static void pack_wrapped(const PackJob *j, Packed *out) {
    uint32_t room = j->seq_length;
    for (uint32_t d = 0; d < j->n_docs; d++) {
        uint32_t n = j->docs[d].len;
        memcpy(out->tokens + out->n_tokens, j->docs[d].ptr, (size_t)n * sizeof(int32_t));
        while (n) {
            uint32_t take = n < room ? n : room;
            out->lengths[out->n_frags++] = (int32_t)take;
            out->n_tokens += take;
            room -= take;
            n -= take;
            if (!room) {
                out->n_bins++;
                write_offsets(out);
                room = j->seq_length;
            }
        }
        if (room != j->seq_length && ((d + 1) % j->batch_rows == 0 || d + 1 == j->n_docs)) {
            out->n_bins++;
            write_offsets(out);
            room = j->seq_length;
        }
    }
}

/* Each occupied capacity has a FIFO of bins. The upper bitmap skips 64 empty
   capacities at a time. The always-set seq_length bit means "start a new bin". */
typedef struct { uint32_t first, last, next; } Bin;
typedef struct { uint32_t first, last, by_length; } Bucket;
typedef struct { const int32_t *ptr; uint32_t len, next; } Piece;

static inline uint64_t bit(uint32_t n) { return UINT64_C(1) << (n & 63u); }

static inline uint32_t best_fit(const uint64_t *spaces, const uint64_t *groups, uint32_t length) {
    uint32_t word = length >> 6;
    uint64_t fits = spaces[word] & -bit(length);
    if (!fits) {
        uint32_t group = (word + 1) >> 6;
        uint64_t nonempty = groups[group] & -bit(word + 1);
        while (!nonempty) nonempty = groups[++group];
        word = (group << 6) + __builtin_ctzll(nonempty);
        fits = spaces[word];
    }
    return (word << 6) + __builtin_ctzll(fits);
}

static int pack_bfd(const PackJob *j, Packed *out) {
    uint32_t limit = j->seq_length;
    size_t n_words = (limit >> 6) + 1, n_groups = (limit >> 12) + 1;
    uint64_t *spaces = malloc((n_words + n_groups) * sizeof(*spaces));
    Bucket *buckets = calloc((size_t)limit + 1, sizeof(*buckets));
    Piece *pieces = malloc(((size_t)j->batch_rows + 1) * sizeof(*pieces));
    Bin *bins = malloc(((size_t)j->batch_rows + 1) * sizeof(*bins));
    int rc = -2;
    if (!spaces || !buckets || !pieces || !bins) goto done;
    uint64_t *groups = spaces + n_words;
    for (uint32_t start = 0; start < j->n_docs; ) {
        uint32_t rows = j->n_docs - start;
        if (rows > j->batch_rows) rows = j->batch_rows;
        uint32_t count = 0, longest = 0;
        for (uint32_t d = start; d < start + rows; d++) {
            const int32_t *ptr = j->docs[d].ptr;
            uint32_t len = j->docs[d].len;
            /* Full fragments sort first and never share a bin. Only the tail
               of each input can require a piece and a bin in the workspace. */
            if (len >= limit) {
                uint32_t full = j->strategy == 1 ? len / limit : 1;
                uint32_t used = full * limit;
                memcpy(out->tokens + out->n_tokens, ptr, (size_t)used * sizeof(int32_t));
                for (uint32_t k = 0; k < full; k++) {
                    out->lengths[out->n_frags++] = (int32_t)limit;
                    out->n_tokens += limit;
                    out->n_bins++;
                    write_offsets(out);
                }
                if (j->strategy == 0 || used == len) continue;
                ptr += used;
                len -= used;
            }
            pieces[++count] = (Piece){ptr, len, 0};
            if (len > longest) longest = len;
        }
        start += rows;
        /* Prepend in reverse input order to keep equal-length pieces stable. */
        for (uint32_t i = count; i; i--) {
            Bucket *b = &buckets[pieces[i].len];
            pieces[i].next = b->by_length;
            b->by_length = i;
        }
        memset(spaces, 0, (n_words + n_groups) * sizeof(*spaces));
        spaces[limit >> 6] = bit(limit);
        groups[limit >> 12] = bit(limit >> 6);
        uint32_t n_bins = 0;
        for (uint32_t len = longest; len; len--) {
            uint32_t i = buckets[len].by_length;
            buckets[len].by_length = 0;
            while (i) {
                uint32_t space = best_fit(spaces, groups, len);
                uint32_t bn;
                if (space == limit) {
                    bn = ++n_bins;
                    bins[bn].first = i;
                } else {
                    Bucket *src = &buckets[space];
                    bn = src->first;
                    src->first = bins[bn].next;
                    if (!src->first) {
                        spaces[space >> 6] &= ~bit(space);
                        if (!spaces[space >> 6]) groups[space >> 12] &= ~bit(space >> 6);
                    }
                    pieces[bins[bn].last].next = i;
                }
                bins[bn].last = i;
                bins[bn].next = 0;
                uint32_t remaining = space - len;
                if (remaining) {
                    Bucket *dst = &buckets[remaining];
                    if (spaces[remaining >> 6] & bit(remaining)) {
                        bins[dst->last].next = bn;
                    } else {
                        dst->first = bn;
                        spaces[remaining >> 6] |= bit(remaining);
                        groups[remaining >> 12] |= bit(remaining >> 6);
                    }
                    dst->last = bn;
                }
                uint32_t next = pieces[i].next;
                pieces[i].next = 0;
                i = next;
            }
        }
        for (uint32_t bn = 1; bn <= n_bins; bn++) {
            for (uint32_t i = bins[bn].first; i; i = pieces[i].next) {
                uint32_t len = pieces[i].len;
                memcpy(out->tokens + out->n_tokens, pieces[i].ptr, (size_t)len * sizeof(int32_t));
                out->lengths[out->n_frags++] = (int32_t)len;
                out->n_tokens += len;
            }
            out->n_bins++;
            write_offsets(out);
        }
    }
    rc = 0;
done:
    free(spaces); free(buckets); free(pieces); free(bins);
    return rc;
}

static void *pack_worker(void *arg) {
    PackJob *j = arg;
    Packed out = j->out;
    uint64_t tokens = 0, frags = 0;
    uint32_t limit = j->seq_length;
    for (uint32_t d = 0; d < j->n_docs; d++) {
        uint32_t length = j->docs[d].len;
        tokens += j->strategy == 0 && length > limit ? limit : length;
        frags += j->strategy == 0 ? 1 : (length - 1) / limit + (j->strategy == 2 ? 2ull : 1ull);
    }
    if (frags > UINT32_MAX || (!out.wide && tokens > INT32_MAX)) {
        j->rc = -3;
        return NULL;
    }
    size_t bytes = (frags + 1) * (out.wide ? 8 : 4);
    out.tokens = alloc_large_buffer(tokens * sizeof(int32_t));
    out.lengths = malloc(frags * sizeof(int32_t));
    out.row_offsets = malloc(bytes);
    out.length_offsets = malloc(bytes);
    if (!out.tokens || !out.lengths || !out.row_offsets || !out.length_offsets) {
        j->rc = -1;
    } else {
        write_offsets(&out);
        if (j->strategy == 2) pack_wrapped(j, &out);
        else j->rc = pack_bfd(j, &out);
    }
    j->out = out;
    return NULL;
}

static void *ipc_worker(void *arg);
void native_free(void *p) { free(p); }

int pack_shards_parallel(
    const TokShardIn *shards, uint32_t n_in_shards, uint32_t batch_rows,
    uint32_t seq_length, int strategy, int offsets_is_64, uint32_t num_threads,
    PackShardOut *out_shards, uint32_t *out_n_shards
) {
    if (!batch_rows || !seq_length || seq_length > INT32_MAX) return -3;
    uint64_t total_docs = 0;
    for (uint32_t s = 0; s < n_in_shards; s++) total_docs += shards[s].n_docs;
    if (total_docs > UINT32_MAX) return -3;
    ValidDocRef *docs = malloc(total_docs * sizeof(*docs));
    if (total_docs && !docs) return -1;
    uint32_t valid = 0;
    for (uint32_t s = 0; s < n_in_shards; s++) {
        const int32_t *ptr = shards[s].tokens;
        for (uint32_t i = 0; i < shards[s].n_docs; i++) {
            uint32_t len = shards[s].doc_lens[i];
            if (len) { docs[valid++] = (ValidDocRef){ptr, len}; ptr += len; }
        }
    }
    *out_n_shards = 0;
    if (!valid) { free(docs); return 0; }
    uint64_t batches = (valid - 1) / batch_rows + 1u;
    uint32_t workers = num_threads ? num_threads : 1;
    if (workers > 64) workers = 64;
    if (workers > batches) workers = batches;
    PackJob jobs[64];
    pthread_t tids[64];
    int rc = 0;
    uint32_t p = 0;
    for (; p < workers; p++) {
        uint32_t start = (batches * p / workers) * batch_rows;
        uint32_t end = p + 1 == workers ? valid : (batches * (p + 1) / workers) * batch_rows;
        jobs[p] = (PackJob){.docs = docs + start, .n_docs = end - start, .batch_rows = batch_rows,
            .seq_length = seq_length, .strategy = strategy, .out.wide = offsets_is_64};
        if (p && pthread_create(&tids[p], NULL, pack_worker, &jobs[p])) { rc = -4; break; }
    }
    if (!rc) pack_worker(&jobs[0]);
    for (uint32_t k = 1; k < p; k++) pthread_join(tids[k], NULL);
    free(docs);
    for (uint32_t k = 0; k < p && !rc; k++) rc = jobs[k].rc;
    for (uint32_t k = 0; k < p; k++) {
        Packed *o = &jobs[k].out;
        if (rc) {
            free(o->tokens); free(o->row_offsets); free(o->lengths); free(o->length_offsets);
            continue;
        }
        uint64_t bytes = ((uint64_t)o->n_bins + 1) * (o->wide ? 8 : 4);
        out_shards[k] = (PackShardOut){
            (uintptr_t)o->tokens, o->n_tokens, (uintptr_t)o->row_offsets, bytes,
            (uintptr_t)o->lengths, o->n_frags, (uintptr_t)o->length_offsets, bytes, o->n_bins
        };
    }
    if (!rc) *out_n_shards = workers;
    return rc;
}

int write_arrow_ipc_streams(
    const PackShardOut *batches, uint32_t n_batches, const char *const *paths,
    uint32_t n_files, const void *schema, size_t schema_size, uint32_t *failed_file
) {
    enum { MAX_WRITERS = 8 };
    if (!n_files || n_files > n_batches) return -1;
    IpcJob jobs[MAX_WRITERS];
    pthread_t threads[MAX_WRITERS];
    uint32_t count = n_files < MAX_WRITERS ? n_files : MAX_WRITERS;
    uint32_t i = 0;
    int rc = 0;
    for (; i < count; i++) {
        jobs[i] = (IpcJob){batches, paths, schema, schema_size, n_batches, n_files, count, i, 0};
        if (i && (rc = pthread_create(&threads[i], NULL, ipc_worker, &jobs[i]))) break;
    }
    if (!rc) ipc_worker(&jobs[0]);
    for (uint32_t k = 1; k < i; k++) pthread_join(threads[k], NULL);
    for (uint32_t k = 0; k < i && !rc; k++) {
        if (jobs[k].error) {
            *failed_file = jobs[k].file;
            rc = jobs[k].error;
        }
    }
    return rc;
}

/* Arrow IPC V5, two non-null List<Int32> or LargeList<Int32> columns.
   Each list and its child have a FieldNode and an absent validity buffer.
   The schema message comes from Arrow and carries the dataset metadata. */
typedef struct { int64_t offset, length; } IpcBuffer;
typedef struct { int64_t length, null_count; } IpcNode;
typedef struct {
    uint32_t continuation, metadata_size;
    uint32_t root, pad;
    uint16_t message_vtable[6];
    int32_t message;
    uint8_t reserved, header_type;
    uint16_t version;
    uint32_t header_offset;
    int64_t body_size;
    uint16_t unused, batch_vtable[5];
    int32_t batch;
    uint32_t nodes_offset, buffers_offset;
    int64_t rows;
    uint32_t pad_buffers, n_buffers;
    IpcBuffer buffers[8];
    uint32_t pad_nodes, n_nodes;
    IpcNode nodes[4];
} BatchMessage;

/* FlatBuffers table fields use offsets from the table. References to other
   tables and vectors are relative to the address of the reference itself. */
#define DIST(from, to) (offsetof(BatchMessage, to) - offsetof(BatchMessage, from))
static const BatchMessage batch_header = {
    .continuation = UINT32_MAX, .metadata_size = sizeof(BatchMessage) - 8,
    .root = DIST(root, message),
    .message_vtable = {12, 22, DIST(message, version), DIST(message, header_type),
                        DIST(message, header_offset), DIST(message, body_size)},
    .message = DIST(message_vtable, message),
    .header_type = 3, .version = 4, .header_offset = DIST(header_offset, batch),
    .batch_vtable = {10, 24, DIST(batch, rows), DIST(batch, nodes_offset), DIST(batch, buffers_offset)},
    .batch = DIST(batch_vtable, batch),
    .nodes_offset = DIST(nodes_offset, n_nodes), .buffers_offset = DIST(buffers_offset, n_buffers),
    .n_buffers = 8, .n_nodes = 4,
};
#undef DIST
_Static_assert(sizeof(BatchMessage) == 288, "IPC RecordBatch header layout");

static int write_vectors(int fd, struct iovec *v, int count) {
    while (count) {
        ssize_t n = writev(fd, v, count);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return n ? errno : EIO;
        size_t done = (size_t)n;
        while (count && done >= v->iov_len) {
            done -= v->iov_len;
            v++;
            count--;
        }
        if (done) {
            v->iov_base = (char *)v->iov_base + done;
            v->iov_len -= done;
        }
    }
    return 0;
}

static int write_stream(int fd, const IpcJob *j) {
    static const uint32_t eos[] = {UINT32_MAX, 0};
    static const uint64_t zeros = 0;
    uint32_t first = (uint64_t)j->file * j->n_batches / j->n_files;
    uint32_t end = (uint64_t)(j->file + 1) * j->n_batches / j->n_files;
    for (uint32_t i = first; i < end; i++) {
        const PackShardOut *s = &j->batches[i];
        BatchMessage msg = batch_header;
        msg.rows = msg.nodes[0].length = msg.nodes[2].length = s->n_bins;
        msg.nodes[1].length = s->n_tokens;
        msg.nodes[3].length = s->n_frags;
        uint64_t ptr[] = {s->roff_ptr, s->tokens_ptr, s->soff_ptr, s->slen_ptr};
        size_t bytes[] = {s->roff_bytes, s->n_tokens * 4, s->soff_bytes, s->n_frags * 4};
        struct iovec vec[11];
        int n = 0;
        if (i == first) vec[n++] = (struct iovec){(void *)j->schema, j->schema_size};
        vec[n++] = (struct iovec){&msg, sizeof(msg)};
        for (int k = 0; k < 4; k++) {
            msg.buffers[2*k].offset = msg.body_size;
            msg.buffers[2*k + 1] = (IpcBuffer){msg.body_size, bytes[k]};
            size_t pad = -bytes[k] & 7u;
            if (bytes[k]) vec[n++] = (struct iovec){(void *)(uintptr_t)ptr[k], bytes[k]};
            if (pad) vec[n++] = (struct iovec){(void *)&zeros, pad};
            msg.body_size += bytes[k] + pad;
        }
        if (i + 1 == end) vec[n++] = (struct iovec){(void *)eos, sizeof(eos)};
        int rc = write_vectors(fd, vec, n);
        if (rc) return rc;
    }
    return 0;
}

static void *ipc_worker(void *arg) {
    IpcJob *j = arg;
    for (; j->file < j->n_files; j->file += j->stride) {
        int fd = open(j->paths[j->file], O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0666);
        if (fd < 0) { j->error = errno; break; }
        j->error = write_stream(fd, j);
        if (close(fd) && !j->error) j->error = errno;
        if (j->error) break;
    }
    return NULL;
}
"""
)


# A packed ByteLevel bake compiles the packer as its own object, sharing one link and loader
# with the encoder. A standalone pack or an unpacked encode still builds only what it needs.
_C_BL_PACK_SRC = "#ifdef PACK_UNIT\n" + _C_PACK_SRC + "\n#else\n" + _C_ENCODE_BL_SRC + "\n#endif\n"
_BL_PACK_PARTS = (*_BL_PARTS, ("PACK_UNIT", "-O2"))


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
        ("tokens_base", ctypes.c_uint64),
        ("worker_n_tokens", ctypes.c_uint64),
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
        self.sub_libs: dict[str, ctypes.CDLL] = {}
        self.sub_pending: dict[str, tuple[subprocess.Popen[bytes] | ParallelCompile, Path]] = {}
        self.prebuild: threading.Thread | None = None
        self.prebuild_error: BaseException | None = None
        self.prebuilt: tuple[bytes | MappedTokenizer, tuple[int, int] | None] | None = None
        self.bpe_tables: dict[bytes, tuple[int, int, int, bytes | MappedTokenizer]] = {}
        atexit.register(self._cleanup_tables)

    @property
    def pending_cc(self) -> tuple[subprocess.Popen[bytes] | ParallelCompile, Path] | None:
        """The JSON scan and table builder share one pending compiler and a single cancellation path."""
        return self.sub_pending.get("json_scan")

    @pending_cc.setter
    def pending_cc(self, pending: tuple[subprocess.Popen[bytes] | ParallelCompile, Path] | None) -> None:
        if pending is None:
            self.sub_pending.pop("json_scan", None)
        else:
            self.sub_pending["json_scan"] = pending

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
        ("start", ctypes.c_uint32),
        ("end", ctypes.c_uint32),
        ("parts", ctypes.c_uint32),
        ("entries", ctypes.c_uint32),
        ("starts", ctypes.c_uint32 * _PREBUILD_TABLE_THREADS),
        ("ends", ctypes.c_uint32 * _PREBUILD_TABLE_THREADS),
        ("counts", ctypes.c_uint32 * _PREBUILD_TABLE_THREADS),
    ]


def _bind_build_signatures(lib: ctypes.CDLL) -> None:
    bind_tokenizer_mapping(lib)
    bind_tokenizer_header(lib)
    lib.json_plan_model.restype = ctypes.c_int
    lib.json_plan_model.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(_JsonSplitPlan),
        ctypes.POINTER(_JsonSplitPlan),
    ]
    lib.native_free.restype = None
    lib.native_free.argtypes = [ctypes.c_void_p]
    lib.bpe_create_from_json_plan.restype = ctypes.c_void_p
    lib.bpe_create_from_json_plan.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_JsonSplitPlan),
        ctypes.POINTER(_JsonSplitPlan),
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
        ctypes.POINTER(ctypes.c_uint32),
    ]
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
    lib.write_arrow_ipc_streams.restype = ctypes.c_int
    lib.write_arrow_ipc_streams.argtypes = [
        ctypes.POINTER(_PackShardOutStruct),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
    ]


def _start_c_compile() -> tuple[subprocess.Popen[bytes] | ParallelCompile, Path]:
    """Launch non-blocking compilation of the BPE builder."""
    return start_compile_unit("bpe_prep", _C_BUILD_SRC, parts=_BUILD_PARTS)


def _load_c_lib(so_path: Path, bind_fn: Callable[[ctypes.CDLL], None] = _bind_build_signatures) -> ctypes.CDLL:
    """Bind the unit's C signatures before sharing it with any encoder thread."""
    lib = load_shared_lib(so_path)
    bind_fn(lib)
    return lib


def _start_sub_unit(name: str, source: str, opt_level: str) -> None:
    if name in _runtime.sub_libs or name in _runtime.sub_pending:
        return
    if not has_c_compiler():
        return
    parts = {"bpe_enc_bl": _BL_PARTS, "bpe_enc_pack": _BL_PACK_PARTS}.get(name, ())
    _runtime.sub_pending[name] = start_compile_unit(name, source, opt_level, parts=parts)


def _ensure_sub_unit(name: str, source: str, opt_level: str, bind_fn: Callable[[ctypes.CDLL], None]) -> ctypes.CDLL:
    if name in _runtime.sub_libs:
        return _runtime.sub_libs[name]
    _start_sub_unit(name, source, opt_level)
    if name not in _runtime.sub_pending:
        raise RuntimeError(f"Native C11 module {name!r} requires a C compiler on PATH.")
    lib = _load_c_lib(finish_compile_unit(*_runtime.sub_pending.pop(name)), bind_fn)
    _runtime.sub_libs[name] = lib
    return lib


def _has_unit(name: str) -> bool:
    return name in _runtime.sub_libs or name in _runtime.sub_pending


def start_native_pack_compile() -> None:
    """Start compiling a standalone packer unless the ByteLevel build includes it."""
    if not _has_unit("bpe_enc_pack"):
        _start_sub_unit("pack_native", _C_PACK_SRC, "-O2")


def start_native_encoder_compile(mode: int) -> None:
    """Start non-blocking compilation of ONLY the needed encoder unit (ByteLevel or Gemma)."""
    if mode == _MODE_GEMMA_U2581:
        _start_sub_unit("bpe_enc_gemma", _C_ENCODE_GEMMA_SRC, "-O2")
    elif mode == _MODE_BYTELEVEL and not _has_unit("bpe_enc_pack"):
        _start_sub_unit("bpe_enc_bl", _C_ENCODE_BL_SRC, "-O2")


def _prebuild_bpe_tables(config: PreprocessingConfig, tokenizer: LazyLocalFastTokenizer) -> None:
    try:
        raw = tokenizer._raw_json_bytes
        # Small JSON tables do not amortize extra partitions. The planner also caps these at num_proc.
        workers = 4 if len(raw) < 1 << 16 else _PREBUILD_TABLE_THREADS
        resolved = _resolve_bpe_tables_with_mode(config, tokenizer, raw, num_threads=workers)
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


def _peek_encoder_mode(config: PreprocessingConfig) -> int | None:
    """Look for a compiler hint in the first pages. The C reader verifies the complete mapping."""
    try:
        with (Path(config.model_name_or_path) / "tokenizer.json").open("rb") as stream:
            size = min(os.fstat(stream.fileno()).st_size, 512 << 10)
            if size:
                with mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_READ) as header:
                    start = header.find(b'"pre_tokenizer"')
                    if start >= 0:
                        for key, mode in (
                            (b'"ByteLevel"', _MODE_BYTELEVEL),
                            (b'"MergedWithPrevious"', _MODE_GEMMA_U2581),
                        ):
                            if header.find(key, start, start + 4096) >= 0:
                                return mode
    except (OSError, AttributeError, ValueError, TypeError):
        return None
    return None


def _is_gigatoken(tokenizer: Any) -> bool:
    if tokenizer is None or isinstance(tokenizer, LazyLocalFastTokenizer):
        return False
    from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy  # noqa: PLC0415

    return type(tokenizer) is GigatokenTokenizerProxy


def start_native_text_bake_compile(config: PreprocessingConfig, tokenizer: Any = None, *, pack: bool = False) -> None:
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
        or not is_single_process()
    ):
        return
    is_gigatoken = _is_gigatoken(tokenizer) or getattr(config, "tokenizer_backend", "hf") == "gigatoken"
    if tokenizer is not None and not (is_gigatoken or getattr(tokenizer, "is_fast", False)):
        return
    if not has_c_compiler():
        return
    try:
        start_native_parquet_compile()
        if _runtime.lib is None and _runtime.pending_cc is None:
            _runtime.pending_cc = _start_c_compile()
            if not is_gigatoken:
                mode = _peek_encoder_mode(config)
                if mode == _MODE_BYTELEVEL and pack and not _has_unit("pack_native") and not _has_unit("bpe_enc_bl"):
                    _start_sub_unit("bpe_enc_pack", _C_BL_PACK_SRC, "-O2")
                elif mode is not None:
                    start_native_encoder_compile(mode)
        if pack:
            start_native_pack_compile()
        if isinstance(tokenizer, LazyLocalFastTokenizer):
            _runtime.prebuilt = None
            thread = threading.Thread(target=_prebuild_bpe_tables, args=(config, tokenizer), daemon=False)
            thread.start()
            _runtime.prebuild = thread
    except BaseException:
        abort_native_text_bake_compile()
        raise


def abort_native_text_bake_compile() -> None:
    """Join the table builder, then terminate and reap every unconsumed compiler."""
    _join_native_prebuild(raise_error=False)
    abort_pending_compiles()
    pending = list(_runtime.sub_pending.values())
    _runtime.sub_pending.clear()
    for proc, so_path in pending:
        cancel_compile(proc)
        shutil.rmtree(so_path.parent, ignore_errors=True)


@contextlib.contextmanager
def _reap_compilers_after_split():
    try:
        yield
    finally:
        abort_native_text_bake_compile()


def _ensure_native_lib() -> ctypes.CDLL:
    """Finish compiling and loading the core BPE builder library, failing loudly if compilation fails."""
    if _runtime.lib is not None:
        return _runtime.lib
    if _runtime.pending_cc is None:
        _runtime.pending_cc = _start_c_compile()
    proc, so_path = _runtime.pending_cc
    _runtime.pending_cc = None
    lib = _load_c_lib(finish_compile_unit(proc, so_path))
    _runtime.lib = lib
    return lib


def _bind_encoder_and_pack(lib: ctypes.CDLL) -> None:
    _bind_encode_signatures(lib)
    _bind_pack_signatures(lib)


def _ensure_encoder_lib(mode: int) -> ctypes.CDLL:
    if mode == _MODE_GEMMA_U2581:
        return _ensure_sub_unit("bpe_enc_gemma", _C_ENCODE_GEMMA_SRC, "-O2", _bind_encode_signatures)
    if _has_unit("bpe_enc_pack"):
        return _ensure_sub_unit("bpe_enc_pack", _C_BL_PACK_SRC, "-O2", _bind_encoder_and_pack)
    return _ensure_sub_unit("bpe_enc_bl", _C_ENCODE_BL_SRC, "-O2", _bind_encode_signatures)


def _ensure_pack_lib() -> ctypes.CDLL:
    if _has_unit("bpe_enc_pack"):
        return _ensure_encoder_lib(_MODE_BYTELEVEL)
    return _ensure_sub_unit("pack_native", _C_PACK_SRC, "-O2", _bind_pack_signatures)


def write_packed_arrow_streams(table: pa.Table, paths: list[str]) -> bool:
    """Write zero-based, null-free packed batches directly, returning False for layouts requiring Arrow."""
    if not np.little_endian or table.column_names != ["input_ids", "seq_lengths"]:
        return False
    if not (_has_unit("pack_native") or _has_unit("bpe_enc_pack") or has_c_compiler()):
        return False
    if any(field.type not in (pa.list_(pa.int32()), pa.large_list(pa.int32())) for field in table.schema):
        return False
    ids, lengths = table.columns
    if ids.num_chunks != lengths.num_chunks or not 0 < len(paths) <= ids.num_chunks <= _INT32_MAX_OFFSET:
        return False

    # Use the packer's paired chunks directly. A slice may expose values beyond
    # its last row even with a zero array offset, so check both endpoints.
    shards = (_PackShardOutStruct * ids.num_chunks)()
    for i, pair in enumerate(zip(ids.iterchunks(), lengths.iterchunks(), strict=True)):
        rows = len(pair[0])
        if rows != len(pair[1]) or not 0 < rows <= _INT32_MAX_OFFSET:
            return False
        buffers = []
        for column in pair:
            values = column.values
            if column.offset or column.null_count or values.offset or values.null_count:
                return False
            _, offsets, _, data = column.buffers()
            wide = pa.types.is_large_list(column.type)
            size = (rows + 1) * (8 if wide else 4)
            index = memoryview(offsets)[:size].cast("q" if wide else "i")
            if index[0] != 0 or index[-1] != len(values):
                return False
            buffers.extend((data.address if data else 0, len(values), offsets.address, size))
        shards[i] = _PackShardOutStruct(*buffers, rows)
    schema = table.schema.serialize()
    encoded_paths = [os.fsencode(path) for path in paths]
    if any(b"\x00" in path for path in encoded_paths) or len(set(map(os.path.realpath, encoded_paths))) != len(paths):
        raise ValueError("Packed Arrow streams need distinct filenames without embedded null bytes.")
    filenames = (ctypes.c_char_p * len(paths))(*encoded_paths)
    failed = ctypes.c_uint32(len(paths))
    rc = _ensure_pack_lib().write_arrow_ipc_streams(
        shards, len(shards), filenames, len(paths), schema.address, schema.size, ctypes.byref(failed)
    )
    if rc:
        if failed.value == len(paths):
            raise OSError(rc, f"Cannot start Arrow writer: {os.strerror(rc)}")
        raise OSError(rc, os.strerror(rc), paths[failed.value])
    return True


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

    def __init__(self, config: PreprocessingConfig, raw: MappedTokenizer) -> None:
        self.name_or_path = config.model_name_or_path
        self._trust_remote_code = config.trust_remote_code
        self._raw_json_bytes = raw
        self._raw_digest: bytes | None = None
        self.is_fast = True
        self.split_special_tokens = False
        self._exact_vocab_size: int | None = None
        self._hydrated: PreTrainedTokenizer | None = None

    def _hydrate(self) -> PreTrainedTokenizer:
        if self._hydrated is None:
            from transformers import AutoTokenizer  # noqa: PLC0415

            tok = AutoTokenizer.from_pretrained(self.name_or_path, trust_remote_code=self._trust_remote_code)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            self._hydrated = tok
        return self._hydrated

    def __len__(self) -> int:
        if self._exact_vocab_size is None:
            _join_native_prebuild(raise_error=True)
        if self._exact_vocab_size is not None:
            return self._exact_vocab_size
        return len(self._hydrate())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._hydrate()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name in {"pad_token", "pad_token_id", "eos_token", "eos_token_id", "bos_token", "bos_token_id"}:
            _join_native_prebuild(raise_error=True)
            if name in self.__dict__:
                return self.__dict__[name]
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
        or not is_single_process()
        or not has_c_compiler()
    ):
        return None
    root = Path(config.model_name_or_path)
    tok_json = root / "tokenizer.json"
    tok_cfg_path = root / "tokenizer_config.json"
    if not (tok_json.is_file() and tok_cfg_path.is_file()):
        return None
    if (root / "added_tokens.json").is_file():
        return None

    # A split-special-tokens request must use the Transformers row processor even for raw packed inputs.
    try:
        settings = tok_cfg_path.read_bytes()
        if (b'"split_special_tokens"' in settings or b"\\u" in settings) and json.loads(settings).get(
            "split_special_tokens"
        ):
            return None
    except (OSError, ValueError, AttributeError):
        return None

    # The build thread resolves the mapped vocabulary and special-token ids while the input loads.
    if _runtime.prebuild is not None:
        _join_native_prebuild(raise_error=True)
    tokenizer = LazyLocalFastTokenizer(config, MappedTokenizer(tok_json, settings))
    # Direct users of load_tokenizer also need the overlap when they load their dataset next.
    start_native_text_bake_compile(config, tokenizer)
    return tokenizer


def _get_raw_tokenizer_json_bytes(tokenizer: Any) -> bytes | MappedTokenizer | None:
    if isinstance(tokenizer, LazyLocalFastTokenizer):
        return tokenizer._raw_json_bytes
    if _is_gigatoken(tokenizer) or not getattr(tokenizer, "is_fast", False):
        return None
    bt = _untruncated_backend_tokenizer(tokenizer)
    return bt.to_str().encode("utf-8")


@dataclass
class _BpeTablePlan:
    tokenizer: Any
    raw: bytes | MappedTokenizer  # Both plans contain offsets into this buffer.
    digest: bytes
    vocab: _JsonSplitPlan
    merges: _JsonSplitPlan
    spec: tuple[int, int, int]
    added_entries: list[dict[str, Any]]
    ignore_merges: bool


def _fallback_header(raw, data, vocab, merges, tokenizer):
    """Validate less common configurations without constructing Python vocabulary or merge objects."""
    first, second = sorted((vocab, merges), key=lambda plan: plan.start)
    empty = (b"{}", b"[]") if first is vocab else (b"[]", b"{}")
    skeleton = b"".join((data[: first.start], empty[0], data[first.end : second.start], empty[1], data[second.end :]))
    try:
        header = json.loads(skeleton)
        if isinstance(raw, MappedTokenizer):
            config = json.loads(raw.settings)
            if config.get("split_special_tokens") or header.get("padding") or header.get("truncation"):
                return None
            added = {a["content"]: a["id"] for a in header.get("added_tokens") or []}
            specials = {}
            for field in ("eos_token", "bos_token", "pad_token"):
                token = _token_content_from_config(config.get(field))
                if field == "pad_token" and not token:
                    token = specials["eos_token"]
                specials[field] = token
                specials[field + "_id"] = added[token] if token else None
            vars(tokenizer).update(specials)
        spec = _extract_native_spec(header)
        if spec is not None:
            return spec, header.get("added_tokens") or [], bool(header["model"].get("ignore_merges"))
    except (ValueError, AttributeError, TypeError, KeyError):
        return None
    return None


def _plan_bpe_tables(
    tokenizer: Any, raw_json_bytes: bytes | MappedTokenizer | None, *, num_threads: int
) -> _BpeTablePlan | tuple[int, int] | None:
    """Validate the mapped header before reusing tables. Token settings can differ for identical vocabularies."""
    raw = raw_json_bytes
    if raw is None:
        return None
    mapped = isinstance(raw, MappedTokenizer)
    scan = _ensure_native_lib()
    data = raw.open(scan) if mapped else raw
    digest = hashlib.sha256(data).digest()
    cached = _runtime.bpe_tables.get(digest)
    if cached is not None and (not mapped or tokenizer._raw_digest == digest):
        return cached[:2] if cached[0] else None
    vocab, merges = _JsonSplitPlan(), _JsonSplitPlan()
    parts = max(1, min(num_threads, _PREBUILD_TABLE_THREADS))
    pointer = raw.pointer if mapped else data
    rc = scan.json_plan_model(pointer, len(data), parts, ctypes.byref(vocab), ctypes.byref(merges))
    if rc != 0:
        return None
    native = None
    if mapped:
        native = read_bytelevel_header(scan, raw, vocab, merges, tuple(_PAT_TO_KIND), _MAX_SIMPLE_ADDED_TOKENS)
    if native is not None:
        pattern, nfc, ignore_merges, entries, specials = native
        vars(tokenizer).update(specials)
        spec = (_MODE_BYTELEVEL, _PAT_TO_KIND[pattern], nfc)
    else:
        parsed = _fallback_header(raw, data, vocab, merges, tokenizer)
        if parsed is None:
            return None
        spec, entries, ignore_merges = parsed
    if mapped:
        tokenizer._raw_digest = digest
    if cached is not None:
        if mapped and cached[2]:
            tokenizer._exact_vocab_size = cached[2]
        return cached[:2] if cached[0] else None
    start_native_encoder_compile(spec[0])
    return _BpeTablePlan(tokenizer, raw, digest, vocab, merges, spec, entries, ignore_merges)


def _build_bpe_tables(plan: _BpeTablePlan | tuple[int, int] | None, lib: ctypes.CDLL) -> tuple[int, int] | None:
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

    bmp_buf, ast_buf, n_ast = get_unicode_class_buffers()
    vocab_count_c = ctypes.c_uint32(0)

    tables_ptr = lib.bpe_create_from_json_plan(
        plan.raw.pointer if isinstance(plan.raw, MappedTokenizer) else plan.raw,
        len(plan.raw),
        ctypes.byref(plan.vocab),
        ctypes.byref(plan.merges),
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
        ctypes.addressof(bmp_buf),
        ctypes.addressof(ast_buf),
        n_ast,
        ctypes.byref(vocab_count_c),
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
    config: PreprocessingConfig, tokenizer: Any, raw_json_bytes: bytes | MappedTokenizer | None, *, num_threads: int
) -> tuple[int, int] | None:
    parts = min(num_threads, resolve_map_num_proc(config.num_proc))
    plan = _plan_bpe_tables(tokenizer, raw_json_bytes, num_threads=parts)
    if isinstance(plan, _BpeTablePlan) and _runtime.pending_cc is not None and parts > 1:
        # Finish compiling/linking the encoder unit while the BPE table builder fills its tables.
        with ThreadPoolExecutor(max_workers=1) as pool:
            encoder = pool.submit(_ensure_encoder_lib, plan.spec[0])
            resolved = _build_bpe_tables(plan, _ensure_native_lib())
            if resolved is not None:
                encoder.result()
            return resolved
    return _build_bpe_tables(plan, _ensure_native_lib())


def _resolve_bpe_tables(
    lib: ctypes.CDLL, tokenizer: Any, raw_json_bytes: bytes | MappedTokenizer | None, num_threads: int = 16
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
    if config.is_vlm or config.mode != "text" or config.train_on_completions_only or not is_single_process():
        return False
    is_gigatoken = _is_gigatoken(tokenizer) or config.tokenizer_backend == "gigatoken"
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


def _describe_text_chunks(chunks: list[ParquetTextChunk] | list[pa.Array]) -> ctypes.Array:
    """Borrow offsets, values and validity bits. Arrow slices retain their original value base."""
    descriptors = (_ChunkDescStruct * len(chunks))()
    start = 0
    for desc, chunk in zip(descriptors, chunks, strict=True):
        if isinstance(chunk, ParquetTextChunk):
            valid, offsets, data = chunk.valid, chunk.offsets, chunk.data
            large, offset, count = chunk.is_large, 0, chunk.n_docs
        else:
            valid, offsets, data = chunk.buffers()
            large, offset, count = pa.types.is_large_string(chunk.type), chunk.offset, len(chunk)
        if large:
            desc.off64 = offsets.address + offset * 8
        else:
            desc.off32 = offsets.address + offset * 4
        desc.str_bytes = data.address if data is not None else 0
        desc.valid_bitmap = valid.address if valid is not None else None
        desc.bit_offset = offset
        desc.n_docs = count
        desc.global_doc_start = start
        start += count
    return descriptors


def _encode_split_to_shards(
    dataset: Dataset | RawTextColumn,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    raw_cap: int,
    post_eos_cap: int,
) -> dict[str, Any]:
    _join_native_prebuild(raise_error=True)
    total_docs = len(dataset)
    if total_docs > 0xFFFFFFFF:
        raise OverflowError("The native encoder requires fewer than 2**32 rows per split.")
    col = dataset if isinstance(dataset, RawTextColumn) else _resolve_arrow_string_column(dataset, config.text_field)
    if col is None:
        raise ValueError(f"Column {config.text_field!r} is missing or not a string column.")
    if total_docs and not isinstance(dataset, RawTextColumn) and dataset._indices is not None:
        col = col.take(dataset._indices.column(0).combine_chunks())
    num_proc = resolve_map_num_proc(config.num_proc)
    is_gigatoken = _is_gigatoken(tokenizer)

    if _runtime.lib is None and _runtime.pending_cc is None:
        _runtime.pending_cc = _start_c_compile()
    raw_json_bytes = _get_raw_tokenizer_json_bytes(tokenizer)
    build_lib = _ensure_native_lib()

    logger.info(f"Tokenizing {split_name} split ({total_docs} examples)...")
    chunks = col.chunks

    def arrow_chunks() -> list[pa.Array]:
        if isinstance(col, RawTextColumn):
            return [chunk.as_arrow_array() for chunk in col.chunks]
        return chunks

    add_eos = bool(config.append_eos and tokenizer.eos_token_id is not None)
    eos_id = int(tokenizer.eos_token_id) if add_eos else 0

    if isinstance(raw_json_bytes, MappedTokenizer):
        tok_id = (tokenizer._raw_digest or hashlib.sha256(raw_json_bytes.view).digest()).hex()
    elif raw_json_bytes is not None:
        tok_id = hashlib.sha256(raw_json_bytes).hexdigest()
    else:
        tok_id = (
            f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}:"
            f"{getattr(tokenizer, 'name_or_path', '')}:{config.tokenizer_backend}"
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
                    config, tokenizer, raw_json_bytes, num_threads=_PREBUILD_TABLE_THREADS
                )
            if resolved is not None:
                tables_ptr, mode = resolved
                enc_lib = _ensure_encoder_lib(mode)
                c_descs = _describe_text_chunks(chunks)

                eff_t = max(1, min(num_proc, 64)) if total_docs >= 256 else 1
                # Byte counts alone cannot predict the work in a document. Add another round
                # of shards only when each worker has at least 256 documents per shard.
                rounds = min(16, max(1, total_docs // (256 * eff_t)))
                n_jobs = eff_t * rounds if eff_t > 1 else 1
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
                # Shards are in document order. Each worker owns one growable token buffer
                # and writes to disjoint slices of a single length array.
                lens_owner = OwnedCBuffer(out_arr[0].doc_lens_ptr, total_docs * 4, build_lib.native_free)
                token_owners: dict[int, OwnedCBuffer] = {}
                any_fb = False
                for s in range(n_out_c.value):
                    sh = out_arr[s]
                    if sh.tokens_base not in token_owners:
                        token_owners[sh.tokens_base] = OwnedCBuffer(
                            sh.tokens_base, sh.worker_n_tokens * 4, build_lib.native_free
                        )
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
                            "tokens_owner": token_owners[sh.tokens_base],
                            "lens_owner": lens_owner,
                            "fb_owner": fb_owner,
                        }
                    )
                if any_fb:
                    shard_records = _splice_fallbacks_into_shards(
                        arrow_chunks(), shard_records, tokenizer, add_eos, eos_id, raw_cap, post_eos_cap
                    )
            else:
                shard_records = _encode_split_python_fallback(
                    arrow_chunks(), tokenizer, is_gigatoken, add_eos, eos_id, raw_cap, post_eos_cap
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


@_reap_compilers_after_split()
def tokenize_text_split_natively(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Tokenize and filter empty rows of a raw-text split directly into zero-copy Arrow chunks."""
    if not isinstance(tokenizer, LazyLocalFastTokenizer):
        from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend  # noqa: PLC0415
        from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort  # noqa: PLC0415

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
    # Reuse one immutable, contiguous all-valid mask across every shard.
    ones_buf = pa.py_buffer(b"\x01" * max_w_toks)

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
            owner = sh["tokens_owner"]
            tok_pa_buf = owner.as_arrow_buffer().slice(sh["tokens_ptr"] - owner.address, w_tok_cnt * 4)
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


@_reap_compilers_after_split()
def bake_packed_text_split(
    dataset: Dataset | RawTextColumn,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    native_pool: ThreadPoolExecutor | None = None,
) -> Dataset:
    """Tokenize, filter empty rows, and pack a raw-text split across parallel C11 ``pthreads``."""
    if not isinstance(tokenizer, LazyLocalFastTokenizer):
        from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend  # noqa: PLC0415
        from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort  # noqa: PLC0415

        reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
        tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.packing_strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"Invalid packing strategy {config.packing_strategy!r}: TRL packs with one of {sorted(_VALID_STRATEGIES)}."
        )
    seq_length = int(config.max_length)
    if not 0 < seq_length <= np.iinfo(np.int32).max:
        raise ValueError("Packed max_length must be a positive int32 for the seq_lengths column.")
    start_native_pack_compile()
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

        pack_lib = _ensure_pack_lib()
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
            shards.clear()
            raise RuntimeError(f"pack_shards_parallel failed with rc={rc}")

        list_cls = LargeList if offsets_is_64 else List
        features = Features({"input_ids": list_cls(Value("int32")), "seq_lengths": list_cls(Value("int32"))})
        arrow_schema = features.arrow_schema
        ids_type = arrow_schema.field("input_ids").type
        lengths_type = arrow_schema.field("seq_lengths").type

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
            slen_vals = pa.Array.from_buffers(pa.int32(), sh.n_frags, [None, slen_buf])
            ids_chunks.append(pa.Array.from_buffers(ids_type, sh.n_bins, [None, roff_buf], children=[ids_vals]))
            slen_chunks.append(pa.Array.from_buffers(lengths_type, sh.n_bins, [None, soff_buf], children=[slen_vals]))
            total_bins += int(sh.n_bins)
            total_packed_toks += int(sh.n_tokens)

        if native_pool is not None and eff_p > 1:
            native_pool.submit(shards.clear)
        else:
            shards.clear()

        out_table = pa.Table.from_arrays(
            [pa.chunked_array(ids_chunks), pa.chunked_array(slen_chunks)],
            schema=arrow_schema,
        )
        fingerprint = dataset.fingerprint if isinstance(dataset, RawTextColumn) else dataset._fingerprint
        fp_seed = (
            f"{fingerprint}|{split_name}|{config.text_field}|{state['tok_id']}|"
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
