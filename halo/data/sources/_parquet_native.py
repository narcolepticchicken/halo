"""Parallel C11 Parquet BYTE_ARRAY (Snappy / Uncompressed) page reader producing zero-copy PyArrow chunks."""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from threading import get_ident
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.preprocessed._native_c_runtime import (
    OwnedCBuffer,
    ensure_compiled_lib,
    has_c_compiler,
    start_background_compile,
)

_UNIT_NAME = "parquet_native"
_OPT_LEVEL = "-O0"

# Only dispatch to the native multi-threaded page decoder when compressed string volume justifies threading.
_MIN_NATIVE_BYTES = 8 * 1024 * 1024

_C_SOURCE = r"""
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t data_off;
    uint32_t comp_size;
    uint32_t uncomp_size;
    uint32_t num_values;
    uint32_t def_byte_len;
    uint32_t rep_byte_len;
    int32_t dict_id;
    uint8_t page_type;     /* 0 = V1, 3 = V2 */
    uint8_t encoding;      /* 0 = PLAIN, 2 = PLAIN_DICT, 8 = RLE_DICT */
    uint8_t compression;   /* 0 = UNCOMPRESSED, 1 = SNAPPY */
    uint8_t is_compressed;
    uint8_t max_def_level;
} PageDesc;

typedef struct {
    uint32_t n_entries;
    uint32_t *offsets;   /* Record starts, including each PLAIN length prefix. */
    uint8_t *data;
} DictBuf;

typedef int (*SnappyUncompress)(const char *, size_t, char *, size_t *);
typedef size_t (*SnappyMaxCompressedLength)(size_t);
typedef void (*SnappyPage)(const uint8_t *, size_t, size_t, const uint8_t **);

typedef struct {
    SnappyUncompress uncompress;
    SnappyMaxCompressedLength max_compressed_length;
    SnappyPage decode_page;
} Snappy;

typedef struct {
    uint8_t *data;
    size_t capacity;
} Scratch;

typedef struct {
    const uint8_t *file_buf;
    Snappy snappy;
    const PageDesc *pages;
    const DictBuf *dicts;
    uint32_t p0;
    uint32_t p1;
    int is_large;
    /* outputs */
    uint32_t n_rows;
    uint32_t null_count;
    void *offsets;
    uint64_t offsets_bytes;
    uint8_t *data;
    uint64_t data_bytes;
    uint8_t *valid;
    uint64_t valid_bytes;
    int rc;
} ShardJob;

static inline uint16_t rd_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static int read_uvarint(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    uint64_t val = 0;
    unsigned shift = 0;
    while (*pos < len) {
        uint8_t b = buf[(*pos)++];
        if (shift == 63 && b > 1u) return -1;
        val |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            *out = val;
            return 0;
        }
        shift += 7;
        if (shift > 63) return -1;
    }
    return -1;
}

static inline int64_t zigzag_decode(uint64_t u) {
    return (int64_t)((u >> 1) ^ (~(u & 1u) + 1u));
}

static int read_ivarint(const uint8_t *buf, size_t len, size_t *pos, int64_t *out) {
    uint64_t u = 0;
    if (read_uvarint(buf, len, pos, &u) != 0) return -1;
    *out = zigzag_decode(u);
    return 0;
}

static int thrift_skip_val(const uint8_t *buf, size_t len, size_t *pos, uint8_t ftype, int depth) {
    if (depth > 16) return -1;
    switch (ftype) {
        case 1:
        case 2:
            return 0;
        case 3:
            if (*pos + 1 > len) return -1;
            (*pos) += 1;
            return 0;
        case 4:
        case 5:
        case 6: {
            uint64_t dummy;
            return read_uvarint(buf, len, pos, &dummy);
        }
        case 7:
            if (*pos + 8 > len) return -1;
            (*pos) += 8;
            return 0;
        case 8: {
            uint64_t blen = 0;
            if (read_uvarint(buf, len, pos, &blen) != 0 || blen > len - *pos) return -1;
            (*pos) += (size_t)blen;
            return 0;
        }
        case 9:
        case 10: {
            if (*pos >= len) return -1;
            uint8_t hdr = buf[(*pos)++];
            uint64_t cnt = (hdr >> 4) & 0xFu;
            uint8_t etype = hdr & 0xFu;
            if (cnt == 15) {
                if (read_uvarint(buf, len, pos, &cnt) != 0) return -1;
            }
            for (uint64_t i = 0; i < cnt; i++) {
                if (thrift_skip_val(buf, len, pos, etype, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case 11: {
            uint64_t cnt = 0;
            if (read_uvarint(buf, len, pos, &cnt) != 0) return -1;
            if (cnt == 0) return 0;
            if (*pos >= len) return -1;
            uint8_t kv = buf[(*pos)++];
            uint8_t ktype = (kv >> 4) & 0xFu;
            uint8_t vtype = kv & 0xFu;
            for (uint64_t i = 0; i < cnt; i++) {
                if (thrift_skip_val(buf, len, pos, ktype, depth + 1) != 0) return -1;
                if (thrift_skip_val(buf, len, pos, vtype, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case 12: {
            while (*pos < len) {
                uint8_t b = buf[(*pos)++];
                if (b == 0) return 0;
                uint8_t delta = (b >> 4) & 0xFu;
                uint8_t ft = b & 0xFu;
                if (delta == 0) {
                    int64_t raw_id = 0;
                    if (read_ivarint(buf, len, pos, &raw_id) != 0) return -1;
                }
                if (thrift_skip_val(buf, len, pos, ft, depth + 1) != 0) return -1;
            }
            return -1;
        }
        default:
            return -1;
    }
}

typedef struct {
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    int32_t def_byte_len;
    int32_t rep_byte_len;
    int is_compressed;
} ParsedHeader;

static int parse_page_header(const uint8_t *buf, size_t len, size_t *pos, ParsedHeader *out) {
    memset(out, 0, sizeof(*out));
    out->page_type = -1;
    out->is_compressed = 1;
    int16_t fid = 0;
    while (*pos < len) {
        uint8_t b = buf[(*pos)++];
        if (b == 0) return (out->page_type >= 0) ? 0 : -1;
        uint8_t delta = (b >> 4) & 0xFu;
        uint8_t ft = b & 0xFu;
        if (delta == 0) {
            int64_t raw_id = 0;
            if (read_ivarint(buf, len, pos, &raw_id) != 0) return -1;
            fid = (int16_t)raw_id;
        } else {
            fid += (int16_t)delta;
        }
        int64_t iv = 0;
        if (fid == 1 && ft == 5) {
            if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
            out->page_type = (int32_t)iv;
        } else if (fid == 2 && ft == 5) {
            if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
            out->uncomp_size = (int32_t)iv;
        } else if (fid == 3 && ft == 5) {
            if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
            out->comp_size = (int32_t)iv;
        } else if (fid == 5 && ft == 12) {
            /* DataPageHeader */
            int16_t sfid = 0;
            while (*pos < len) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = (sb >> 4) & 0xFu;
                uint8_t sft = sb & 0xFu;
                if (sd == 0) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    sfid = (int16_t)iv;
                } else {
                    sfid += (int16_t)sd;
                }
                if (sfid == 1 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->num_values = (int32_t)iv;
                } else if (sfid == 2 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->encoding = (int32_t)iv;
                } else if (sfid == 3 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->def_encoding = (int32_t)iv;
                } else {
                    if (thrift_skip_val(buf, len, pos, sft, 1) != 0) return -1;
                }
            }
        } else if (fid == 7 && ft == 12) {
            /* DictionaryPageHeader */
            int16_t sfid = 0;
            while (*pos < len) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = (sb >> 4) & 0xFu;
                uint8_t sft = sb & 0xFu;
                if (sd == 0) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    sfid = (int16_t)iv;
                } else {
                    sfid += (int16_t)sd;
                }
                if (sfid == 1 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->num_values = (int32_t)iv;
                } else if (sfid == 2 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->encoding = (int32_t)iv;
                } else {
                    if (thrift_skip_val(buf, len, pos, sft, 1) != 0) return -1;
                }
            }
        } else if (fid == 8 && ft == 12) {
            /* DataPageHeaderV2 */
            int16_t sfid = 0;
            while (*pos < len) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = (sb >> 4) & 0xFu;
                uint8_t sft = sb & 0xFu;
                if (sd == 0) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    sfid = (int16_t)iv;
                } else {
                    sfid += (int16_t)sd;
                }
                if (sfid == 1 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->num_values = (int32_t)iv;
                } else if (sfid == 4 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->encoding = (int32_t)iv;
                } else if (sfid == 5 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->def_byte_len = (int32_t)iv;
                } else if (sfid == 6 && sft == 5) {
                    if (read_ivarint(buf, len, pos, &iv) != 0) return -1;
                    out->rep_byte_len = (int32_t)iv;
                } else if (sfid == 7 && (sft == 1 || sft == 2)) {
                    out->is_compressed = (sft == 1) ? 1 : 0;
                } else {
                    if (thrift_skip_val(buf, len, pos, sft, 1) != 0) return -1;
                }
            }
        } else {
            if (thrift_skip_val(buf, len, pos, ft, 1) != 0) return -1;
        }
    }
    return -1;
}

/* Decode into the output allocation when possible. A borrowed page lives until this worker's next call. */
#if defined(__GNUC__) && !defined(__clang__) && defined(OPTIMIZE_SNAPPY)
__attribute__((optimize("O2")))
#endif
static int snappy_decompress(Snappy codec, const uint8_t *src, size_t src_len,
                             uint8_t *dst, size_t dst_cap, const uint8_t **page) {
    if (page) *page = dst;
    /* The encoder bound is a fast-path criterion. Other writers can produce larger valid blocks. */
    if (codec.uncompress && codec.max_compressed_length && src_len <= codec.max_compressed_length(dst_cap)) {
        size_t written = dst_cap;
        int rc = codec.uncompress((const char *)src, src_len, (char *)dst, &written);
        return rc == 0 && written == dst_cap ? 0 : -1;
    }
    size_t sp = 0;
    uint64_t expected = 0;
    if (read_uvarint(src, src_len, &sp, &expected) != 0) return -1;
    if (expected != dst_cap) return -2;
    /* Arrow trusts the output size, so validate the Snappy prefix first. Small pages avoid a GIL crossing. */
    if (codec.decode_page && dst_cap >= 65536u) {
        const uint8_t *decoded = NULL;
        codec.decode_page(src, src_len, dst_cap, &decoded);
        if (!decoded) return -3;
        if (page) *page = decoded;
        else memcpy(dst, decoded, dst_cap);
        return 0;
    }

    size_t dp = 0;
    while (sp < src_len) {
        uint8_t tag = src[sp++];
        uint8_t kind = tag & 3u;
        /* A short literal or non-overlapping copy can use a single fixed-width move.
           Only its logical length advances the cursor. Both windows must be in bounds. */
        if (src_len - sp >= 16 && expected - dp >= 16) {
            if (kind == 0 && tag < 64) {
                memcpy(dst + dp, src + sp, 16);
                size_t len = (tag >> 2) + 1;
                sp += len;
                dp += len;
                continue;
            }
            if (kind == 1 || (kind == 2 && tag < 64)) {
                size_t off = kind == 1 ? ((tag & 0xE0u) << 3) | src[sp] : rd_u16(src + sp);
                if (off >= 16 && off <= dp) {
                    memcpy(dst + dp, dst + dp - off, 16);
                    sp += kind;
                    dp += kind == 1 ? ((tag >> 2) & 7u) + 4 : (tag >> 2) + 1;
                    continue;
                }
            }
        }
        if (kind == 0) {
            size_t lit_len = (size_t)(tag >> 2) + 1;
            if (lit_len > 60) {
                size_t nb = lit_len - 60;
                if (sp + nb > src_len) return -3;
                lit_len = 0;
                for (size_t k = 0; k < nb; k++) lit_len |= ((size_t)src[sp + k]) << (8 * k);
                sp += nb;
                lit_len += 1;
            }
            if (sp + lit_len > src_len || dp + lit_len > expected) return -4;
            memcpy(dst + dp, src + sp, lit_len);
            sp += lit_len;
            dp += lit_len;
        } else {
            size_t clen = 0, off = 0;
            if (kind == 1) {
                if (sp >= src_len) return -5;
                clen = (size_t)((tag >> 2) & 7u) + 4;
                off = (((size_t)(tag & 0xE0u)) << 3) | (size_t)src[sp++];
            } else if (kind == 2) {
                if (sp + 2 > src_len) return -6;
                clen = (size_t)(tag >> 2) + 1;
                off = (size_t)rd_u16(src + sp);
                sp += 2;
            } else {
                if (sp + 4 > src_len) return -7;
                clen = (size_t)(tag >> 2) + 1;
                off = (size_t)rd_u32(src + sp);
                sp += 4;
            }
            if (off == 0 || off > dp || dp + clen > expected) return -8;
            if (off >= clen) {
                memcpy(dst + dp, dst + dp - off, clen);
                dp += clen;
            } else if (off == 1) {
                memset(dst + dp, dst[dp - 1], clen);
                dp += clen;
            } else {
                size_t rem = clen;
                while (rem > 0) {
                    size_t step = off < rem ? off : rem;
                    memcpy(dst + dp, dst + dp - off, step);
                    dp += step;
                    rem -= step;
                    off += step;
                }
            }
        }
    }
    if (dp != expected) return -9;
    return 0;
}

static int decode_rle_u32(
    const uint8_t *src,
    size_t src_len,
    uint32_t bit_width,
    uint32_t count,
    uint32_t *out
) {
    if (bit_width == 0) {
        memset(out, 0, (size_t)count * sizeof(uint32_t));
        return 0;
    }
    if (bit_width > 32) return -1;
    uint32_t mask = (bit_width == 32) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
    uint32_t byte_width = (bit_width + 7u) >> 3;
    size_t p = 0;
    uint32_t written = 0;
    while (written < count && p < src_len) {
        uint64_t hdr = 0;
        if (read_uvarint(src, src_len, &p, &hdr) != 0) return -2;
        if ((hdr & 1u) == 0) {
            uint64_t run = hdr >> 1;
            if (p + byte_width > src_len) return -3;
            uint32_t val = 0;
            for (uint32_t b = 0; b < byte_width; b++) val |= ((uint32_t)src[p + b]) << (8 * b);
            p += byte_width;
            uint32_t take = (run > (uint64_t)(count - written)) ? (count - written) : (uint32_t)run;
            for (uint32_t k = 0; k < take; k++) out[written++] = val;
        } else {
            uint64_t groups = hdr >> 1;
            if (groups > (src_len - p) / bit_width) return -4;
            size_t nbytes = (size_t)groups * bit_width;
            const uint8_t *bp = src + p;
            p += nbytes;
            uint64_t nvals = groups * 8u;
            uint32_t take = (nvals > (uint64_t)(count - written)) ? (count - written) : (uint32_t)nvals;
            uint64_t bit_pos = 0;
            for (uint32_t k = 0; k < take; k++) {
                size_t bi = (size_t)(bit_pos >> 3);
                unsigned bo = (unsigned)(bit_pos & 7u);
                uint64_t acc = 0;
                size_t avail = nbytes - bi;
                size_t load_n = avail < 8 ? avail : 8;
                memcpy(&acc, bp + bi, load_n);
                out[written++] = (uint32_t)((acc >> bo) & mask);
                bit_pos += bit_width;
            }
        }
    }
    return (written == count) ? 0 : -5;
}

static int decode_def_levels_bit1(
    const uint8_t *src,
    size_t src_len,
    uint32_t count,
    uint8_t *out_flags,
    uint32_t *out_non_null
) {
    /* Fast path: single all-ones RLE run */
    if (src_len >= 2) {
        size_t p0 = 0;
        uint64_t h0 = 0;
        if (read_uvarint(src, src_len, &p0, &h0) == 0 && (h0 & 1u) == 0 && p0 < src_len) {
            if ((h0 >> 1) >= count && src[p0] == 1u) {
                *out_non_null = count;
                return 1; /* 1 = all valid fast path */
            }
        }
    }
    size_t p = 0;
    uint32_t written = 0;
    uint32_t non_null = 0;
    while (written < count && p < src_len) {
        uint64_t hdr = 0;
        if (read_uvarint(src, src_len, &p, &hdr) != 0) return -1;
        if ((hdr & 1u) == 0) {
            uint64_t run = hdr >> 1;
            if (p >= src_len) return -2;
            uint8_t val = src[p++] & 1u;
            uint32_t take = (run > (uint64_t)(count - written)) ? (count - written) : (uint32_t)run;
            memset(out_flags + written, val, take);
            if (val) non_null += take;
            written += take;
        } else {
            uint64_t groups = hdr >> 1;
            if (p + groups > src_len) return -3;
            for (uint64_t g = 0; g < groups && written < count; g++) {
                uint8_t byte_v = src[p + g];
                for (unsigned b = 0; b < 8 && written < count; b++) {
                    uint8_t bit = (byte_v >> b) & 1u;
                    out_flags[written++] = bit;
                    non_null += bit;
                }
            }
            p += (size_t)groups;
        }
    }
    if (written != count) return -4;
    *out_non_null = non_null;
    return (non_null == count) ? 1 : 0;
}

static inline int ensure_cap(uint8_t **buf, uint64_t *cap, uint64_t needed) {
    if (needed <= *cap) return 0;
    uint64_t ncap = (*cap) ? (*cap) : 65536u;
    while (ncap < needed) {
        if (ncap > SIZE_MAX / 2) return -1;
        ncap *= 2u;
    }
    uint8_t *nb = (uint8_t *)realloc(*buf, (size_t)ncap);
    if (!nb) return -1;
    *buf = nb;
    *cap = ncap;
    return 0;
}

static inline uint32_t dict_string_len(const DictBuf *db, uint32_t idx) {
    return db->offsets[idx + 1] - db->offsets[idx] - sizeof(uint32_t);
}

static void decode_shard(ShardJob *j, Scratch *workspace) {
    uint32_t total_rows = 0;
    uint64_t est_data = 0;
    uint32_t max_uncomp = 0;
    uint32_t max_flags = 0, max_indices = 0;
    for (uint32_t pi = j->p0; pi < j->p1; pi++) {
        const PageDesc *pd = &j->pages[pi];
        if (pd->num_values > UINT32_MAX - total_rows) { j->rc = -10; return; }
        total_rows += pd->num_values;
        est_data += pd->uncomp_size;
        if (pd->encoding && pd->compression && pd->is_compressed && pd->uncomp_size > max_uncomp)
            max_uncomp = pd->uncomp_size;
        if (pd->max_def_level && pd->num_values > max_flags) max_flags = pd->num_values;
        if (pd->encoding && pd->num_values > max_indices) max_indices = pd->num_values;
    }

    /* Each worker owns one aligned block across all pages and successive columns of this file. */
    uint64_t needed = (uint64_t)max_indices * sizeof(uint32_t) + max_flags + max_uncomp + 1u;
    if (needed > SIZE_MAX) { j->rc = -10; return; }
    if (needed > workspace->capacity) {
        uint8_t *buf = (uint8_t *)realloc(workspace->data, (size_t)needed);
        if (!buf) { j->rc = -10; return; }
        workspace->data = buf;
        workspace->capacity = (size_t)needed;
    }
    uint32_t *idx_buf = (uint32_t *)workspace->data;
    uint8_t *def_flags = (uint8_t *)(idx_buf + max_indices);

    size_t off_elem = j->is_large ? sizeof(int64_t) : sizeof(int32_t);
    uint64_t off_bytes = ((uint64_t)total_rows + 1) * off_elem;
    if (off_bytes > SIZE_MAX || est_data > SIZE_MAX - 4096u) { j->rc = -10; return; }
    void *offsets = malloc((size_t)off_bytes);
    uint64_t data_cap = est_data + 4096u;
    uint8_t *data = (uint8_t *)malloc((size_t)data_cap);
    if (!offsets || !data) {
        free(offsets); free(data);
        j->rc = -10;
        return;
    }

    int32_t *off32 = j->is_large ? NULL : (int32_t *)offsets;
    int64_t *off64 = j->is_large ? (int64_t *)offsets : NULL;
    if (j->is_large) off64[0] = 0; else off32[0] = 0;

    uint8_t *valid = NULL;
    uint64_t valid_bytes = 0;
    uint32_t row_cur = 0;
    uint32_t null_cnt = 0;
    uint64_t data_cur = 0;

    for (uint32_t pi = j->p0; pi < j->p1; pi++) {
        const PageDesc *pd = &j->pages[pi];
        const uint8_t *raw = j->file_buf + pd->data_off;
        /* PLAIN values only shrink as length prefixes are stripped. Dictionary indices can expand. */
        uint8_t *scratch = def_flags + max_flags;
        if (pd->encoding == 0) {
            if (ensure_cap(&data, &data_cap, data_cur + pd->uncomp_size) != 0) { j->rc = -18; goto fail; }
            scratch = data + data_cur;
        }
        const uint8_t *val_ptr = NULL;
        size_t val_len = 0;
        const uint8_t *def_ptr = NULL;
        size_t def_len = 0;

        if (pd->page_type == 0) {
            const uint8_t *page_data = raw;
            size_t page_len = pd->uncomp_size;
            if (pd->compression == 1) {
                if (snappy_decompress(j->snappy, raw, pd->comp_size, scratch, page_len, &page_data) != 0) {
                    j->rc = -11;
                    goto fail;
                }
            }
            size_t pos = 0;
            if (pd->max_def_level == 1) {
                if (pos + 4 > page_len) { j->rc = -12; goto fail; }
                uint32_t dl = rd_u32(page_data + pos);
                pos += 4;
                if (pos + dl > page_len) { j->rc = -13; goto fail; }
                def_ptr = page_data + pos;
                def_len = dl;
                pos += dl;
            }
            val_ptr = page_data + pos;
            val_len = page_len - pos;
        } else {
            /* DATA_PAGE_V2 */
            size_t hdr_prefix = (size_t)pd->rep_byte_len + (size_t)pd->def_byte_len;
            if (hdr_prefix > pd->comp_size || hdr_prefix > pd->uncomp_size) { j->rc = -14; goto fail; }
            if (pd->max_def_level == 1) {
                def_ptr = raw + pd->rep_byte_len;
                def_len = pd->def_byte_len;
            }
            const uint8_t *comp_vals = raw + hdr_prefix;
            size_t comp_vals_len = pd->comp_size - hdr_prefix;
            size_t uncomp_vals_len = pd->uncomp_size - hdr_prefix;
            if (pd->is_compressed && pd->compression == 1) {
                if (snappy_decompress(j->snappy, comp_vals, comp_vals_len, scratch, uncomp_vals_len, &val_ptr) != 0) {
                    j->rc = -15;
                    goto fail;
                }
                val_len = uncomp_vals_len;
            } else {
                val_ptr = comp_vals;
                val_len = comp_vals_len;
            }
        }

        int all_valid = 1;
        uint32_t non_null = pd->num_values;
        if (pd->max_def_level == 1) {
            int drc = decode_def_levels_bit1(def_ptr, def_len, pd->num_values, def_flags, &non_null);
            if (drc < 0) { j->rc = -16; goto fail; }
            all_valid = drc;
        }

        if (!all_valid && valid == NULL) {
            valid_bytes = ((uint64_t)total_rows + 7u) >> 3;
            valid = (uint8_t *)malloc((size_t)valid_bytes);
            if (!valid) { j->rc = -17; goto fail; }
            memset(valid, 0xFF, (size_t)valid_bytes);
        }

        if (pd->encoding == 0) {
            /* PLAIN BYTE_ARRAY */
            size_t vp = 0;
            for (uint32_t k = 0; k < pd->num_values; k++) {
                if (all_valid || def_flags[k]) {
                    if (vp + 4 > val_len) { j->rc = -19; goto fail; }
                    uint32_t slen = rd_u32(val_ptr + vp);
                    vp += 4;
                    if (vp + slen > val_len) { j->rc = -20; goto fail; }
                    if (slen > 0) {
                        memmove(data + data_cur, val_ptr + vp, slen);
                        data_cur += slen;
                    }
                    vp += slen;
                } else {
                    valid[row_cur >> 3] &= (uint8_t)~(1u << (row_cur & 7u));
                    null_cnt++;
                }
                row_cur++;
                if (j->is_large) off64[row_cur] = (int64_t)data_cur;
                else off32[row_cur] = (int32_t)data_cur;
            }
        } else if (pd->encoding == 8 || pd->encoding == 2) {
            /* RLE_DICTIONARY / PLAIN_DICTIONARY */
            if (pd->dict_id < 0) { j->rc = -21; goto fail; }
            const DictBuf *db = &j->dicts[pd->dict_id];
            if (non_null > 0) {
                if (val_len < 1) { j->rc = -22; goto fail; }
                uint32_t bw = val_ptr[0];
                if (decode_rle_u32(val_ptr + 1, val_len - 1, bw, non_null, idx_buf) != 0) {
                    j->rc = -23;
                    goto fail;
                }
            }
            uint64_t extra_bytes = 0;
            for (uint32_t i = 0; i < non_null; i++) {
                uint32_t idx = idx_buf[i];
                if (idx >= db->n_entries) { j->rc = -24; goto fail; }
                extra_bytes += dict_string_len(db, idx);
            }
            if (ensure_cap(&data, &data_cap, data_cur + extra_bytes) != 0) { j->rc = -25; goto fail; }
            uint32_t ii = 0;
            for (uint32_t k = 0; k < pd->num_values; k++) {
                if (all_valid || def_flags[k]) {
                    uint32_t idx = idx_buf[ii++];
                    uint32_t s0 = db->offsets[idx] + sizeof(uint32_t);
                    uint32_t slen = dict_string_len(db, idx);
                    if (slen > 0) {
                        memcpy(data + data_cur, db->data + s0, slen);
                        data_cur += slen;
                    }
                } else {
                    valid[row_cur >> 3] &= (uint8_t)~(1u << (row_cur & 7u));
                    null_cnt++;
                }
                row_cur++;
                if (j->is_large) off64[row_cur] = (int64_t)data_cur;
                else off32[row_cur] = (int32_t)data_cur;
            }
        } else {
            j->rc = -26;
            goto fail;
        }
        if (!j->is_large && data_cur > 2147483647ULL) {
            j->rc = -27;
            goto fail;
        }
    }

    j->n_rows = row_cur;
    j->null_count = null_cnt;
    j->offsets = offsets;
    j->offsets_bytes = off_bytes;
    j->data = data;
    j->data_bytes = data_cur;
    j->valid = valid;
    j->valid_bytes = valid_bytes;
    j->rc = 0;
    return;

fail:
    free(offsets);
    free(data);
    free(valid);
}

typedef struct {
    _Atomic uint32_t *next;
    uint32_t count;
    ShardJob *jobs;
    Scratch *scratch;
} Worker;

static void *decode_work(void *arg) {
    Worker *worker = (Worker *)arg;
    for (;;) {
        uint32_t k = atomic_fetch_add_explicit(worker->next, 1, memory_order_relaxed);
        if (k >= worker->count) break;
        decode_shard(&worker->jobs[k], worker->scratch);
    }
    return NULL;
}

typedef struct {
    uint32_t n_rows;
    uint32_t null_count;
    uint64_t offsets_ptr;
    uint64_t offsets_bytes;
    uint64_t data_ptr;
    uint64_t data_bytes;
    uint64_t valid_ptr;
    uint64_t valid_bytes;
} ShardOut;

void native_free(void *p) {
    free(p);
}

int read_parquet_string_col_parallel(
    const uint8_t *file_buf,
    size_t file_size,
    uint32_t n_rgs,
    const uint64_t *rg_chunk_starts,
    const uint64_t *rg_chunk_sizes,
    const uint64_t *rg_num_values,
    const uint8_t *rg_compressions,
    uint8_t max_def_level,
    int is_large,
    uint32_t num_threads,
    uint32_t shard_capacity,
    SnappyUncompress uncompress,
    SnappyMaxCompressedLength max_compressed_length,
    SnappyPage decode_page,
    Scratch *scratch,
    ShardOut *out_shards,
    uint32_t *out_n_shards
) {
    if (n_rgs == 0 || num_threads == 0) return -1;
    if (shard_capacity < num_threads || shard_capacity > 64) return -1;
    Snappy snappy = {uncompress, max_compressed_length, decode_page};

    PageDesc *pages = NULL;
    uint32_t n_pages = 0, pages_cap = 256;
    pages = (PageDesc *)malloc(pages_cap * sizeof(PageDesc));
    DictBuf *dicts = (DictBuf *)calloc(n_rgs, sizeof(DictBuf));
    if (!pages || !dicts) { free(pages); free(dicts); return -2; }

    int rc = 0;
    for (uint32_t r = 0; r < n_rgs; r++) {
        uint64_t start = rg_chunk_starts[r];
        if (start > file_size || rg_chunk_sizes[r] > file_size - start) { rc = -3; goto cleanup_meta; }
        uint64_t end = start + rg_chunk_sizes[r];
        uint64_t seen_vals = 0;
        size_t pos = (size_t)start;
        int32_t dict_id = -1;
        uint8_t comp = rg_compressions[r];
        if (comp != 0 && comp != 1) { rc = -4; goto cleanup_meta; }

        while (pos < (size_t)end && seen_vals < rg_num_values[r]) {
            ParsedHeader ph;
            if (parse_page_header(file_buf, (size_t)end, &pos, &ph) != 0) { rc = -5; goto cleanup_meta; }
            if (ph.comp_size < 0 || ph.uncomp_size < 0 || ph.num_values < 0 || (size_t)ph.comp_size > end - pos ||
                ((!comp || (ph.page_type == 3 && !ph.is_compressed)) && ph.comp_size != ph.uncomp_size)) {
                rc = -6;
                goto cleanup_meta;
            }
            if (ph.page_type == 2) {
                /* DICTIONARY_PAGE */
                if (dict_id >= 0 || ph.num_values > ph.uncomp_size / 4) { rc = -7; goto cleanup_meta; }
                uint8_t *dbuf = (uint8_t *)malloc((size_t)ph.uncomp_size + 1u);
                if (!dbuf) { rc = -8; goto cleanup_meta; }
                dicts[r].data = dbuf;
                if (comp == 1) {
                    if (snappy_decompress(snappy, file_buf + pos, ph.comp_size, dbuf, ph.uncomp_size, NULL) != 0) {
                        rc = -9;
                        goto cleanup_meta;
                    }
                } else {
                    memcpy(dbuf, file_buf + pos, (size_t)ph.uncomp_size);
                }
                uint32_t ne = (uint32_t)ph.num_values;
                uint32_t *doffs = (uint32_t *)malloc((size_t)(ne + 1) * sizeof(uint32_t));
                if (!doffs) { rc = -10; goto cleanup_meta; }
                dicts[r].offsets = doffs;
                size_t dp = 0;
                doffs[0] = 0;
                for (uint32_t e = 0; e < ne; e++) {
                    if (dp + 4 > (size_t)ph.uncomp_size) { rc = -11; goto cleanup_meta; }
                    uint32_t sl = rd_u32(dbuf + dp);
                    dp += 4;
                    if (sl > (size_t)ph.uncomp_size - dp) { rc = -12; goto cleanup_meta; }
                    dp += sl;
                    doffs[e + 1] = (uint32_t)dp;
                }
                dicts[r].n_entries = ne;
                dict_id = (int32_t)r;
            } else if (ph.page_type == 0 || ph.page_type == 3) {
                if (ph.page_type == 0 && max_def_level == 1 && ph.def_encoding != 3) { rc = -13; goto cleanup_meta; }
                if (ph.page_type == 3 && (ph.rep_byte_len != 0 || ph.def_byte_len < 0)) { rc = -14; goto cleanup_meta; }
                if (ph.encoding != 0 && ph.encoding != 2 && ph.encoding != 8) { rc = -15; goto cleanup_meta; }
                if (n_pages == pages_cap) {
                    if (pages_cap > UINT32_MAX / 2u) { rc = -16; goto cleanup_meta; }
                    pages_cap *= 2u;
                    PageDesc *np = (PageDesc *)realloc(pages, pages_cap * sizeof(PageDesc));
                    if (!np) { rc = -16; goto cleanup_meta; }
                    pages = np;
                }
                PageDesc *pd = &pages[n_pages++];
                pd->data_off = (uint64_t)pos;
                pd->comp_size = (uint32_t)ph.comp_size;
                pd->uncomp_size = (uint32_t)ph.uncomp_size;
                pd->num_values = (uint32_t)ph.num_values;
                pd->def_byte_len = (uint32_t)ph.def_byte_len;
                pd->rep_byte_len = (uint32_t)ph.rep_byte_len;
                pd->dict_id = dict_id;
                pd->page_type = (uint8_t)ph.page_type;
                pd->encoding = (uint8_t)ph.encoding;
                pd->compression = comp;
                pd->is_compressed = ph.page_type == 0 || ph.is_compressed;
                pd->max_def_level = max_def_level;
                seen_vals += (uint64_t)ph.num_values;
            }
            pos += (size_t)ph.comp_size;
        }
        if (seen_vals != rg_num_values[r]) { rc = -17; goto cleanup_meta; }
    }

    if (n_pages == 0) {
        *out_n_shards = 0;
        rc = 0;
        goto cleanup_meta;
    }

    /* Assign contiguous page ranges dynamically but publish them in file order. */
    if (num_threads > n_pages) num_threads = n_pages;
    uint32_t n_shards = shard_capacity < n_pages ? shard_capacity : n_pages;
    uint64_t total_work = 0;
    for (uint32_t i = 0; i < n_pages; i++) total_work += pages[i].uncomp_size;

    ShardJob jobs[64];
    pthread_t tids[64];
    uint32_t cur_p = 0;
    uint64_t rem_work = total_work;
    for (uint32_t s = 0; s < n_shards; s++) {
        uint32_t rem_s = n_shards - s;
        uint32_t p0 = cur_p;
        uint32_t p1;
        if (rem_s == 1) {
            p1 = n_pages;
        } else {
            uint64_t target = rem_work / rem_s;
            uint64_t acc = 0;
            uint32_t max_p1 = n_pages - (rem_s - 1);
            p1 = p0;
            while (p1 < max_p1 && (p1 == p0 || acc < target)) {
                acc += pages[p1].uncomp_size;
                p1++;
            }
            rem_work -= acc;
        }
        cur_p = p1;
        memset(&jobs[s], 0, sizeof(ShardJob));
        jobs[s].file_buf = file_buf;
        jobs[s].snappy = snappy;
        jobs[s].pages = pages;
        jobs[s].dicts = dicts;
        jobs[s].p0 = p0;
        jobs[s].p1 = p1;
        jobs[s].is_large = is_large;
    }

    Worker workers[64];
    _Atomic uint32_t next = 0;
    for (uint32_t s = 0; s < num_threads; s++) {
        workers[s] = (Worker){&next, n_shards, jobs, &scratch[s]};
    }
    uint32_t launched = 1;
    for (; launched < num_threads; launched++) {
        if (pthread_create(&tids[launched], NULL, decode_work, &workers[launched]) != 0) break;
    }
    if (launched == num_threads) decode_work(&workers[0]);
    for (uint32_t s = 1; s < launched; s++) pthread_join(tids[s], NULL);
    if (launched != num_threads) jobs[0].rc = -18;

    for (uint32_t s = 0; s < n_shards; s++) {
        if (jobs[s].rc != 0) {
            rc = jobs[s].rc;
            for (uint32_t k = 0; k < n_shards; k++) {
                free(jobs[k].offsets);
                free(jobs[k].data);
                free(jobs[k].valid);
            }
            goto cleanup_meta;
        }
    }

    for (uint32_t s = 0; s < n_shards; s++) {
        out_shards[s].n_rows = jobs[s].n_rows;
        out_shards[s].null_count = jobs[s].null_count;
        out_shards[s].offsets_ptr = (uint64_t)(uintptr_t)jobs[s].offsets;
        out_shards[s].offsets_bytes = jobs[s].offsets_bytes;
        out_shards[s].data_ptr = (uint64_t)(uintptr_t)jobs[s].data;
        out_shards[s].data_bytes = jobs[s].data_bytes;
        out_shards[s].valid_ptr = (uint64_t)(uintptr_t)jobs[s].valid;
        out_shards[s].valid_bytes = jobs[s].valid_bytes;
    }
    *out_n_shards = n_shards;
    rc = 0;

cleanup_meta:
    for (uint32_t r = 0; r < n_rgs; r++) {
        free(dicts[r].offsets);
        free(dicts[r].data);
    }
    free(dicts);
    free(pages);
    return rc;
}
"""


class _Scratch(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("capacity", ctypes.c_size_t)]


class _ShardOutStruct(ctypes.Structure):
    _fields_ = [
        ("n_rows", ctypes.c_uint32),
        ("null_count", ctypes.c_uint32),
        ("offsets_ptr", ctypes.c_uint64),
        ("offsets_bytes", ctypes.c_uint64),
        ("data_ptr", ctypes.c_uint64),
        ("data_bytes", ctypes.c_uint64),
        ("valid_ptr", ctypes.c_uint64),
        ("valid_bytes", ctypes.c_uint64),
    ]


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.native_free.restype = None
    lib.native_free.argtypes = [ctypes.c_void_p]
    lib.read_parquet_string_col_parallel.restype = ctypes.c_int
    lib.read_parquet_string_col_parallel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_Scratch),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]


def _codec_code(compression: str) -> int | None:
    c = compression.upper()
    if c == "UNCOMPRESSED":
        return 0
    if c == "SNAPPY":
        return 1
    return None


@cache
def _system_snappy() -> ctypes.CDLL | None:
    """Keep the system Snappy library alive while native workers use its C entry points."""
    try:
        try:
            lib = ctypes.CDLL("libsnappy.so.1")
        except OSError:
            if sys.platform != "darwin":
                return None
            prefix = os.environ.get("HOMEBREW_PREFIX", "")
            soname = "libsnappy.1.dylib"
            lib = ctypes.CDLL(os.path.join(prefix, "lib", soname) if os.path.isabs(prefix) else soname)
        lib.snappy_uncompress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.snappy_uncompress.restype = ctypes.c_int
        lib.snappy_max_compressed_length.argtypes = [ctypes.c_size_t]
        lib.snappy_max_compressed_length.restype = ctypes.c_size_t
    except (OSError, AttributeError):
        return None
    return lib


def _codec_flags() -> tuple[str, ...]:
    return ("-DOPTIMIZE_SNAPPY",) if not pa.Codec.is_available("snappy") and _system_snappy() is None else ()


def _arrow_snappy():
    """Borrow one Arrow-decoded page per worker when the system lacks a standalone Snappy library."""
    codec = pa.Codec("snappy")
    pages: dict[int, pa.Buffer] = {}

    @ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p))
    def decode(src, length, size, out):
        try:
            # Codec.decompress releases the GIL. Keep its memory alive through the C worker's row scan.
            worker = get_ident()
            pages.pop(worker, None)
            page = codec.decompress(pa.foreign_buffer(src, length), size)
            if page.size != size:
                return
            pages[worker] = page
            out[0] = page.address
        except (MemoryError, OSError, pa.ArrowException):
            out[0] = None

    return decode


def start_native_parquet_compile() -> None:
    """Start background C11 compilation of the parallel Parquet string decoder."""
    if has_c_compiler():
        start_background_compile(_UNIT_NAME, _C_SOURCE, opt_level=_OPT_LEVEL, extra_flags=_codec_flags())


@contextmanager
def open_local_parquet(path: str) -> Iterator[tuple[pq.ParquetFile, pa.Buffer]]:
    """Share one file mapping between Arrow metadata, native pages and the footer fingerprint."""
    with pa.memory_map(path, "r") as source:
        file_buf = source.read_buffer()
        with pq.ParquetFile(file_buf) as pf:
            yield pf, file_buf


def read_local_parquet_table_fast(path: str, num_threads: int) -> pa.Table | None:
    """Read a local Parquet file using parallel C11 page decompression when supported."""
    if not has_c_compiler() or num_threads <= 1:
        return None
    with open_local_parquet(path) as (pf, file_buf):
        return read_mapped_parquet_table_fast(pf, file_buf, num_threads)


def read_mapped_parquet_table_fast(pf: pq.ParquetFile, file_buf: pa.Buffer, num_threads: int) -> pa.Table | None:
    """Return the decoded table or None when the caller should read it through PyArrow."""
    # The native lengths and bit-packed dictionary indices are loaded as little-endian words.
    if sys.byteorder != "little" or not has_c_compiler() or num_threads <= 1:
        return None

    md = pf.metadata
    if md.num_row_groups == 0 or md.num_rows == 0:
        return None
    arrow_schema = pf.schema_arrow
    pq_schema = pf.schema
    if len(arrow_schema) != len(pq_schema):
        return None

    native_col_indices: list[int] = []
    for col_idx, field in enumerate(arrow_schema):
        if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
            continue
        pq_col = pq_schema.column(col_idx)
        if pq_col.physical_type != "BYTE_ARRAY" or pq_col.max_repetition_level != 0 or pq_col.max_definition_level > 1:
            continue
        total_comp = 0
        supported = True
        for rg_i in range(md.num_row_groups):
            cc = md.row_group(rg_i).column(col_idx)
            if _codec_code(cc.compression) is None:
                supported = False
                break
            total_comp += cc.total_compressed_size
        if supported and total_comp >= _MIN_NATIVE_BYTES:
            native_col_indices.append(col_idx)

    if not native_col_indices:
        return None

    native_set = set(native_col_indices)
    other_cols = [arrow_schema.field(i).name for i in range(len(arrow_schema)) if i not in native_set]
    other_table = pf.read(columns=other_cols) if other_cols else None
    lib = ensure_compiled_lib(
        _UNIT_NAME, _C_SOURCE, _bind_signatures, opt_level=_OPT_LEVEL, extra_flags=_codec_flags()
    )

    native_arrays: dict[int, pa.ChunkedArray] = {}
    eff_threads = min(num_threads, 64)
    shard_capacity = min(4 * eff_threads, 64)
    scratch = (_Scratch * eff_threads)()
    snappy = _system_snappy()
    use_arrow_codec = snappy is None and pa.Codec.is_available("snappy")
    try:
        file_size = len(file_buf)
        if file_size == 0:
            return None
        buf_addr = file_buf.address
        n_rgs = md.num_row_groups
        rg_starts = (ctypes.c_uint64 * n_rgs)()
        rg_sizes = (ctypes.c_uint64 * n_rgs)()
        rg_vals = (ctypes.c_uint64 * n_rgs)()
        rg_comps = (ctypes.c_uint8 * n_rgs)()

        for col_idx in native_col_indices:
            field = arrow_schema.field(col_idx)
            pq_col = pq_schema.column(col_idx)
            total_uncomp = 0
            for r in range(n_rgs):
                cc = md.row_group(r).column(col_idx)
                start_off = cc.dictionary_page_offset if cc.has_dictionary_page else cc.data_page_offset
                if start_off is None or start_off < 0:
                    return None
                rg_starts[r] = start_off
                rg_sizes[r] = cc.total_compressed_size
                rg_vals[r] = cc.num_values
                code = _codec_code(cc.compression)
                if code is None:
                    return None
                rg_comps[r] = code
                total_uncomp += cc.total_uncompressed_size

            use_large = pa.types.is_large_string(field.type) or total_uncomp > 1_800_000_000
            out_arr_type = pa.large_string() if use_large else pa.string()
            shards_out = (_ShardOutStruct * shard_capacity)()
            n_shards_c = ctypes.c_uint32(0)

            rc = lib.read_parquet_string_col_parallel(
                buf_addr,
                file_size,
                n_rgs,
                rg_starts,
                rg_sizes,
                rg_vals,
                rg_comps,
                pq_col.max_definition_level,
                1 if use_large else 0,
                eff_threads,
                shard_capacity,
                snappy.snappy_uncompress if snappy is not None else None,
                snappy.snappy_max_compressed_length if snappy is not None else None,
                _arrow_snappy() if use_arrow_codec and 1 in rg_comps else None,
                scratch,
                shards_out,
                ctypes.byref(n_shards_c),
            )
            if rc != 0:
                return None

            chunks: list[pa.Array] = []
            for s in range(n_shards_c.value):
                sh = shards_out[s]
                off_buf = OwnedCBuffer(sh.offsets_ptr, sh.offsets_bytes, lib.native_free).as_arrow_buffer()
                data_buf = OwnedCBuffer(sh.data_ptr, sh.data_bytes, lib.native_free).as_arrow_buffer()
                valid_buf = (
                    OwnedCBuffer(sh.valid_ptr, sh.valid_bytes, lib.native_free).as_arrow_buffer()
                    if sh.valid_ptr
                    else None
                )
                chunks.append(
                    pa.Array.from_buffers(
                        out_arr_type,
                        sh.n_rows,
                        [valid_buf, off_buf, data_buf],
                        null_count=sh.null_count,
                    )
                )
            native_arrays[col_idx] = pa.chunked_array(chunks, type=out_arr_type)
    finally:
        for buf in scratch:
            if buf.data:
                lib.native_free(buf.data)

    out_cols: list[Any] = []
    out_fields: list[pa.Field] = []
    for col_idx, field in enumerate(arrow_schema):
        if col_idx in native_arrays:
            arr = native_arrays[col_idx]
            out_cols.append(arr)
            out_fields.append(pa.field(field.name, arr.type, nullable=field.nullable, metadata=field.metadata))
        else:
            assert other_table is not None
            out_cols.append(other_table.column(field.name))
            out_fields.append(field)
    return pa.Table.from_arrays(out_cols, schema=pa.schema(out_fields, metadata=arrow_schema.metadata))
