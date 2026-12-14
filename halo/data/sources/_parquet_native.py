"""Parallel C11 Parquet BYTE_ARRAY (Snappy / Uncompressed) page reader producing zero-copy PyArrow chunks."""

from __future__ import annotations

import base64
import ctypes
import json
import os
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyarrow as pa

from halo.data.preprocessed._native_c_runtime import (
    C_LARGE_BUFFER,
    OwnedCBuffer,
    ensure_compiled_lib,
    has_c_compiler,
    start_background_compile,
)

if TYPE_CHECKING:
    import pyarrow.parquet as pq

_UNIT_NAME = "parquet_native"

# The threshold controls fan-out for the projection as a whole, never the choice of decoder per field.
_MIN_NATIVE_BYTES = 8 * 1024 * 1024
_SHARDS_PER_WORKER = 8
_PARTS = (
    ("PARQUET_UNIT=1", "-O0"),  # footer, page headers and dispatch; hot loops use O2 attr
    ("PARQUET_UNIT=2", "-O2"),  # Snappy
)

_C_SOURCE = (
    C_LARGE_BUFFER
    + r"""
#include <stdint.h>
#include <string.h>

int snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected);

#if PARQUET_UNIT == 1
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>

typedef struct {
    void *lock;
    int rc;
    uint8_t compression;
    uint32_t comp_size;
    uint32_t size;
    uint32_t n_entries;
    uint32_t *offsets;
    const uint8_t *data;
    uint8_t *decoded;
} DictBuf;

typedef struct {
    const uint8_t *data;
    DictBuf *dict;
    uint32_t comp_size;
    uint32_t uncomp_size;
    uint32_t num_values;
    uint32_t def_byte_len;
    int32_t num_nulls;     /* V2 only */
    uint8_t page_type;     /* 0 = V1, 3 = V2 */
    uint8_t compression;   /* 0 = UNCOMPRESSED, 1 = SNAPPY */
    uint8_t is_compressed;
    uint8_t max_def_level;
} PageDesc;

typedef struct {
    const PageDesc *pages;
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

typedef struct {
    const uint8_t *data;
    size_t size;
    size_t first_data;
    uint64_t raw_size;
    uint64_t num_values;
    uint8_t compression;
    uint8_t max_def_level;
    DictBuf dict;
    PageDesc *pages;
    uint32_t n_pages;
    int rc;
} RowGroup;

typedef struct { const uint8_t *data; size_t len; } Slice;
typedef struct { Slice key, value; } Metadata;
typedef struct {
    Slice name;
    int physical, nullable, supported;
    uint64_t bytes;
} Column;

typedef struct {
    const uint8_t *map;
    size_t size;
    Column *columns;
    Metadata *metadata;
    RowGroup *groups;
    uint32_t ncols, nmeta, nrg;
} Footer;

typedef struct { uint32_t index, large, count; } Projection;
#endif

static inline __attribute__((always_inline)) uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

/* Keep the metadata decoder out of each caller. Otherwise GCC clones the recursive
   Thrift walk for several depths and expands the same varint loop at every field. */
static __attribute__((noinline)) int read_uvarint(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    uint64_t val = 0;
    unsigned shift = 0;
    while (*pos < len) {
        uint8_t b = buf[(*pos)++];
        if (shift == 63 && b > 1) return -1;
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

#if PARQUET_UNIT == 1
static inline int64_t zigzag_decode(uint64_t u) {
    return (int64_t)((u >> 1) ^ (~(u & 1u) + 1u));
}

static __attribute__((noinline)) int read_ivarint(const uint8_t *buf, size_t len, size_t *pos, int64_t *out) {
    uint64_t u = 0;
    if (read_uvarint(buf, len, pos, &u) != 0) return -1;
    *out = zigzag_decode(u);
    return 0;
}

typedef struct { const uint8_t *p; size_t len, pos; } Cursor;
typedef struct { int id, type; } Field;

static __attribute__((cold, noinline)) int thrift_skip_val(const uint8_t *buf, size_t len, size_t *pos, uint8_t ftype, int depth) {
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
                if (read_uvarint(buf, len, pos, &cnt) != 0 || cnt > len - *pos) return -1;
            }
            for (uint64_t i = 0; i < cnt; i++) {
                if (thrift_skip_val(buf, len, pos, etype, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case 11: {
            uint64_t cnt = 0;
            if (read_uvarint(buf, len, pos, &cnt) != 0 || cnt > len - *pos) return -1;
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

static int skip_field(Cursor *c, Field f) {
    return thrift_skip_val(c->p, c->len, &c->pos, f.type, 0);
}

/* FileMetaData uses the same compact Thrift primitives as the page headers.
   Accept fields in ascending order; unfamiliar layouts go to the library reader. */
static __attribute__((noinline)) int next_field(Cursor *c, Field *f) {
    if (c->pos == c->len) return -1;
    uint8_t b = c->p[c->pos++];
    if (b == 0) return 0;
    int64_t id = f->id + (b >> 4);
    if (!(b >> 4) && read_ivarint(c->p, c->len, &c->pos, &id)) return -1;
    if (id <= f->id || id > INT16_MAX) return -1;
    f->id = (int)id;
    f->type = b & 15;
    return f->id;
}

static __attribute__((noinline)) int number(Cursor *c, Field f, int type, int64_t *v) {
    return f.type != type || read_ivarint(c->p, c->len, &c->pos, v) ||
           (type == 5 && (*v > INT32_MAX || *v < INT32_MIN));
}

static int binary(Cursor *c, Slice *s) {
    uint64_t n;
    if (read_uvarint(c->p, c->len, &c->pos, &n) || n > c->len - c->pos) return -1;
    *s = (Slice){c->p + c->pos, (size_t)n};
    c->pos += n;
    return 0;
}

static int list_count(Cursor *c, Field f, int element, uint32_t *n) {
    if (f.type != 9 || c->pos == c->len) return -1;
    uint8_t h = c->p[c->pos++];
    uint64_t count = h >> 4;
    if ((h & 15) != element || (count == 15 && read_uvarint(c->p, c->len, &c->pos, &count)) ||
        count > c->len - c->pos) return -1;
    *n = (uint32_t)count;
    return 0;
}

static int schema_element(Cursor *c, Column *col, uint32_t children) {
    Field f = {0};
    int id;
    int64_t physical = -1, repetition = -1, converted = -1, count = 0;
    Slice name = {0};
    int logical_type = 0, has_field_id = 0;
    while ((id = next_field(c, &f)) > 0) {
        if (id == 1) {
            if (number(c, f, 5, &physical)) return -1;
        } else if (id == 3) {
            if (number(c, f, 5, &repetition)) return -1;
        } else if (id == 4) {
            if (f.type != 8 || binary(c, &name)) return -1;
        } else if (id == 5) {
            if (number(c, f, 5, &count)) return -1;
        } else if (id == 6) {
            if (number(c, f, 5, &converted)) return -1;
        } else if (id == 9) {
            /* Parquet field IDs become Arrow field metadata. */
            int64_t field_id;
            if (number(c, f, 5, &field_id)) return -1;
            has_field_id = 1;
        } else if (id == 10 && physical == 6) {
            Field logical = {0};
            if (f.type != 12 || next_field(c, &logical) <= 0 || logical.type != 12 ||
                skip_field(c, logical) || next_field(c, &logical)) return -1;
            logical_type = logical.id;
        } else if (skip_field(c, f)) return -1;
    }
    if (id || !name.data || count != children) return -1;
    if (children) return physical != -1;
    if (physical < 0 || physical > 7 || (repetition != 0 && repetition != 1)) return -1;
    col->name = name;
    col->physical = physical;
    col->nullable = repetition;
    /* Eligibility is per column. A projection may omit unsupported fields. */
    col->supported = !has_field_id && physical == 6 && logical_type <= 1 &&
                     (converted == 0 || (converted == -1 && logical_type == 1));
    return 0;
}

static __attribute__((noinline)) int column_metadata(Cursor *c, Footer *file, uint32_t i, RowGroup *g) {
    Column *col = &file->columns[i];
    Field f = {0};
    int id;
    int64_t physical = -1, codec = -1, values = -1, comp = -1, plain = -1, data = -1, dict = -1;
    Slice path = {0};
    uint32_t count = 0;
    while ((id = next_field(c, &f)) > 0) {
        if (id == 1) {
            if (number(c, f, 5, &physical)) return -1;
        } else if (id == 2) {
            if (list_count(c, f, 5, &count) || !count) return -1;
            for (uint32_t j = 0; j < count; j++) {
                int64_t encoding;
                if (read_ivarint(c->p, c->len, &c->pos, &encoding) || encoding < 0 || encoding > INT32_MAX) return -1;
            }
        } else if (id == 3) {
            uint32_t depth;
            if (list_count(c, f, 8, &depth) || depth != 1 || binary(c, &path)) return -1;
        } else if (id == 4) {
            if (number(c, f, 5, &codec)) return -1;
        } else if (id == 5) {
            if (number(c, f, 6, &values)) return -1;
        } else if (id == 6) {
            if (number(c, f, 6, &plain)) return -1;
        } else if (id == 7) {
            if (number(c, f, 6, &comp)) return -1;
        } else if (id == 9) {
            if (number(c, f, 6, &data)) return -1;
        } else if (id == 11) {
            if (number(c, f, 6, &dict) || dict < 4 || dict >= data) return -1;
        } else if (skip_field(c, f)) return -1;
    }
    int64_t start = dict >= 0 ? dict : data;
    size_t limit = c->p - file->map;
    if (id || physical != col->physical || !count || !path.data || path.len != col->name.len ||
        memcmp(path.data, col->name.data, path.len) || codec < 0 ||
        values <= 0 || plain <= 0 || comp <= 0 || start < 4 || (uint64_t)start > limit ||
        (uint64_t)comp > limit - start || data - start >= comp) return -1;
    g->data = file->map + start;
    g->size = comp;
    g->first_data = data - start;
    g->raw_size = plain;
    g->num_values = values;
    if (codec > 1) col->supported = 0;
    g->compression = codec == 1;
    g->max_def_level = col->nullable;
    uint64_t work = plain > comp ? plain : comp;
    if (work > UINT64_MAX - col->bytes) return -1;
    col->bytes += work;
    return 0;
}

static int column_chunk(Cursor *c, Footer *file, uint32_t i, RowGroup *g) {
    Field f = {0};
    int id;
    int64_t offset = -1;
    while ((id = next_field(c, &f)) > 0) {
        if (id == 1 || id == 8 || id == 9) return -1;  /* External file or encrypted chunk. */
        if (id == 2) {
            if (number(c, f, 6, &offset)) return -1;
        } else if (id == 3) {
            if (f.type != 12 || column_metadata(c, file, i, g)) return -1;
        } else if (skip_field(c, f)) return -1;
    }
    return id || offset < 0 || !g->data;
}

static int row_group(Cursor *c, Footer *file, uint32_t row, int64_t *remaining) {
    Field f = {0};
    int id;
    int64_t size = -1, rows = -1;
    uint32_t width = 0;
    while ((id = next_field(c, &f)) > 0) {
        if (id == 1) {
            if (list_count(c, f, 12, &width) || width != file->ncols) return -1;
            for (uint32_t i = 0; i < width; i++) {
                if (column_chunk(c, file, i, &file->groups[i * file->nrg + row])) return -1;
            }
        } else if (id == 2) {
            if (number(c, f, 6, &size)) return -1;
        } else if (id == 3) {
            if (number(c, f, 6, &rows)) return -1;
        } else if (skip_field(c, f)) return -1;
    }
    if (id || !width || size < 0 || rows <= 0 || rows > *remaining) return -1;
    for (uint32_t i = 0; i < width; i++) {
        RowGroup *g = &file->groups[i * file->nrg + row];
        if (g->num_values != (uint64_t)rows || g->raw_size > (uint64_t)size) return -1;
        size -= g->raw_size;
    }
    if (size) return -1;
    *remaining -= rows;
    return 0;
}

static int key_value(Cursor *c, Metadata *kv) {
    Field f = {0};
    int id;
    while ((id = next_field(c, &f)) > 0) {
        if (f.type != 8 || id > 2 || binary(c, id == 1 ? &kv->key : &kv->value)) return -1;
    }
    return id || !kv->key.data || !kv->value.data;
}

int open_parquet(int fd, size_t size, Footer *file) {
    if (size < 12) return -1;
    const uint8_t *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) return -1;
    file->map = map;
    file->size = size;
    uint32_t length = rd_u32(map + size - 8);
    if (memcmp(map, "PAR1", 4) || memcmp(map + size - 4, "PAR1", 4) || length > size - 12) return -1;
    Cursor c = {map + size - 8 - length, length, 0};
    Field f = {0};
    int id;
    int64_t version = -1, rows = -1;
    while ((id = next_field(&c, &f)) > 0) {
        if (id == 1) {
            if (number(&c, f, 5, &version) || (version != 1 && version != 2)) return -1;
        } else if (id == 2) {
            uint32_t n;
            if (list_count(&c, f, 12, &n) || n <= 1 || n > (length - c.pos) / 4) return -1;
            file->ncols = n - 1;
            file->columns = calloc(file->ncols, sizeof(Column));
            if (!file->columns || schema_element(&c, NULL, file->ncols)) return -1;
            for (uint32_t i = 0; i < file->ncols; i++) {
                if (schema_element(&c, &file->columns[i], 0)) return -1;
            }
        } else if (id == 3) {
            if (number(&c, f, 6, &rows) || rows <= 0) return -1;
        } else if (id == 4) {
            uint32_t n;
            if (!file->ncols || list_count(&c, f, 12, &n) || !n ||
                (uint64_t)n * file->ncols > (length - c.pos) / 16) return -1;
            file->nrg = n;
            file->groups = calloc(n * file->ncols, sizeof(RowGroup));
            if (!file->groups) return -1;
            for (uint32_t r = 0; r < n; r++) {
                if (row_group(&c, file, r, &rows)) return -1;
            }
        } else if (id == 5) {
            if (list_count(&c, f, 12, &file->nmeta) || file->nmeta > (length - c.pos) / 4) return -1;
            file->metadata = calloc(file->nmeta, sizeof(Metadata));
            if (file->nmeta && !file->metadata) return -1;
            for (uint32_t i = 0; i < file->nmeta; i++) {
                if (key_value(&c, &file->metadata[i])) return -1;
            }
        } else if (id == 8 || id == 9 || skip_field(&c, f)) return -1;
    }
    return id || version < 0 || !file->nrg || rows || c.pos != length;
}

void close_parquet(Footer *file) {
    if (file->map) munmap((void *)file->map, file->size);
    free(file->metadata);
    free(file->groups);
    free(file->columns);
}
#elif PARQUET_UNIT == 2
static inline uint16_t rd_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

/* Snappy short literals and COPY_1/COPY_2 tags can all use the same bounded 16-byte transfer.
   The low two tag bits select the format. A four-byte copy offset always takes the checked path. */
typedef struct { uint32_t mask; uint16_t base; uint8_t len, step; } ShortTag;
#define TAGS(i) {0,16,(i)+1,(i)+2}, {255,((i)>>3)*256,((i)&7)+4,2}, {65535,0,(i)+1,3}, {0,0,255,5}
#define GROUP(i) TAGS(i), TAGS((i)+1), TAGS((i)+2), TAGS((i)+3)
#define BLOCK(i) GROUP(i), GROUP((i)+4), GROUP((i)+8), GROUP((i)+12)
static const ShortTag short_tags[] = {BLOCK(0), BLOCK(16), BLOCK(32), BLOCK(48)};

int snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected) {
    size_t start = 0;
    uint64_t decoded;
    if (read_uvarint(src, src_len, &start, &decoded) != 0) return -1;
    if (decoded != expected) return -2;
    size_t sp = start, dp = 0;
    while (sp < src_len) {
        if (src_len - sp >= 17 && expected - dp >= 16) {
            ShortTag op = short_tags[src[sp]];
            size_t off = op.base + (rd_u16(src + sp + 1) & op.mask);
            if (op.len <= 16 && off >= 16 && off <= dp) {
                const uint8_t *from = op.mask ? dst + dp - off : src + sp + 1;
                memcpy(dst + dp, from, 16);
                sp += op.step;
                dp += op.len;
                continue;
            }
        }
        uint8_t tag = src[sp++];
        uint8_t kind = tag & 3u;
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
            if (lit_len > src_len - sp || lit_len > expected - dp) return -4;
            memcpy(dst + dp, src + sp, lit_len);
            sp += lit_len;
            dp += lit_len;
        } else {
            size_t clen = 0, off = 0;
            if (kind <= 2) {
                if (sp + kind > src_len) return -5;
                uint16_t h = sp + 2 <= src_len ? rd_u16(src + sp) : src[sp];
                off = kind == 1 ? ((tag & 0xE0u) << 3) | (h & 0xFFu) : h;
                clen = kind == 1 ? ((tag >> 2) & 7u) + 4 : (tag >> 2) + 1;
                sp += kind;
            } else {
                if (sp + 4 > src_len) return -7;
                clen = (size_t)(tag >> 2) + 1;
                off = (size_t)rd_u32(src + sp);
                sp += 4;
            }
            if (off == 0 || off > dp || clen > expected - dp) return -8;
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

#endif

#if PARQUET_UNIT == 1
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O2")))
#endif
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

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O2")))
#endif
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

static int ensure_cap(uint8_t **buf, uint64_t *cap, uint64_t needed) {
    if (needed <= *cap) return 0;
    uint64_t ncap = (*cap) ? (*cap) : 65536u;
    if (needed > SIZE_MAX) return -1;
    while (ncap < needed) {
        if (ncap > SIZE_MAX / 2) { ncap = needed; break; }
        ncap *= 2u;
    }
    uint8_t *nb = (uint8_t *)realloc(*buf, (size_t)ncap);
    if (!nb) return -1;
    *buf = nb;
    *cap = ncap;
    return 0;
}

static int decode_dictionary(DictBuf *db) {
    const uint8_t *data = db->data;
    size_t size = db->size;
    if (db->compression) {
        db->decoded = alloc_large_buffer(size ? size : 1);
        if (!db->decoded) return -8;
        if (snappy_decompress(data, db->comp_size, db->decoded, size)) return -9;
        db->data = data = db->decoded;
    }
    db->offsets = malloc((db->n_entries + 1) * sizeof(uint32_t));
    if (!db->offsets) return -10;
    size_t pos = 0;
    db->offsets[0] = 0;
    for (uint32_t e = 0; e < db->n_entries; e++) {
        if (pos + 4 > size) return -11;
        uint32_t len = rd_u32(data + pos);
        pos += 4;
        if (len > size - pos) return -12;
        pos += len;
        db->offsets[e + 1] = (uint32_t)pos;
    }
    return pos == size ? 0 : -12;
}

/* A large dictionary must not block the header scan or unrelated PLAIN pages. */
static int ensure_dictionary(DictBuf *db) {
    pthread_mutex_lock(db->lock);
    if (!db->offsets && !db->rc) db->rc = decode_dictionary(db);
    int rc = db->rc;
    pthread_mutex_unlock(db->lock);
    return rc;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O2")))
#endif
static void *shard_worker(void *arg) {
    ShardJob *j = (ShardJob *)arg;
    uint32_t total_rows = 0;
    uint64_t est_data = 0;
    uint32_t max_page_vals = 0, max_indices = 0;
    for (uint32_t pi = j->p0; pi < j->p1; pi++) {
        const PageDesc *pd = &j->pages[pi];
        if (pd->num_values > UINT32_MAX - total_rows) { j->rc = -28; return NULL; }
        total_rows += pd->num_values;
        est_data += pd->uncomp_size;
        if (pd->num_values > max_page_vals) max_page_vals = pd->num_values;
        if (pd->dict && pd->num_values > max_indices) max_indices = pd->num_values;
    }

    size_t off_elem = j->is_large ? sizeof(int64_t) : sizeof(int32_t);
    uint64_t off_bytes = ((uint64_t)total_rows + 1) * off_elem;
    void *offsets = malloc((size_t)off_bytes);
    uint64_t data_cap = est_data ? est_data : 1;
    uint8_t *data = alloc_large_buffer((size_t)data_cap);
    uint8_t *def_flags = malloc(max_page_vals);
    uint32_t *idx_buf = max_indices ? malloc((size_t)max_indices * sizeof(uint32_t)) : NULL;
    if (!offsets || !data || !def_flags || (max_indices && !idx_buf)) {
        free(offsets); free(data); free(def_flags); free(idx_buf);
        j->rc = -10;
        return NULL;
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
        /* In V2 the levels sit outside the compressed stream. V1 compresses them with the values. */
        size_t prefix = pd->def_byte_len;
        if (prefix > pd->comp_size || prefix > pd->uncomp_size) { j->rc = -14; goto fail; }
        const uint8_t *val_ptr = pd->data + prefix;
        size_t val_len = pd->uncomp_size - prefix;
        const uint8_t *def_ptr = pd->data;
        size_t def_len = prefix;
        if (ensure_cap(&data, &data_cap, data_cur + val_len)) { j->rc = -18; goto fail; }
        if (pd->compression && pd->is_compressed) {
            if (snappy_decompress(val_ptr, pd->comp_size - prefix, data + data_cur, val_len)) {
                j->rc = -11;
                goto fail;
            }
            val_ptr = data + data_cur;
        }
        if (pd->page_type == 0 && pd->max_def_level) {
            if (val_len < 4) { j->rc = -12; goto fail; }
            def_len = rd_u32(val_ptr);
            if (def_len > val_len - 4) { j->rc = -13; goto fail; }
            def_ptr = val_ptr + 4;
            val_ptr += 4 + def_len;
            val_len -= 4 + def_len;
        }

        int all_valid = 1;
        uint32_t non_null = pd->num_values;
        if (pd->max_def_level == 1) {
            int drc = decode_def_levels_bit1(def_ptr, def_len, pd->num_values, def_flags, &non_null);
            if (drc < 0) { j->rc = -16; goto fail; }
            all_valid = drc;
        }
        if (pd->page_type == 3 && pd->num_values - non_null != (uint32_t)pd->num_nulls) {
            j->rc = -16;
            goto fail;
        }

        if (!all_valid && valid == NULL) {
            valid_bytes = ((uint64_t)total_rows + 7u) >> 3;
            valid = (uint8_t *)malloc((size_t)valid_bytes);
            if (!valid) { j->rc = -17; goto fail; }
            memset(valid, 0xFF, (size_t)valid_bytes);
        }

        DictBuf *db = pd->dict;
        if (db) {
            if (ensure_dictionary(db)) { j->rc = -21; goto fail; }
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
                extra_bytes += db->offsets[idx + 1] - db->offsets[idx] - 4;
            }
            if (ensure_cap(&data, &data_cap, data_cur + extra_bytes) != 0) { j->rc = -25; goto fail; }
        }
        size_t vp = 0;
        uint32_t ii = 0;
        for (uint32_t k = 0; k < pd->num_values; k++) {
            if (!all_valid && !def_flags[k]) {
                valid[row_cur >> 3] &= (uint8_t)~(1u << (row_cur & 7u));
                null_cnt++;
            } else if (db) {
                uint32_t idx = idx_buf[ii++];
                uint32_t start = db->offsets[idx] + 4;
                uint32_t len = db->offsets[idx + 1] - start;
                memcpy(data + data_cur, db->data + start, len);
                data_cur += len;
            } else {
                /* Strip PLAIN length prefixes in place, stopping short of the next unread length. */
                if (vp + 4 > val_len) { j->rc = -19; goto fail; }
                uint32_t len = rd_u32(val_ptr + vp);
                vp += 4;
                if (len > val_len - vp) { j->rc = -20; goto fail; }
                memmove(data + data_cur, val_ptr + vp, len);
                data_cur += len;
                vp += len;
            }
            row_cur++;
            if (j->is_large) off64[row_cur] = (int64_t)data_cur;
            else off32[row_cur] = (int32_t)data_cur;
        }
        if (!db && vp != val_len) { j->rc = -20; goto fail; }
        if (!j->is_large && data_cur > 2147483647ULL) {
            j->rc = -27;
            goto fail;
        }
    }

    free(def_flags);
    free(idx_buf);
    j->n_rows = row_cur;
    j->null_count = null_cnt;
    j->offsets = offsets;
    j->offsets_bytes = off_bytes;
    j->data = data;
    j->data_bytes = data_cur;
    j->valid = valid;
    j->valid_bytes = valid_bytes;
    j->rc = 0;
    return NULL;

fail:
    free(offsets);
    free(data);
    free(valid);
    free(def_flags);
    free(idx_buf);
    return NULL;
}

static int init_dictionary(DictBuf *db) {
    pthread_mutex_t *lock = malloc(sizeof(*lock));
    if (!lock) return -1;
    if (pthread_mutex_init(lock, NULL)) { free(lock); return -1; }
    db->lock = lock;
    return 0;
}

static void release_dictionary(DictBuf *db) {
    if (db->lock) pthread_mutex_destroy(db->lock);
    free(db->lock);
    free(db->offsets);
    free(db->decoded);
}

typedef struct {
    uint8_t *jobs;
    size_t stride;
    void *(*worker)(void *);
    uint32_t count;
    _Atomic uint32_t next;
} Batch;

static void *run_batch(void *arg) {
    Batch *b = arg;
    for (;;) {
        uint32_t i = atomic_fetch_add_explicit(&b->next, 1, memory_order_relaxed);
        if (i >= b->count) return NULL;
        b->worker(b->jobs + i * b->stride);
    }
}

static int run_jobs(void *jobs, size_t stride, void *(*worker)(void *), uint32_t count, uint32_t threads) {
    if (count == 1) {
        worker(jobs);
        return 0;
    }
    Batch batch = {(uint8_t *)jobs, stride, worker, count, 0};
    pthread_t tids[64];
    if (threads > count) threads = count;
    uint32_t started = 1;
    for (; started < threads; started++) {
        if (pthread_create(&tids[started], NULL, run_batch, &batch) != 0) break;
    }
    run_batch(&batch);
    for (uint32_t i = 1; i < started; i++) pthread_join(tids[i], NULL);
    return started == threads ? 0 : -18;
}

typedef struct {
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t num_nulls;
    int32_t num_rows;
    int32_t encoding;
    int32_t def_encoding;
    int32_t def_byte_len;
    int32_t rep_byte_len;
    int is_compressed;
} ParsedHeader;

/* V1, dictionary and V2 headers all use the same compact struct framing. */
static int read_page_fields(Cursor *c, ParsedHeader *out, int parent) {
    Field f = {0};
    int fid;
    while ((fid = next_field(c, &f)) > 0) {
        int64_t value;
        if (f.type == 5) {
            if (number(c, f, 5, &value)) return -1;
            if (!parent) {
                if (fid == 1) out->page_type = (int32_t)value;
                if (fid == 2) out->uncomp_size = (int32_t)value;
                if (fid == 3) out->comp_size = (int32_t)value;
            } else {
                if (fid == 1) out->num_values = (int32_t)value;
                if (fid == (parent == 8 ? 4 : 2)) out->encoding = (int32_t)value;
                if (parent == 5 && fid == 3) out->def_encoding = (int32_t)value;
                if (parent == 8 && fid == 2) out->num_nulls = (int32_t)value;
                if (parent == 8 && fid == 3) out->num_rows = (int32_t)value;
                if (parent == 8 && fid == 5) out->def_byte_len = (int32_t)value;
                if (parent == 8 && fid == 6) out->rep_byte_len = (int32_t)value;
            }
        } else if (!parent && f.type == 12 && (fid == 5 || fid == 7 || fid == 8)) {
            if (out->page_type != fid - 5 || read_page_fields(c, out, fid)) return -1;
        } else if (parent == 8 && fid == 7 && (f.type == 1 || f.type == 2)) {
            out->is_compressed = f.type == 1;
        } else if (skip_field(c, f)) return -1;
    }
    return fid;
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

static void *scan_group(void *arg) {
    RowGroup *g = *(RowGroup **)arg;
    if (!g->num_values) return NULL;
    Cursor c = {g->data, g->size, 0};
    uint64_t seen = 0, remaining = g->raw_size;
    uint32_t cap = 0;
    while (c.pos < c.len && seen < g->num_values) {
        size_t start = c.pos;
        ParsedHeader ph = {.page_type = -1, .comp_size = -1, .uncomp_size = -1, .num_values = -1,
                           .num_nulls = -1, .num_rows = -1, .def_byte_len = -1, .rep_byte_len = -1,
                           .encoding = -1, .is_compressed = 1};
        if (read_page_fields(&c, &ph, 0)) { g->rc = -5; return NULL; }
        if (ph.comp_size < 0 || ph.uncomp_size < 0 || (size_t)ph.comp_size > c.len - c.pos ||
            c.pos - start + ph.uncomp_size > remaining ||
            ((!g->compression || !ph.is_compressed) && ph.comp_size != ph.uncomp_size)) {
            g->rc = -6;
            return NULL;
        }
        remaining -= c.pos - start + ph.uncomp_size;
        if (ph.page_type == 2) {
            DictBuf *db = &g->dict;
            if (start || db->data || ph.num_values < 0 || ph.num_values > ph.uncomp_size / 4 ||
                (ph.encoding != 0 && ph.encoding != 2) || init_dictionary(db) != 0) {
                g->rc = -7;
                return NULL;
            }
            db->data = c.p + c.pos;
            db->compression = g->compression;
            db->comp_size = ph.comp_size;
            db->size = ph.uncomp_size;
            db->n_entries = ph.num_values;
        } else if (ph.page_type == 0 || ph.page_type == 3) {
            if (!seen && start != g->first_data) { g->rc = -12; return NULL; }
            if (ph.page_type == 0 && g->max_def_level == 1 && ph.def_encoding != 3) { g->rc = -13; return NULL; }
            if (ph.page_type == 3 && (ph.num_rows != ph.num_values || ph.num_nulls < 0 ||
                ph.num_nulls > ph.num_values || ph.rep_byte_len != 0 || ph.def_byte_len < 0 ||
                (!g->max_def_level && ph.def_byte_len))) { g->rc = -14; return NULL; }
            /* Accept PLAIN, or PLAIN_DICTIONARY and RLE_DICTIONARY with a preceding dictionary. */
            if (ph.encoding && ((ph.encoding != 2 && ph.encoding != 8) || !g->dict.data)) {
                g->rc = -15;
                return NULL;
            }
            if (ph.num_values <= 0 || (uint64_t)ph.num_values > g->num_values - seen) { g->rc = -17; return NULL; }
            if (g->n_pages == cap) {
                if (cap > UINT32_MAX / 2) { g->rc = -16; return NULL; }
                cap = cap ? cap * 2 : 8;
                PageDesc *pages = realloc(g->pages, cap * sizeof(PageDesc));
                if (!pages) { g->rc = -16; return NULL; }
                g->pages = pages;
            }
            g->pages[g->n_pages++] = (PageDesc){
                .data = c.p + c.pos, .dict = ph.encoding ? &g->dict : NULL,
                .comp_size = ph.comp_size, .uncomp_size = ph.uncomp_size, .num_values = ph.num_values,
                .def_byte_len = ph.page_type == 3 ? ph.def_byte_len : 0, .num_nulls = ph.num_nulls,
                .page_type = ph.page_type, .compression = g->compression,
                .is_compressed = ph.is_compressed, .max_def_level = g->max_def_level
            };
            seen += ph.num_values;
        } else { g->rc = -5; return NULL; }
        c.pos += ph.comp_size;
    }
    if (seen != g->num_values || c.pos != c.len || remaining) g->rc = -17;
    return NULL;
}

/* Concatenate pages within each projected field, never across field boundaries. */
static uint32_t plan_column(ShardJob *jobs, PageDesc *pages, uint32_t n_pages, uint32_t max_shards, int is_large) {
    uint32_t n_shards = max_shards < n_pages ? max_shards : n_pages;
    uint64_t rem_work = 0;
    for (uint32_t i = 0; i < n_pages; i++) rem_work += pages[i].uncomp_size;
    uint32_t p = 0;
    for (uint32_t s = 0; s < n_shards; s++) {
        uint32_t rem_s = n_shards - s;
        uint64_t target = rem_work / rem_s;
        uint32_t p0 = p;
        uint64_t acc = 0;
        do {
            acc += pages[p++].uncomp_size;
        } while (p < n_pages - (rem_s - 1) && (rem_s == 1 || acc < target));
        rem_work -= acc;
        jobs[s] = (ShardJob){.pages=pages, .p0=p0, .p1=p, .is_large=is_large};
    }
    return n_shards;
}

int read_parquet_columns(Footer *file, Projection *fields, uint32_t count, uint32_t threads,
                         uint32_t max_shards, ShardOut *out) {
    if (!count || count > file->ncols || !threads || threads > 64 || !max_shards ||
        max_shards > UINT32_MAX / count) return -1;
    uint32_t ngroups = file->nrg * count;
    RowGroup **groups = malloc(ngroups * sizeof(*groups));
    if (!groups) return -2;
    PageDesc *pages = NULL;
    ShardJob *jobs = NULL;
    int rc = -1;
    uint32_t n_pages = 0, n_jobs = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t index = fields[i].index;
        if (index >= file->ncols || !file->columns[index].supported) { free(groups); return -1; }
        for (uint32_t r = 0; r < file->nrg; r++) {
            groups[i * file->nrg + r] = &file->groups[index * file->nrg + r];
        }
    }

    if (run_jobs(groups, sizeof(*groups), scan_group, ngroups, threads)) goto cleanup;
    for (uint32_t r = 0; r < ngroups; r++) {
        RowGroup *g = groups[r];
        if (g->rc || !g->n_pages || g->n_pages > UINT32_MAX - n_pages) goto cleanup;
        n_pages += g->n_pages;
    }
    pages = malloc(n_pages * sizeof(PageDesc));
    jobs = calloc(max_shards * count, sizeof(ShardJob));
    if (!pages || !jobs) goto cleanup;
    uint32_t next = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t start = next;
        for (uint32_t r = 0; r < file->nrg; r++) {
            RowGroup *g = groups[i * file->nrg + r];
            memcpy(pages + next, g->pages, g->n_pages * sizeof(PageDesc));
            next += g->n_pages;
        }
        fields[i].count = plan_column(jobs + n_jobs, pages + start, next - start, max_shards, fields[i].large);
        n_jobs += fields[i].count;
    }
    if (run_jobs(jobs, sizeof(ShardJob), shard_worker, n_jobs, threads)) goto cleanup;
    for (uint32_t s = 0; s < n_jobs; s++) {
        if (jobs[s].rc) goto cleanup;
    }
    for (uint32_t s = 0; s < n_jobs; s++) {
        out[s] = (ShardOut){
            jobs[s].n_rows, jobs[s].null_count, (uintptr_t)jobs[s].offsets, jobs[s].offsets_bytes,
            (uintptr_t)jobs[s].data, jobs[s].data_bytes, (uintptr_t)jobs[s].valid, jobs[s].valid_bytes
        };
    }
    rc = 0;
cleanup:
    if (rc) {
        for (uint32_t s = 0; s < n_jobs; s++) {
            free(jobs[s].offsets);
            free(jobs[s].data);
            free(jobs[s].valid);
        }
    }
    for (uint32_t r = 0; r < ngroups; r++) {
        release_dictionary(&groups[r]->dict);
        free(groups[r]->pages);
    }
    free(jobs);
    free(pages);
    free(groups);
    return rc;
}
#endif
"""
)


class _Slice(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("length", ctypes.c_size_t)]

    def __bytes__(self) -> bytes:
        return ctypes.string_at(self.data, self.length)


class _Metadata(ctypes.Structure):
    _fields_ = [("key", _Slice), ("value", _Slice)]


class _Column(ctypes.Structure):
    _fields_ = [
        ("name", _Slice),
        ("physical", ctypes.c_int),
        ("nullable", ctypes.c_int),
        ("supported", ctypes.c_int),
        ("size", ctypes.c_uint64),
    ]


class _Footer(ctypes.Structure):
    _fields_ = [
        ("mapping", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("columns", ctypes.POINTER(_Column)),
        ("metadata", ctypes.POINTER(_Metadata)),
        ("groups", ctypes.c_void_p),
        ("ncols", ctypes.c_uint32),
        ("nmeta", ctypes.c_uint32),
        ("nrg", ctypes.c_uint32),
    ]


class _Projection(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("large", ctypes.c_uint32), ("count", ctypes.c_uint32)]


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
    lib.open_parquet.restype = ctypes.c_int
    lib.open_parquet.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(_Footer)]
    lib.close_parquet.restype = None
    lib.close_parquet.argtypes = [ctypes.POINTER(_Footer)]
    lib.read_parquet_columns.restype = ctypes.c_int
    lib.read_parquet_columns.argtypes = [
        ctypes.POINTER(_Footer),
        ctypes.POINTER(_Projection),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_ShardOutStruct),
    ]


def start_native_parquet_compile() -> None:
    """Start background compilation of the independent Parquet units."""
    if has_c_compiler():
        start_background_compile(_UNIT_NAME, _C_SOURCE, parts=_PARTS)


@dataclass(slots=True)
class ParquetTextChunk:
    """One contiguous decoded page range with Arrow-compatible UTF-8 buffers."""

    n_docs: int
    null_count: int
    valid: OwnedCBuffer | None
    offsets: OwnedCBuffer
    data: OwnedCBuffer
    is_large: bool

    def as_arrow_array(self) -> pa.Array:
        """Wrap the owned buffers without copying, including the optional validity bitmap."""
        return pa.Array.from_buffers(
            pa.large_string() if self.is_large else pa.string(),
            self.n_docs,
            [
                self.valid.as_arrow_buffer() if self.valid is not None else None,
                self.offsets.as_arrow_buffer(),
                self.data.as_arrow_buffer(),
            ],
            null_count=self.null_count,
        )


def _project_schema(
    footer: _Footer,
    columns: Sequence[str] | None,
    exclude_columns: Collection[str],
    parquet_file: pq.ParquetFile | None,
) -> tuple[pa.Schema, list[int]] | None:
    """Respect Arrow offset widths and field metadata without constructing a Parquet reader."""
    names = [bytes(footer.columns[i].name).decode("utf-8") for i in range(footer.ncols)]
    indexes = {name: i for i, name in enumerate(names)}
    if len(indexes) != len(names) or indexes.keys() & set(exclude_columns):
        return None
    selected = names if columns is None else list(dict.fromkeys(columns))
    if not selected or any(name not in indexes for name in selected):
        return None
    ids = [indexes[name] for name in selected]
    if any(not footer.columns[i].supported for i in ids):
        return None

    metadata = {bytes(footer.metadata[i].key): bytes(footer.metadata[i].value) for i in range(footer.nmeta)}
    if len(metadata) != footer.nmeta:
        return None
    encoded = metadata.pop(b"ARROW:schema", None)
    schema = pa.ipc.read_schema(pa.BufferReader(base64.b64decode(encoded, validate=True))) if encoded else None
    if schema is not None and (names != schema.names or (schema.metadata or {}) != metadata):
        return None
    hf_meta = metadata.get(b"huggingface", b"")
    if b'"Image"' in hf_meta or b'"Audio"' in hf_meta:
        if columns is None:
            return None
        try:
            features = (json.loads(hf_meta).get("info") or {}).get("features") or {}
        except ValueError:
            return None
        for name in selected:
            feat = features.get(name)
            if (
                not isinstance(feat, dict)
                or feat.get("_type") != "Value"
                or feat.get("dtype") not in ("string", "large_string")
            ):
                return None

    fields = []
    for i in ids:
        nullable = bool(footer.columns[i].nullable)
        field = schema.field(i) if schema is not None else pa.field(names[i], pa.string(), nullable)
        if field.nullable != nullable or not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
            return None
        fields.append(field)
    projected = pa.schema(fields, metadata=metadata or None)
    if parquet_file is not None:
        supplied = parquet_file.schema_arrow
        if supplied.names != names or not pa.schema(
            [supplied.field(i) for i in ids], metadata=supplied.metadata
        ).equals(projected, check_metadata=True):
            return None
    return projected, ids


def _read_columns(
    path: str,
    num_threads: int,
    columns: Sequence[str] | None,
    exclude_columns: Collection[str],
    parquet_file: pq.ParquetFile | None,
) -> tuple[pa.Schema, list[list[ParquetTextChunk]]] | None:
    """Map once, parse the footer and decode all selected page ranges in a single worker pool."""
    if num_threads < 1 or not has_c_compiler():
        return None
    lib = ensure_compiled_lib(_UNIT_NAME, _C_SOURCE, _bind_signatures, parts=_PARTS)
    footer = _Footer()
    try:
        with open(path, "rb") as handle:
            fd = handle.fileno()
            if lib.open_parquet(fd, os.fstat(fd).st_size, ctypes.byref(footer)):
                return None
        try:
            projection = _project_schema(footer, columns, exclude_columns, parquet_file)
        except (ValueError, pa.ArrowException, OSError):
            return None
        if projection is None:
            return None
        schema, ids = projection
        fields = (_Projection * len(ids))()
        for item, field, index in zip(fields, schema, ids, strict=True):
            item.index = index
            item.large = int(pa.types.is_large_string(field.type))
        total = sum(footer.columns[i].size for i in ids)
        threads = min(num_threads, 64) if total >= _MIN_NATIVE_BYTES else 1
        capacity = threads * _SHARDS_PER_WORKER
        shards = (_ShardOutStruct * (len(ids) * capacity))()
        if lib.read_parquet_columns(ctypes.byref(footer), fields, len(ids), threads, capacity, shards):
            return None
    finally:
        lib.close_parquet(ctypes.byref(footer))

    decoded = []
    start = 0
    for item in fields:
        chunks = [
            ParquetTextChunk(
                sh.n_rows,
                sh.null_count,
                OwnedCBuffer(sh.valid_ptr, sh.valid_bytes, lib.native_free) if sh.valid_ptr else None,
                OwnedCBuffer(sh.offsets_ptr, sh.offsets_bytes, lib.native_free),
                OwnedCBuffer(sh.data_ptr, sh.data_bytes, lib.native_free),
                bool(item.large),
            )
            for sh in shards[start : start + item.count]
        ]
        decoded.append(chunks)
        start += item.count
    return schema, decoded


def read_local_parquet_text_fast(
    path: str,
    num_threads: int,
    *,
    column: str,
    parquet_file: pq.ParquetFile | None = None,
    exclude_columns: Collection[str] = (),
) -> list[ParquetTextChunk] | None:
    """Borrow a projected flat UTF-8 column, or return ``None`` for the full loader."""
    result = _read_columns(path, num_threads, [column], exclude_columns, parquet_file)
    return None if result is None else result[1][0]


def read_local_parquet_table_fast(
    path: str,
    num_threads: int,
    *,
    columns: Sequence[str] | None = None,
    parquet_file: pq.ParquetFile | None = None,
    exclude_columns: Collection[str] = (),
) -> pa.Table | None:
    """Read flat string columns together. Return ``None`` for an unsupported layout."""
    result = _read_columns(path, num_threads, columns, exclude_columns, parquet_file)
    if result is None:
        return None
    schema, decoded = result
    arrays = [pa.chunked_array([chunk.as_arrow_array() for chunk in chunks]) for chunks in decoded]
    return pa.Table.from_arrays(arrays, schema=schema)
