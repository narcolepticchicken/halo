"""Parallel Parquet BYTE_ARRAY pages with Arrow codecs and a C11 compact-Thrift and level decoder."""

from __future__ import annotations

import ctypes
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from typing import NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.preprocessed._native_c_runtime import ensure_compiled_lib, has_c_compiler

_UNIT_NAME = "parquet_native"
_COMPILE_LEVEL = "-O1"
_MIN_NATIVE_BYTES = 8 * 1024 * 1024

PARQUET_SOURCE = r"""
#include <stdint.h>
#include <string.h>

typedef struct {
    const uint8_t *p, *end;
} PqInput;

static int pq_varint(PqInput *in, uint64_t *value) {
    *value = 0;
    for (int shift = 0; shift <= 63 && in->p < in->end; shift += 7) {
        uint8_t b = *in->p++;
        if (shift == 63 && b > 1) return -1;
        *value |= (uint64_t)(b & 127) << shift;
        if (!(b & 128)) return 0;
    }
    return -1;
}

/* A compact-Thrift PageHeader contains integers, booleans, nested structs and
   binary statistics. Leave unfamiliar extensions to the general reader. */
static int pq_fields(PqInput *in, int depth, int32_t *fields) {
    if (depth > 16) return -1;
    int id = 0;
    while (in->p < in->end) {
        uint8_t tag = *in->p++;
        if (!tag) return 0;
        uint64_t x;
        if (tag >> 4) id += tag >> 4;
        else {
            if (pq_varint(in, &x) || x > 65534 || (x & 1)) return -1;
            id = (int)(x >> 1);
        }
        if (id < 1 || id > 32767) return -1;
        int type = tag & 15;
        if (type == 12) {
            int32_t *sub = NULL;
            if (!depth && (id == 5 || id == 7 || id == 8)) {
                if (fields[3] != -1) return -1;
                fields[3] = id;
                sub = fields + 4;
            }
            if (pq_fields(in, depth + 1, sub)) return -1;
        } else if (type == 8) {
            if (pq_varint(in, &x) || x > (size_t)(in->end - in->p)) return -1;
            in->p += x;
        } else if (type >= 4 && type <= 6) {
            if (pq_varint(in, &x)) return -1;
            if (fields && type == 5 && id <= (depth ? 7 : 3)) {
                if (x > UINT32_MAX) return -1;
                fields[id - 1] = (int32_t)(x >> 1) ^ -(int32_t)(x & 1);
            }
        } else if (type == 1 || type == 2) {
            if (fields && depth && id == 7) fields[6] = type == 1;
        } else return -1;
    }
    return -1;
}

/* Three root fields, the nested header's field id, then its first seven fields. */
size_t pq_header(const uint8_t *p, size_t len, int32_t *fields) {
    PqInput in = {p, p + len};
    memset(fields, 0xff, 11 * sizeof(int32_t));
    return pq_fields(&in, 0, fields) ? 0 : (size_t)(in.p - p);
}

static int pq_rle(PqInput in, unsigned width, size_t count, uint32_t *out) {
    if (width > 32) return -1;
    uint64_t mask = ((uint64_t)1 << width) - 1;
    while (count) {
        uint64_t header;
        if (pq_varint(&in, &header) || header < 2 || header > UINT32_MAX) return -1;
        size_t run = header >> 1;
        if (header & 1) {
            /* Only the last group of eight may have padding. */
            if (run > (count + 7) / 8 || run * width > (size_t)(in.end - in.p)) return -1;
            size_t n = run * 8 < count ? run * 8 : count;
            const uint8_t *stop = in.p + run * width;
            uint64_t bits = 0;
            unsigned available = 0;
            for (size_t i = 0; i < n; i++) {
                while (available < width) {
                    bits |= (uint64_t)*in.p++ << available;
                    available += 8;
                }
                *out++ = (uint32_t)(bits & mask);
                bits >>= width;
                available -= width;
            }
            in.p = stop;
            count -= n;
        } else {
            unsigned bytes = (width + 7) / 8;
            if (run > count || bytes > (size_t)(in.end - in.p)) return -1;
            uint32_t value = 0;
            memcpy(&value, in.p, bytes);
            in.p += bytes;
            if (value > mask) return -1;
            for (size_t i = 0; i < run; i++) *out++ = value;
            count -= run;
        }
    }
    return in.p == in.end ? 0 : -1;
}

int pq_values(const uint8_t *p, size_t size, const uint8_t *defs, size_t def_size,
              size_t count, uint8_t *valid, uint32_t *out, uint8_t *dst, int stride) {
    const uint8_t *end = p + size;
    size_t used = count;
    if (valid) {
        if (!defs) {
            if (size < 4) return -1;
            uint32_t n;
            memcpy(&n, p, 4);
            if (n > size - 4) return -1;
            defs = p + 4;
            def_size = n;
            p = defs + n;
        }
        /* The offsets array doubles as temporary storage for definition levels. */
        if (pq_rle((PqInput){defs, defs + def_size}, 1, count, out)) return -1;
        memset(valid, 0, (count + 7) / 8);
        for (size_t i = 0; i < count; i++) {
            if (out[i]) valid[i >> 3] |= 1u << (i & 7);
            else used--;
        }
    }
    if (!stride) {
        if (p == end) return used ? -1 : (int)count;
        unsigned width = *p++;
        if (pq_rle((PqInput){p, end}, width, used, out)) return -1;
        size_t next = used;
        if (used != count) {
            for (size_t i = count; i-- > 0;)
                out[i] = valid[i >> 3] & (1u << (i & 7)) ? out[--next] : 0;
        }
    } else {
        /* Only a decompressor's private output can alias dst. Removing length
           prefixes always moves bytes toward the front of that buffer. */
        size_t pos = 0;
        for (size_t i = 0; i <= count; i++) {
            if (stride == 8) ((uint64_t *)out)[i] = pos;
            else out[i] = (uint32_t)pos;
            if (i == count) break;
            if (used != count && !(valid[i >> 3] & (1u << (i & 7)))) continue;
            if (end - p < 4) return -1;
            uint32_t n;
            memcpy(&n, p, 4);
            p += 4;
            if (n > (size_t)(end - p)) return -1;
            memmove(dst + pos, p, n);
            p += n;
            pos += n;
        }
        if (p != end) return -1;
    }
    return (int)(count - used);
}
"""

_parquet_loader: ContextVar[Callable[[], ctypes.CDLL] | None] = ContextVar("parquet_loader", default=None)
_codecs = threading.local()


class _Page(NamedTuple):
    body: pa.Buffer
    codec: str
    size: int
    count: int
    encoding: int
    definition_bytes: int
    nulls: int
    dictionary: bool


class _InvalidPage(Exception):
    """A page outside the supported flat BYTE_ARRAY layout."""


def bind_parquet_signatures(lib: ctypes.CDLL) -> None:
    """Bind the same page decoder in standalone reads and in the text bake's combined library."""
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    lib.pq_header.restype = size
    lib.pq_header.argtypes = [ptr, size, ptr]
    lib.pq_values.restype = ctypes.c_int
    lib.pq_values.argtypes = [ptr, size, ptr, size, size, ptr, ptr, ptr, ctypes.c_int]


def set_parquet_loader(loader: Callable[[], ctypes.CDLL] | None) -> None:
    """Share the text bake's pending compiler with its input reader until the bake scope exits."""
    _parquet_loader.set(loader)


def _load_parquet_lib() -> ctypes.CDLL:
    loader = _parquet_loader.get()
    if loader is not None:
        return loader()
    return ensure_compiled_lib(_UNIT_NAME, PARQUET_SOURCE, bind_parquet_signatures, opt_level=_COMPILE_LEVEL)


def _pages(lib: ctypes.CDLL, file: pa.Buffer, chunk: pq.ColumnChunkMetaData, nullable: bool) -> Iterator[_Page]:
    pos = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
    if pos is None or pos < 0 or chunk.total_compressed_size < 0:
        raise _InvalidPage
    end = pos + chunk.total_compressed_size
    if end > file.size:
        raise _InvalidPage
    header = (ctypes.c_int32 * 11)()
    remaining = chunk.num_values
    while pos < end:
        length = lib.pq_header(file.address + pos, end - pos, header)
        kind, size, stored, section, count, *rest = header
        pos += length
        if not length or not 0 <= size <= chunk.total_uncompressed_size or not 0 <= stored <= end - pos:
            raise _InvalidPage
        body = file.slice(pos, stored)
        pos += stored
        if kind == 1:  # INDEX_PAGE has no rows.
            continue
        if (kind, section) not in ((0, 5), (2, 7), (3, 8)) or count < 0:
            raise _InvalidPage
        codec = chunk.compression
        nulls = -1
        if kind == 3:
            nulls, rows, encoding, defs, reps, compressed = rest
            if not 0 <= nulls <= count or rows != count or reps or defs < 0 or defs > min(size, stored):
                raise _InvalidPage
            if bool(defs) != nullable or compressed not in (-1, 0, 1):
                raise _InvalidPage
            if not compressed:
                codec = "UNCOMPRESSED"
        else:
            encoding = rest[0]
            defs = -1 if kind == 0 and nullable else 0
            if defs and rest[1] != 3:  # RLE definition levels
                raise _InvalidPage
        if encoding not in (0, 2, 8):
            raise _InvalidPage
        if kind == 2:
            if count > size // 4 or encoding == 8:
                raise _InvalidPage
            encoding = 0  # Both PLAIN and legacy PLAIN_DICTIONARY store length-prefixed entries.
        else:
            if count > remaining:
                raise _InvalidPage
            remaining -= count
        yield _Page(body, codec, size, count, encoding, defs, nulls, kind == 2)
    if remaining:
        raise _InvalidPage


def _decompress(codec: str, payload: pa.Buffer, size: int) -> pa.Buffer:
    if codec == "UNCOMPRESSED":
        if payload.size != size:
            raise _InvalidPage
        return payload
    if codec == "ZSTD":
        # Codec.decompress trusts the requested length. The stream reports
        # the actual length, including a short frame or an extra byte.
        with pa.CompressedInputStream(pa.BufferReader(payload), "zstd") as stream:
            decoded = stream.read_buffer(size + 1)
        if decoded.size != size:
            raise _InvalidPage
        return decoded
    if codec == "SNAPPY":
        # Raw Snappy declares its own output length. Validate it before Arrow allocates the destination.
        expected = 0
        for i, byte in enumerate(memoryview(payload).cast("B")[:5]):
            expected |= (byte & 127) << (7 * i)
            if byte < 128:
                break
        else:
            raise _InvalidPage
        if expected != size or size > payload.size * 64:
            raise _InvalidPage
    decoder = getattr(_codecs, codec, None)
    if decoder is None:
        decoder = pa.Codec(codec.lower())
        setattr(_codecs, codec, decoder)
    return decoder.decompress(payload, size)


def _decode_page(lib: ctypes.CDLL, page: _Page, dtype: pa.DataType, dictionary: Future | None) -> pa.Array:
    prefix = max(0, page.definition_bytes)
    body = _decompress(page.codec, page.body.slice(prefix), page.size - prefix)
    width = 8 if pa.types.is_large_string(dtype) or pa.types.is_large_binary(dtype) else 4
    valid = pa.allocate_buffer((page.count + 7) // 8) if page.definition_bytes else None
    if page.encoding:
        width = 0
        values = None
        offsets = pa.allocate_buffer(4 * page.count)
    else:
        values = body if page.codec != "UNCOMPRESSED" and body.is_mutable else pa.allocate_buffer(body.size)
        offsets = pa.allocate_buffer(width * (page.count + 1))
    nulls = lib.pq_values(
        body.address,
        body.size,
        page.body.address if prefix else None,
        prefix,
        page.count,
        valid.address if valid is not None else None,
        offsets.address,
        values.address if values is not None else None,
        width,
    )
    if nulls < 0 or page.nulls not in (-1, nulls):
        raise _InvalidPage
    bitmap = valid if nulls else None
    if values is None:
        if dictionary is None:
            raise _InvalidPage
        indices = pa.Array.from_buffers(pa.uint32(), page.count, [bitmap, offsets], null_count=nulls)
        return dictionary.result().take(indices)
    # Do not export the space left by the removed length prefixes.
    end = memoryview(offsets).cast("q" if width == 8 else "i")[-1]
    return pa.Array.from_buffers(dtype, page.count, [bitmap, offsets, values.slice(0, end)], null_count=nulls)


def _read_mapped_parquet(file_buf: pa.Buffer, num_threads: int, columns: tuple[str, ...] | None) -> pa.Table | None:
    pf = pq.ParquetFile(pa.BufferReader(file_buf))
    md = pf.metadata
    schema = pf.schema_arrow
    if not md.num_rows or len(schema) != len(pf.schema):
        return None
    names = list(dict.fromkeys(columns)) if columns is not None else schema.names
    selected = [schema.get_field_index(name) for name in names]
    if -1 in selected:
        return None

    native: dict[int, list[pq.ColumnChunkMetaData]] = {}
    for i in selected:
        field, column = schema.field(i), pf.schema.column(i)
        if field.type not in (pa.string(), pa.large_string(), pa.binary(), pa.large_binary()):
            continue
        if column.physical_type != "BYTE_ARRAY" or column.max_repetition_level or column.max_definition_level > 1:
            continue
        chunks = [md.row_group(r).column(i) for r in range(md.num_row_groups)]
        if sum(c.total_compressed_size for c in chunks) < _MIN_NATIVE_BYTES:
            continue
        if all(
            c.compression == "UNCOMPRESSED"
            or (c.compression in ("SNAPPY", "ZSTD") and pa.Codec.is_available(c.compression.lower()))
            for c in chunks
        ):
            native[i] = chunks
    if not native:
        return None

    others = [schema.field(i).name for i in selected if i not in native]
    workers = min(num_threads, 64)
    pending: deque[tuple[int | None, Future]] = deque()
    arrays: dict[int, list[pa.Array]] = {i: [] for i in native}

    def collect() -> None:
        column, result = pending.popleft()
        array = result.result()
        if column is not None:
            arrays[column].append(array)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        other = pool.submit(pf.read, columns=others, use_threads=False) if others else None
        lib = _load_parquet_lib()
        try:
            for i, chunks in native.items():
                nullable = bool(pf.schema.column(i).max_definition_level)
                dtype = schema.field(i).type
                for group, chunk in enumerate(chunks):
                    if chunk.num_values != md.row_group(group).num_rows:
                        raise _InvalidPage
                    dictionary = None
                    for page in _pages(lib, file_buf, chunk, nullable):
                        if page.dictionary:
                            if dictionary is not None:
                                raise _InvalidPage
                            dictionary = pool.submit(_decode_page, lib, page, dtype, None)
                            pending.append((None, dictionary))
                        else:
                            pending.append((i, pool.submit(_decode_page, lib, page, dtype, dictionary)))
                        if len(pending) >= workers * 2:
                            collect()
            while pending:
                collect()
        except (_InvalidPage, pa.ArrowInvalid, pa.ArrowIndexError, pa.ArrowCapacityError, OSError):
            return None
    other_table = other.result() if other else None
    out = [
        pa.chunked_array(arrays[i], type=schema.field(i).type)
        if i in native
        else other_table.column(schema.field(i).name)
        for i in selected
    ]
    return pa.Table.from_arrays(out, schema=pa.schema([schema.field(i) for i in selected], metadata=schema.metadata))


def read_local_parquet_table_fast(
    path: str, num_threads: int, *, columns: tuple[str, ...] | None = None
) -> pa.Table | None:
    """Decode eligible string and binary columns in parallel, returning None for PyArrow's general reader."""
    if not has_c_compiler() or num_threads <= 1:
        return None

    # Keep one mapping alive through the last worker, faulting only the selected pages.
    with pa.memory_map(path, "r") as source:
        return _read_mapped_parquet(source.read_buffer(), num_threads, columns)
