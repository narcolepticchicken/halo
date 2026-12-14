"""Read-only tokenizer mappings and header decoding for the native ByteLevel BPE builder."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np

# Keep the file descriptor and mapping length local to the reader. All offsets used by the
# table builder are checked against the fstat length of that same descriptor.
C_TOKENIZER_MAP = r"""
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

void *map_tokenizer(const char *path, size_t *len) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    void *p = MAP_FAILED;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 && st.st_size <= INT32_MAX) {
        *len = (size_t)st.st_size;
        p = mmap(NULL, *len, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);
    return p == MAP_FAILED ? NULL : p;
}

void release_tokenizer(void *p, size_t len) { munmap(p, len); }
"""

# Only consume the ordinary tokenizer serialization. Escaped token contents, complex
# added-token rules and custom post-processors go through the full JSON/spec validator.
C_TOKENIZER_HEADER = r"""
typedef struct { const uint8_t *s; size_t p, end; } Cursor;
typedef struct { const uint8_t *s; size_t len; } Slice;

static int take(Cursor *c, uint8_t ch) {
    skip_ws(c->s, &c->p, c->end);
    if (c->p == c->end || c->s[c->p] != ch) return 0;
    c->p++;
    return 1;
}

static int equal(Slice v, const char *word) {
    return v.len == strlen(word) && !memcmp(v.s, word, v.len);
}

static int string_value(Cursor *c, Slice *out) {
    if (!take(c, '"')) return 0;
    size_t start = c->p;
    while (c->p < c->end) {
        uint8_t ch = c->s[c->p++];
        if (ch == '"') {
            *out = (Slice){ c->s + start, c->p - 1 - start };
            return 1;
        }
        if (ch < 32 || ch == '\\') return 0;
    }
    return 0;
}

static int value(Cursor *c, Slice *out) {
    skip_ws(c->s, &c->p, c->end);
    size_t start = c->p;
    int depth = 0, quoted = 0;
    while (c->p < c->end) {
        uint8_t x = c->s[c->p];
        if (quoted) {
            if (x == '\\') { if (++c->p == c->end) return 0; }
            else if (x == '"') quoted = 0;
        } else if (x == '"') quoted = 1;
        else if (x == '[' || x == '{') depth++;
        else if (x == ']' || x == '}') { if (!depth) break; depth--; }
        else if (!depth && (x == ',' || x <= 32)) break;
        c->p++;
    }
    *out = (Slice){ c->s + start, c->p - start };
    return !quoted && !depth && out->len > 0;
}

// The large model arrays have already been scanned for their top-level separators.
// Never visit their contents a second time while reading the configuration.
static int fields(Cursor *c, const char **keys, Slice *values, int n,
                  const JsonSplitPlan *vocab, const JsonSplitPlan *merges) {
    if (!take(c, '{')) return 0;
    if (take(c, '}')) return 1;
    do {
        Slice key, val;
        if (!string_value(c, &key) || !take(c, ':')) return 0;
        skip_ws(c->s, &c->p, c->end);
        if (vocab && equal(key, "model")) {
            if (!take(c, '{')) return 0;
            c->p--;
            val = (Slice){c->s+c->p, 1};
            for (int i=0; i<n; ++i) if (equal(key, keys[i])) values[i] = val;
            return 1;
        }
        if (vocab && c->p == vocab->start) { c->p = vocab->end; continue; }
        if (merges && c->p == merges->start) { c->p = merges->end; continue; }
        if (!value(c, &val)) return 0;
        for (int i=0; i<n; ++i) if (equal(key, keys[i])) {
            if (values[i].s) return 0;
            values[i] = val;
            break;
        }
    } while (take(c, ','));
    return take(c, '}');
}

static int object(Slice obj, const char **keys, Slice *v, int n) {
    Cursor c = {obj.s, 0, obj.len};
    return fields(&c, keys, v, n, NULL, NULL) && c.p == c.end;
}

static int bytelevel(Slice v) {
    const char *keys[] = {"type"};
    Slice type = {0};
    return equal(v, "null") || (object(v, keys, &type, 1) && equal(type, "\"ByteLevel\""));
}

static int pretokenizer(Slice pre, const char **patterns, int count) {
    const char *keys[] = {"type","pretokenizers","behavior","invert","pattern","Regex","add_prefix_space","use_regex"};
    Slice seq[2] = {0}, first, second, split[5] = {0}, bytes[8] = {0}, regex = {0};
    if (!object(pre, keys, seq, 2) || !equal(seq[0], "\"Sequence\"")) return 0;
    Cursor c = {seq[1].s, 0, seq[1].len};
    if (!take(&c,'[') || !value(&c,&first) || !take(&c,',') || !value(&c,&second) ||
        !take(&c,']') || c.p != c.end || !object(first,keys,split,5) || !object(second,keys,bytes,8) ||
        !equal(split[0],"\"Split\"") || !equal(split[2],"\"Isolated\"") || !equal(split[3],"false") ||
        !object(split[4],keys+5,&regex,1) || !equal(bytes[0],"\"ByteLevel\"") ||
        !equal(bytes[6],"false") || !equal(bytes[7],"false")) return 0;
    for (int i=0; i<count; i++) if (equal(regex, patterns[i])) return i+1;
    return 0;
}

typedef struct {
    int32_t kind, nfc, ignore_merges, count;
    int32_t special_ids[3];
    uint32_t special_offsets[3], special_lengths[3];
} Header;

// A missing token is allowed, but a declared one must resolve in this file's added vocabulary.
static int config_tokens(const uint8_t *config, size_t size, Header *h) {
    const char *keys[] = {"eos_token","pad_token","bos_token","split_special_tokens"};
    Slice tokens[4] = {0};
    Cursor c = {config,0,size};
    if (!fields(&c,keys,tokens,4,NULL,NULL)) return 0;
    skip_ws(c.s,&c.p,c.end);
    if (c.p != size || (tokens[3].s && !equal(tokens[3],"false"))) return 0;
    for (int i=0; i<3; i++) {
        h->special_ids[i] = -1;
        if (!tokens[i].s || equal(tokens[i],"null")) continue;
        Cursor t = {tokens[i].s,0,tokens[i].len};
        Slice content;
        if (!string_value(&t,&content) || t.p != t.end || !content.len) return 0;
        h->special_offsets[i] = content.s-config;
        h->special_lengths[i] = content.len;
    }
    return 1;
}

static int added_tokens(Slice list, const uint8_t *cfg, Header *h,
                        const uint8_t *s, uint32_t *rows, uint32_t cap) {
    const char *keys[] = {"id","content","single_word","lstrip","rstrip","normalized"};
    Cursor c = {list.s,0,list.len};
    if (!take(&c,'[')) return 0;
    if (!take(&c,']')) {
        do {
            Slice item, v[6] = {0}, word;
            if (h->count >= cap || !value(&c,&item) || !object(item,keys,v,6) || !v[0].len) return 0;
            for (int i=2; i<6; i++) if (!equal(v[i],"false")) return 0;
            Cursor t = {v[1].s,0,v[1].len};
            if (!string_value(&t,&word) || t.p != t.end || !word.len || word.len > 64) return 0;
            uint32_t id = 0;
            for (size_t i=0; i<v[0].len; i++) {
                unsigned digit = v[0].s[i]-'0';
                if (digit > 9 || id > (INT32_MAX-digit)/10) return 0;
                id = id*10 + digit;
            }
            for (int i=0; i<3; i++)
                if (word.len == h->special_lengths[i] && !memcmp(word.s,cfg+h->special_offsets[i],word.len))
                    h->special_ids[i] = id;
            rows[0] = word.s-s;
            rows[1] = word.len;
            rows[2] = id;
            rows += 3;
            h->count++;
        } while (take(&c,','));
        if (!take(&c,']')) return 0;
    }
    for (int i=0; i<3; i++) if (h->special_lengths[i] && h->special_ids[i] < 0) return 0;
    return c.p == c.end;
}

int bytelevel_header(const uint8_t *s, size_t len, const JsonSplitPlan *vocab, const JsonSplitPlan *merges,
                     const uint8_t *cfg, size_t cfglen, const char **patterns, int count,
                     Header *h, uint32_t *rows, uint32_t cap) {
    const char *top[] = {"truncation","padding","normalizer","pre_tokenizer","post_processor","decoder",
                         "added_tokens","model"};
    const char *model[] = {"type","dropout","unk_token","continuing_subword_prefix","end_of_word_suffix",
                           "byte_fallback","ignore_merges"};
    Slice root[8] = {0}, bpe[7] = {0};
    Cursor c = {s,0,len};
    if (!fields(&c,top,root,8,vocab,merges) || !root[7].s ||
        !fields(&c,model,bpe,7,vocab,merges) || !take(&c,'}')) return 0;
    skip_ws(s,&c.p,len);
    if (c.p != len || !equal(bpe[0],"\"BPE\"") || !equal(root[0],"null") || !equal(root[1],"null") ||
        !bytelevel(root[4]) || !bytelevel(root[5]) || !equal(bpe[5],"false")) return 0;
    for (int i=1; i<=4; i++) if (!equal(bpe[i],"null")) return 0;
    h->ignore_merges = equal(bpe[6],"true");
    if (!h->ignore_merges && !equal(bpe[6],"false")) return 0;
    if (!equal(root[2],"null")) {
        Slice type = {0};
        if (!object(root[2],model,&type,1) || !equal(type,"\"NFC\"")) return 0;
        h->nfc = 1;
    }
    h->kind = pretokenizer(root[3],patterns,count);
    return h->kind && config_tokens(cfg,cfglen,h) && added_tokens(root[6],cfg,h,s,rows,cap);
}
"""


class MappedTokenizer:
    """Own the read-only file from split planning through the last native table read."""

    def __init__(self, path: Path, settings: bytes) -> None:
        self.pointer = None
        self.path = path
        self.settings = settings
        self.size = path.stat().st_size

    def __len__(self):
        return self.size

    def open(self, lib: ctypes.CDLL):
        if self.pointer is None:
            length = ctypes.c_size_t()
            self._release = lib.release_tokenizer
            self.pointer = lib.map_tokenizer(os.fsencode(self.path), ctypes.byref(length))
            if not self.pointer:
                raise OSError(f"Cannot map tokenizer file {self.path}")
            self.size = length.value
            self.view = memoryview((ctypes.c_ubyte * self.size).from_address(self.pointer)).cast("B").toreadonly()
        return self.view

    def __del__(self):
        if self.pointer:
            self._release(self.pointer, self.size)


class _Header(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("nfc", ctypes.c_int32),
        ("ignore_merges", ctypes.c_int32),
        ("count", ctypes.c_int32),
        ("special_ids", ctypes.c_int32 * 3),
        ("special_offsets", ctypes.c_uint32 * 3),
        ("special_lengths", ctypes.c_uint32 * 3),
    ]


def bind_tokenizer_mapping(lib: ctypes.CDLL) -> None:
    lib.map_tokenizer.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.map_tokenizer.restype = ctypes.c_void_p
    lib.release_tokenizer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.release_tokenizer.restype = None


def bind_tokenizer_header(lib: ctypes.CDLL) -> None:
    lib.bytelevel_header.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.POINTER(_Header),
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    lib.bytelevel_header.restype = ctypes.c_int


def read_bytelevel_header(lib, raw: MappedTokenizer, vocab, merges, patterns, max_added: int):
    """Read the ordinary ByteLevel schema and return validated special tokens and table inputs."""
    config = raw.settings
    if len(config) > 2**31 - 1:
        return None
    pattern_bytes = (ctypes.c_char_p * len(patterns))(*(json.dumps(p).encode() for p in patterns))
    header = _Header()
    # Added-token records precede the first table. No valid record can fit in less than 32 bytes.
    capacity = min(max_added, min(vocab.start, merges.start) // 32)
    rows = np.empty((capacity, 3), dtype=np.uint32)
    if not lib.bytelevel_header(
        raw.pointer,
        len(raw),
        ctypes.byref(vocab),
        ctypes.byref(merges),
        config,
        len(config),
        pattern_bytes,
        len(patterns),
        ctypes.byref(header),
        rows.ctypes.data,
        capacity,
    ):
        return None
    specials = {}
    for i, key in enumerate(("eos", "pad", "bos")):
        start, size = header.special_offsets[i], header.special_lengths[i]
        value = config[start : start + size].decode() if size else None
        specials[f"{key}_token"] = value
        specials[f"{key}_token_id"] = header.special_ids[i] if size else None
    if specials["pad_token"] is None:
        specials["pad_token"] = specials["eos_token"]
        specials["pad_token_id"] = specials["eos_token_id"]
    entries = [
        {"content": bytes(raw.view[start : start + size]).decode(), "id": token_id}
        for start, size, token_id in rows[: header.count].tolist()
    ]
    return patterns[header.kind - 1], header.nfc, bool(header.ignore_merges), entries, specials
