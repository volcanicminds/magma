// A growable byte buffer in host memory, shared by the tokenizer and the chat renderer (GPU
// buffers are magma_buf, gpu.h), and the 64-bit hash that names a known chat template and keys a
// read-ahead matrices file to its model.
#pragma once

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// FNV-1a, 64 bits.
static inline uint64_t magma_fnv64(const void *p, size_t n) {
    const uint8_t *s = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ s[i]) * 0x100000001b3ull;
    return h;
}

typedef struct {
    char *p;
    size_t n, cap;
} magma_bytes;

// Appends n bytes; -1 when out of memory, the buffer then unchanged.
static inline int magma_bytes_put(magma_bytes *b, const void *data, size_t n) {
    if (n > b->cap - b->n) {
        size_t cap = b->cap ? b->cap : 4096;
        while (cap - b->n < n) cap *= 2;
        char *more = realloc(b->p, cap);
        if (!more) return -1;
        b->p = more;
        b->cap = cap;
    }
    if (n) memcpy(b->p + b->n, data, n);
    b->n += n;
    return 0;
}

static inline int magma_bytes_puts(magma_bytes *b, const char *s) { return magma_bytes_put(b, s, strlen(s)); }

static inline void magma_bytes_free(magma_bytes *b) {
    free(b->p);
    *b = (magma_bytes){0};
}
