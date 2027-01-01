#include "gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "version.h"

// Guard: bounds against a corrupt header asking for huge allocations (Ornith has 49 keys, 753 tensors).
#define MAX_KV 65536u
#define MAX_TENSORS 1048576u
#define DEFAULT_ALIGNMENT 32u

void magma_errf(char *err, size_t err_len, const char *fmt, ...) {
    if (!err || !err_len) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_len, fmt, ap);
    va_end(ap);
}

const char *magma_type_name(uint32_t type) {
    static const char *const names[] = {
        [0] = "F32", [1] = "F16", [2] = "Q4_0", [3] = "Q4_1", [6] = "Q5_0", [7] = "Q5_1", [8] = "Q8_0",
        [9] = "Q8_1", [10] = "Q2_K", [11] = "Q3_K", [12] = "Q4_K", [13] = "Q5_K", [14] = "Q6_K",
        [15] = "Q8_K", [16] = "IQ2_XXS", [17] = "IQ2_XS", [18] = "IQ3_XXS", [19] = "IQ1_S",
        [20] = "IQ4_NL", [21] = "IQ3_S", [22] = "IQ2_S", [23] = "IQ4_XS", [24] = "I8", [25] = "I16",
        [26] = "I32", [27] = "I64", [28] = "F64", [29] = "IQ1_M", [30] = "BF16", [34] = "TQ1_0",
        [35] = "TQ2_0", [39] = "MXFP4",
    };
    if (type == MAGMA_T_EXL3) return "EXL3";
    if (type == MAGMA_T_EXL3_3) return "EXL3 at 3 bits";
    return type < sizeof names / sizeof names[0] ? names[type] : NULL;
}

int magma_type_block(uint32_t type, uint32_t *block, uint32_t *bytes) {
    // From the static_asserts on sizeof(block_*) in ggml/src/ggml-common.h at the reference commit.
    switch (type) {
    case MAGMA_T_F32: *block = 1; *bytes = 4; return 1;
    case MAGMA_T_F16: *block = 1; *bytes = 2; return 1;
    case MAGMA_T_Q4_0: *block = 32; *bytes = 18; return 1;
    case MAGMA_T_Q8_0: *block = 32; *bytes = 34; return 1;
    case MAGMA_T_Q2_K: *block = 256; *bytes = 84; return 1;
    case MAGMA_T_Q4_K: *block = 256; *bytes = 144; return 1;
    case MAGMA_T_Q5_K: *block = 256; *bytes = 176; return 1;
    case MAGMA_T_Q6_K: *block = 256; *bytes = 210; return 1;
    case MAGMA_T_IQ2_XXS: *block = 256; *bytes = 66; return 1;
    case MAGMA_T_IQ2_XS: *block = 256; *bytes = 74; return 1;
    case MAGMA_T_IQ2_S: *block = 256; *bytes = 82; return 1;
    case MAGMA_T_IQ1_S: *block = 256; *bytes = 50; return 1;
    case MAGMA_T_IQ1_M: *block = 256; *bytes = 56; return 1;
    case MAGMA_T_IQ3_XXS: *block = 256; *bytes = 98; return 1;
    case MAGMA_T_IQ3_S: *block = 256; *bytes = 110; return 1;
    case MAGMA_T_IQ4_NL: *block = 32; *bytes = 18; return 1;
    case MAGMA_T_IQ4_XS: *block = 256; *bytes = 136; return 1;
    case MAGMA_T_BF16: *block = 1; *bytes = 2; return 1;
    case MAGMA_T_I32: *block = 1; *bytes = 4; return 1;
    case MAGMA_T_EXL3: *block = 128; *bytes = 32; return 1;
    case MAGMA_T_EXL3_3: *block = 128; *bytes = 48; return 1;
    default: return 0;
    }
}

typedef struct {
    const uint8_t *p, *end;
} cursor;

static int rd(cursor *c, void *out, size_t n) {
    if ((size_t)(c->end - c->p) < n) return 0;
    memcpy(out, c->p, n);
    c->p += n;
    return 1;
}

static int rd_str(cursor *c, magma_str *s) {
    uint64_t n;
    if (!rd(c, &n, sizeof n) || n > (uint64_t)(c->end - c->p)) return 0;
    s->ptr = (const char *)c->p;
    s->len = n;
    c->p += n;
    return 1;
}

static size_t scalar_size(uint32_t t) {
    switch (t) {
    case MAGMA_V_U8: case MAGMA_V_I8: case MAGMA_V_BOOL: return 1;
    case MAGMA_V_U16: case MAGMA_V_I16: return 2;
    case MAGMA_V_U32: case MAGMA_V_I32: case MAGMA_V_F32: return 4;
    case MAGMA_V_U64: case MAGMA_V_I64: case MAGMA_V_F64: return 8;
    default: return 0;
    }
}

static int rd_scalar(cursor *c, uint32_t t, magma_kv *kv) {
    uint8_t raw[8] = { 0 };
    size_t n = scalar_size(t);
    if (n == 0 || !rd(c, raw, n)) return 0;
    switch (t) {
    case MAGMA_V_U8: case MAGMA_V_BOOL: kv->num.u = raw[0]; return 1;
    case MAGMA_V_I8: { int8_t v; memcpy(&v, raw, 1); kv->num.i = v; return 1; }
    case MAGMA_V_U16: { uint16_t v; memcpy(&v, raw, 2); kv->num.u = v; return 1; }
    case MAGMA_V_I16: { int16_t v; memcpy(&v, raw, 2); kv->num.i = v; return 1; }
    case MAGMA_V_U32: { uint32_t v; memcpy(&v, raw, 4); kv->num.u = v; return 1; }
    case MAGMA_V_I32: { int32_t v; memcpy(&v, raw, 4); kv->num.i = v; return 1; }
    case MAGMA_V_F32: { float v; memcpy(&v, raw, 4); kv->num.f = v; return 1; }
    case MAGMA_V_U64: { uint64_t v; memcpy(&v, raw, 8); kv->num.u = v; return 1; }
    case MAGMA_V_I64: { int64_t v; memcpy(&v, raw, 8); kv->num.i = v; return 1; }
    case MAGMA_V_F64: { double v; memcpy(&v, raw, 8); kv->num.f = v; return 1; }
    default: return 0;
    }
}

// Reads an array header and skips its elements. Nested arrays are refused: GGUF allows them,
// no file this engine reads has them.
static int rd_array(cursor *c, magma_kv *kv) {
    if (!rd(c, &kv->arr_type, sizeof kv->arr_type) || !rd(c, &kv->arr_len, sizeof kv->arr_len)) return 0;
    kv->arr_data = c->p;
    if (kv->arr_type == MAGMA_V_STRING) {
        magma_str s;
        for (uint64_t i = 0; i < kv->arr_len; i++)
            if (!rd_str(c, &s)) return 0;
        return 1;
    }
    size_t n = scalar_size(kv->arr_type);
    if (n == 0 || kv->arr_len > (uint64_t)(c->end - c->p) / n) return 0;
    c->p += kv->arr_len * n;
    return 1;
}

typedef struct {
    uint64_t start, end;
    uint64_t index;
} extent;

static int by_start(const void *a, const void *b) {
    const extent *x = a, *y = b;
    return x->start < y->start ? -1 : x->start > y->start;
}

static int size_tensor(magma_tensor *t, char *err, size_t err_len) {
    uint32_t block, bytes;
    if (!magma_type_block(t->type, &block, &bytes)) {
        const char *name = magma_type_name(t->type);
        magma_errf(err, err_len, "tensor %.*s has type %s (id %u), " MAGMA_TYPE_UNREAD, (int)t->name.len,
                   t->name.ptr, name ? name : "unknown", t->type);
        return -1;
    }
    if (t->ne[0] % block != 0) {
        magma_errf(err, err_len, "tensor %.*s has rows of %llu, not a multiple of the %u of its type",
                 (int)t->name.len, t->name.ptr, (unsigned long long)t->ne[0], block);
        return -1;
    }
    // Every product is checked: a wrapped size would pass the bounds check below and let a crafted
    // file point readers past the mapping.
    uint64_t size;
    int over = __builtin_mul_overflow(t->ne[0] / block, (uint64_t)bytes, &size);
    for (int d = 1; d < 4 && !over; d++) over = __builtin_mul_overflow(size, t->ne[d], &size);
    if (over) {
        magma_errf(err, err_len, "tensor %.*s is too large", (int)t->name.len, t->name.ptr);
        return -1;
    }
    t->size = size;
    return 0;
}

int magma_gguf_parse(magma_gguf *g, const void *data, size_t len, const char *const *archs, char *err,
                   size_t err_len) {
    memset(g, 0, sizeof *g);
    g->base = data;
    g->len = len;
    cursor c = { data, (const uint8_t *)data + len };
    extent *ext = NULL;
    uint8_t magic[4];
    if (!rd(&c, magic, 4) || memcmp(magic, "GGUF", 4) != 0) {
        magma_errf(err, err_len, "not a GGUF file");
        goto fail;
    }
    if (!rd(&c, &g->version, 4) || g->version != 3) {
        magma_errf(err, err_len, "GGUF version %u; only version 3 is read", g->version);
        goto fail;
    }
    if (!rd(&c, &g->n_tensors, 8) || !rd(&c, &g->n_kv, 8)) {
        magma_errf(err, err_len, "header truncated");
        goto fail;
    }
    if (g->n_kv > MAX_KV || g->n_tensors > MAX_TENSORS) {
        magma_errf(err, err_len, "header claims %llu keys and %llu tensors, beyond the %u and %u allowed",
                 (unsigned long long)g->n_kv, (unsigned long long)g->n_tensors, MAX_KV, MAX_TENSORS);
        goto fail;
    }
    g->kv = calloc(g->n_kv + 1, sizeof *g->kv);
    g->tensors = calloc(g->n_tensors + 1, sizeof *g->tensors);
    if (!g->kv || !g->tensors) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    for (uint64_t i = 0; i < g->n_kv; i++) {
        magma_kv *kv = &g->kv[i];
        int ok = rd_str(&c, &kv->key) && rd(&c, &kv->type, sizeof kv->type);
        if (ok) {
            if (kv->type == MAGMA_V_STRING) ok = rd_str(&c, &kv->str);
            else if (kv->type == MAGMA_V_ARRAY) ok = rd_array(&c, kv);
            else ok = rd_scalar(&c, kv->type, kv);
        }
        if (!ok) {
            magma_errf(err, err_len, "metadata entry %llu is truncated or of an unknown type", (unsigned long long)i);
            goto fail;
        }
    }
    g->alignment = DEFAULT_ALIGNMENT;
    if (magma_gguf_find(g, "general.alignment")) {
        if (magma_gguf_uint(g, "general.alignment", &g->alignment, err, err_len) != 0) goto fail;
        if (g->alignment == 0 || (g->alignment & (g->alignment - 1)) != 0 || g->alignment > 65536) {
            magma_errf(err, err_len, "alignment %llu is not a power of two up to 65536",
                     (unsigned long long)g->alignment);
            goto fail;
        }
        // The prompt's Q4_K and Q5_K dequantizers read their blocks with 16-byte loads.
        if (g->alignment < 16) {
            magma_errf(err, err_len, "alignment %llu is under the 16 bytes the kernels' loads need",
                     (unsigned long long)g->alignment);
            goto fail;
        }
    }
    if (archs) {
        magma_str a;
        if (magma_gguf_string(g, "general.architecture", &a, err, err_len) != 0) goto fail;
        int known = 0;
        char list[128] = "";
        for (const char *const *p = archs; *p; p++) {
            known |= magma_str_eq(a, *p);
            const size_t used = strlen(list);
            snprintf(list + used, sizeof list - used, "%s%s", used ? ", " : "", *p);
        }
        if (!known) {
            // The name is not NUL terminated: a length past INT_MAX must not turn into "print to NUL".
            magma_errf(err, err_len, "architecture %.*s; supported: %s", (int)(a.len > 64 ? 64 : a.len), a.ptr, list);
            goto fail;
        }
    }
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        magma_tensor *t = &g->tensors[i];
        int ok = rd_str(&c, &t->name) && rd(&c, &t->n_dims, 4) && t->n_dims >= 1 && t->n_dims <= 4;
        for (uint32_t d = 0; ok && d < 4; d++) {
            t->ne[d] = 1;
            if (d < t->n_dims) ok = rd(&c, &t->ne[d], 8) && t->ne[d] >= 1;
        }
        // Some writers pad every shape with ones: 2048x512x1x1 is the matrix 2048x512, as in ggml.
        while (ok && t->n_dims > 1 && t->ne[t->n_dims - 1] == 1) t->n_dims--;
        ok = ok && rd(&c, &t->type, 4) && rd(&c, &t->offset, 8);
        if (!ok) {
            magma_errf(err, err_len, "tensor info %llu is truncated or has an invalid shape", (unsigned long long)i);
            goto fail;
        }
        if (size_tensor(t, err, err_len) != 0) goto fail;
        if (t->offset % g->alignment != 0) {
            magma_errf(err, err_len, "tensor %.*s is not aligned to %llu", (int)t->name.len, t->name.ptr,
                     (unsigned long long)g->alignment);
            goto fail;
        }
    }
    uint64_t header = (uint64_t)(c.p - g->base);
    g->data_start = (header + g->alignment - 1) / g->alignment * g->alignment;
    if (g->data_start > len) {
        magma_errf(err, err_len, "data section starts past the end of the file");
        goto fail;
    }
    uint64_t avail = len - g->data_start;
    ext = calloc(g->n_tensors + 1, sizeof *ext);
    if (!ext) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const magma_tensor *t = &g->tensors[i];
        if (t->offset > avail || t->size > avail - t->offset) {
            magma_errf(err, err_len, "tensor %.*s ends past the end of the file", (int)t->name.len, t->name.ptr);
            goto fail;
        }
        ext[i] = (extent){ t->offset, t->offset + t->size, i };
        for (uint64_t j = 0; j < i; j++) {
            const magma_tensor *u = &g->tensors[j];
            if (u->name.len == t->name.len && memcmp(u->name.ptr, t->name.ptr, t->name.len) == 0) {
                magma_errf(err, err_len, "tensor %.*s appears twice", (int)t->name.len, t->name.ptr);
                goto fail;
            }
        }
    }
    qsort(ext, g->n_tensors, sizeof *ext, by_start);
    for (uint64_t i = 1; i < g->n_tensors; i++) {
        if (ext[i].start < ext[i - 1].end) {
            const magma_tensor *t = &g->tensors[ext[i].index];
            magma_errf(err, err_len, "tensor %.*s overlaps the one before it", (int)t->name.len, t->name.ptr);
            goto fail;
        }
    }
    free(ext);
    return 0;
fail:
    free(ext);
    free(g->kv);
    free(g->tensors);
    memset(g, 0, sizeof *g);
    return -1;
}

int magma_gguf_open(magma_gguf *g, const char *path, const char *const *archs, char *err, size_t err_len) {
    memset(g, 0, sizeof *g);
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        magma_errf(err, err_len, "cannot open %s: %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        magma_errf(err, err_len, "cannot size %s", path);
        close(fd);
        return -1;
    }
    size_t len = (size_t)st.st_size;
    void *p = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
    int saved = errno;
    if (p == MAP_FAILED) {
        close(fd);
        magma_errf(err, err_len, "cannot map %s: %s", path, strerror(saved));
        return -1;
    }
    if (magma_gguf_parse(g, p, len, archs, err, err_len) != 0) {
        munmap(p, len);
        close(fd);
        return -1;
    }
    g->mapped = 1;
    g->fd = fd;
    return 0;
}

void magma_gguf_close(magma_gguf *g) {
    free(g->kv);
    free(g->tensors);
    if (g->mapped) {
        munmap((void *)g->base, g->len);
        close(g->fd);
    }
    memset(g, 0, sizeof *g);
}

void magma_gguf_advise(const void *p, uint64_t len) {
    const uintptr_t page = (uintptr_t)getpagesize(), a = (uintptr_t)p;
    const uintptr_t lo = a & ~(page - 1), hi = (a + len + page - 1) & ~(page - 1);
    (void)madvise((void *)lo, hi - lo, MADV_WILLNEED);
}

int magma_mem_lock(const void *p, uint64_t len, int on) {
    // Whole pages, so no page is locked by two slices and kept by one unlock of the range.
    const uintptr_t page = (uintptr_t)getpagesize(), a = (uintptr_t)p;
    uint8_t *lo = (uint8_t *)(a & ~(page - 1));
    const uint64_t n = ((a + len + page - 1) & ~(page - 1)) - (uintptr_t)lo;
    if (!on) return munlock(lo, n);
    for (uint64_t done = 0; done < n; done += MAGMA_LOCK_SLICE)
        if (mlock(lo + done, n - done < MAGMA_LOCK_SLICE ? n - done : MAGMA_LOCK_SLICE) != 0) {
            const int e = errno;
            if (done) (void)munlock(lo, done);
            errno = e;
            return -1;
        }
    return 0;
}

void magma_shape_str(char *buf, size_t len, uint32_t n_dims, const uint64_t *ne) {
    if (len == 0) return;
    buf[0] = '\0';
    size_t k = 0;
    for (uint32_t d = 0; d < n_dims && k < len; d++) {
        int w = snprintf(buf + k, len - k, d ? "x%llu" : "%llu", (unsigned long long)ne[d]);
        if (w < 0) return;
        k += (size_t)w;  // past len on truncation, which ends the loop
    }
}

int magma_str_eq(magma_str s, const char *c) {
    size_t n = strlen(c);
    return s.len == n && memcmp(s.ptr, c, n) == 0;
}

const magma_kv *magma_gguf_find(const magma_gguf *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (magma_str_eq(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}

const magma_tensor *magma_gguf_tensor(const magma_gguf *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (magma_str_eq(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}

static const magma_kv *need_kv(const magma_gguf *g, const char *key, char *err, size_t err_len) {
    const magma_kv *kv = magma_gguf_find(g, key);
    if (!kv) magma_errf(err, err_len, "metadata key %s is missing", key);
    return kv;
}

int magma_gguf_uint(const magma_gguf *g, const char *key, uint64_t *out, char *err, size_t err_len) {
    const magma_kv *kv = need_kv(g, key, err, err_len);
    if (!kv) return -1;
    switch (kv->type) {
    case MAGMA_V_U8: case MAGMA_V_U16: case MAGMA_V_U32: case MAGMA_V_U64:
        *out = kv->num.u;
        return 0;
    case MAGMA_V_I8: case MAGMA_V_I16: case MAGMA_V_I32: case MAGMA_V_I64:
        if (kv->num.i >= 0) {
            *out = (uint64_t)kv->num.i;
            return 0;
        }
        magma_errf(err, err_len, "metadata key %s is negative", key);
        return -1;
    default:
        magma_errf(err, err_len, "metadata key %s is not an integer", key);
        return -1;
    }
}

int magma_gguf_float(const magma_gguf *g, const char *key, double *out, char *err, size_t err_len) {
    const magma_kv *kv = need_kv(g, key, err, err_len);
    if (!kv) return -1;
    if (kv->type != MAGMA_V_F32 && kv->type != MAGMA_V_F64) {
        magma_errf(err, err_len, "metadata key %s is not a float", key);
        return -1;
    }
    *out = kv->num.f;
    return 0;
}

int magma_gguf_string(const magma_gguf *g, const char *key, magma_str *out, char *err, size_t err_len) {
    const magma_kv *kv = need_kv(g, key, err, err_len);
    if (!kv) return -1;
    if (kv->type != MAGMA_V_STRING) {
        magma_errf(err, err_len, "metadata key %s is not a string", key);
        return -1;
    }
    *out = kv->str;
    return 0;
}

int magma_gguf_array(const magma_gguf *g, const char *key, uint32_t want_type, uint64_t *len,
                   const uint8_t **data, char *err, size_t err_len) {
    const magma_kv *kv = need_kv(g, key, err, err_len);
    if (!kv) return -1;
    if (kv->type != MAGMA_V_ARRAY || kv->arr_type != want_type) {
        magma_errf(err, err_len, "metadata key %s is not an array of type %u", key, want_type);
        return -1;
    }
    *len = kv->arr_len;
    *data = kv->arr_data;
    return 0;
}
