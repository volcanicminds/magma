#include "safetensors.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gguf.h"

static int by_name(const void *a, const void *b) {
    return strcmp(((const magma_st_tensor *)a)->name, ((const magma_st_tensor *)b)->name);
}

// Bytes an element of the types magma reads; 0 for the others, whose size is then taken as it is.
static uint64_t dtype_bytes(const char *d) {
    if (!strcmp(d, "F32") || !strcmp(d, "I32") || !strcmp(d, "U32")) return 4;
    return !strcmp(d, "F16") || !strcmp(d, "BF16") || !strcmp(d, "I16") || !strcmp(d, "U16") ? 2 : 0;
}

// Header entry j named name, its data in the len bytes from base; 0 or -1.
static int read_tensor(magma_st_tensor *t, const char *name, const magma_json *j, const uint8_t *base, uint64_t len) {
    const magma_json *type = magma_json_get(j, "dtype"), *shape = magma_json_get(j, "shape"),
                     *at = magma_json_get(j, "data_offsets");
    if (!type || type->type != MAGMA_J_STRING || !shape || shape->type != MAGMA_J_ARRAY || shape->arr.n > MAGMA_ST_MAX_DIMS || !at ||
        at->type != MAGMA_J_ARRAY || at->arr.n != 2 || at->arr.v[0]->type != MAGMA_J_INT || at->arr.v[1]->type != MAGMA_J_INT)
        return -1;
    const int64_t a = at->arr.v[0]->i, b = at->arr.v[1]->i;
    if (a < 0 || b < a || (uint64_t)b > len) return -1;
    *t = (magma_st_tensor){.name = name, .dtype = type->str.s, .n_dims = (uint32_t)shape->arr.n,
                           .p = base + a, .size = (uint64_t)(b - a)};
    for (int d = 0; d < MAGMA_ST_MAX_DIMS; d++) t->shape[d] = 1;
    uint64_t bytes = dtype_bytes(t->dtype);
    const int sized = bytes != 0;
    for (size_t d = 0; d < shape->arr.n; d++) {
        const magma_json *n = shape->arr.v[d];
        if (n->type != MAGMA_J_INT || n->i < 0) return -1;
        t->shape[d] = (uint64_t)n->i;
        if (__builtin_mul_overflow(bytes, t->shape[d], &bytes)) return -1;
    }
    return !sized || bytes == t->size ? 0 : -1;
}

int magma_st_open(magma_safetensors *s, const char *path, char *err, size_t err_len) {
    memset(s, 0, sizeof *s);
    const int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        magma_errf(err, err_len, "%s: %s", path, strerror(errno));
        if (fd >= 0) close(fd);
        return -1;
    }
    const size_t len = (size_t)st.st_size;
    void *map = len > 8 ? mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (map == MAP_FAILED) {
        magma_errf(err, err_len, "%s: cannot map it", path);
        return -1;
    }
    s->map = map;
    s->len = len;
    uint64_t head;
    char why[256] = "not an object";
    memcpy(&head, s->map, 8);
    if (head > s->len - 8) {
        magma_errf(err, err_len, "%s: cut, or not a safetensors file", path);
        goto fail;
    }
    s->doc = magma_json_parse((const char *)s->map + 8, head, why, sizeof why);
    const magma_json *root = s->doc ? magma_json_root(s->doc) : NULL;
    if (!root || root->type != MAGMA_J_OBJECT) {
        magma_errf(err, err_len, "%s: its header: %s", path, why);
        goto fail;
    }
    if (!(s->t = calloc(root->obj.n + 1, sizeof *s->t))) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    for (size_t i = 0; i < root->obj.n; i++) {
        const char *name = root->obj.k[i]->str.s;
        if (!strcmp(name, "__metadata__")) continue;
        if (read_tensor(&s->t[s->n++], name, root->obj.v[i], s->map + 8 + head, s->len - 8 - head)) {
            magma_errf(err, err_len, "%s: %s has a type, a shape or a place that does not hold", path, name);
            goto fail;
        }
    }
    qsort(s->t, s->n, sizeof *s->t, by_name);
    return 0;
fail:
    magma_st_close(s);
    return -1;
}

void magma_st_close(magma_safetensors *s) {
    if (s->map) munmap((void *)s->map, s->len);
    if (s->doc) magma_json_free(s->doc);
    free(s->t);
    memset(s, 0, sizeof *s);
}

const magma_st_tensor *magma_st_find(const magma_safetensors *s, const char *name) {
    const magma_st_tensor key = {.name = name};
    return s->n ? bsearch(&key, s->t, s->n, sizeof key, by_name) : NULL;
}
