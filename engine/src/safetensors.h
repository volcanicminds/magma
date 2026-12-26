// A safetensors file mapped read-only: its header parsed once, every tensor's shape and place checked
// against the file, names sorted for the lookup.
#ifndef MAGMA_SAFETENSORS_H
#define MAGMA_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

#include "json.h"

#define MAGMA_ST_MAX_DIMS 8

typedef struct {
    const char *name, *dtype;  // as the header writes them ("BF16", "I16")
    uint32_t n_dims;           // 0 for a scalar
    uint64_t shape[MAGMA_ST_MAX_DIMS];  // 1 past n_dims
    const uint8_t *p;          // any alignment
    uint64_t size;             // bytes
} magma_st_tensor;

typedef struct {
    const uint8_t *map;
    size_t len;
    magma_json_doc *doc;
    magma_st_tensor *t;  // by name
    size_t n;
} magma_safetensors;

// 0, or -1 with the reason, the path in it, in err and nothing left open.
int magma_st_open(magma_safetensors *s, const char *path, char *err, size_t err_len);
void magma_st_close(magma_safetensors *s);
// NULL when the file has no tensor of that name.
const magma_st_tensor *magma_st_find(const magma_safetensors *s, const char *name);

#endif
