// GGUF version 3 reader: the file is mapped read-only and parsed in place; strings and arrays
// point into the mapping, so they live as long as the magma_gguf. Every read is bounds checked,
// and a file that does not parse cleanly is refused rather than half loaded.
#ifndef MAGMA_GGUF_H
#define MAGMA_GGUF_H

#include <stddef.h>
#include <stdint.h>

// ggml type ids as stored in GGUF (enum ggml_type in ggml.h), those this engine can size.
enum {
    MAGMA_T_F32 = 0,
    MAGMA_T_F16 = 1,
    MAGMA_T_Q4_0 = 2,
    MAGMA_T_Q8_0 = 8,
    MAGMA_T_Q2_K = 10,
    MAGMA_T_Q4_K = 12,
    MAGMA_T_Q5_K = 13,
    MAGMA_T_Q6_K = 14,
    MAGMA_T_IQ2_XXS = 16,
    MAGMA_T_IQ2_XS = 17,
    MAGMA_T_IQ3_XXS = 18,
    MAGMA_T_IQ1_S = 19,
    MAGMA_T_IQ4_NL = 20,
    MAGMA_T_IQ3_S = 21,
    MAGMA_T_IQ2_S = 22,
    MAGMA_T_IQ4_XS = 23,
    MAGMA_T_I32 = 26,
    MAGMA_T_IQ1_M = 29,
    MAGMA_T_BF16 = 30,
    // This engine's own, far from ggml's: EXL3's codes at 2 and at 3 bits (exl3.h). Their bytes a row are an
    // average, a row's values lie across the 64 or 96 bytes of 16-row tiles.
    MAGMA_T_EXL3 = 0x4C58,
    MAGMA_T_EXL3_3 = 0x4C59,
};

// GGUF metadata value types.
enum {
    MAGMA_V_U8 = 0, MAGMA_V_I8 = 1, MAGMA_V_U16 = 2, MAGMA_V_I16 = 3, MAGMA_V_U32 = 4, MAGMA_V_I32 = 5,
    MAGMA_V_F32 = 6, MAGMA_V_BOOL = 7, MAGMA_V_STRING = 8, MAGMA_V_ARRAY = 9, MAGMA_V_U64 = 10,
    MAGMA_V_I64 = 11, MAGMA_V_F64 = 12,
};

typedef struct {
    const char *ptr;  // not NUL terminated
    uint64_t len;
} magma_str;

typedef struct {
    magma_str key;
    uint32_t type;
    union { uint64_t u; int64_t i; double f; } num;  // scalars, by signedness
    magma_str str;                                      // MAGMA_V_STRING
    uint32_t arr_type;                                // MAGMA_V_ARRAY: element type, count, first element
    uint64_t arr_len;
    const uint8_t *arr_data;
} magma_kv;

typedef struct {
    magma_str name;
    uint32_t n_dims;  // without the ones a file may pad a shape with
    uint64_t ne[4];   // elements per dimension, ne[0] the row length; 1 past n_dims
    uint32_t type;
    uint64_t offset;  // from the start of the data section
    uint64_t size;    // bytes, from the type and the shape
} magma_tensor;

typedef struct {
    const uint8_t *base;  // the whole file
    size_t len;
    int mapped;
    int fd;  // the file, kept open while mapped for reads that bypass the mapping; meaningless otherwise
    uint32_t version;
    uint64_t n_kv, n_tensors;
    magma_kv *kv;
    magma_tensor *tensors;
    uint64_t alignment;
    uint64_t data_start;  // file offset of the data section
} magma_gguf;

void magma_errf(char *err, size_t err_len, const char *fmt, ...) __attribute__((format(printf, 3, 4)));

// Parses a GGUF held in memory (the tests build them there). With archs, a NULL-terminated list, a
// file whose general.architecture is none of them is refused, naming it, before any tensor is
// sized, so a file of another model is not reported by a type this engine lacks; NULL takes any.
// Returns 0, or -1 with the reason in err.
int magma_gguf_parse(magma_gguf *g, const void *data, size_t len, const char *const *archs, char *err,
                   size_t err_len);
// Maps the file read-only and parses it, keeping the file open (fd) until magma_gguf_close.
int magma_gguf_open(magma_gguf *g, const char *path, const char *const *archs, char *err, size_t err_len);
void magma_gguf_close(magma_gguf *g);
// Asks the kernel to start reading the pages under [p, p + len) of a mapped file, without waiting:
// ranges advised together are read from the SSD at once, where pages faulted in one at a time each
// wait on their own read (about 0.07 to 0.14 ms on this Mac). A hint; a failure leaves the faults.
void magma_gguf_advise(const void *p, uint64_t len);
// Locks the pages under [p, p + len) in memory (mlock), or unlocks them with on 0,
// MAGMA_LOCK_SLICE bytes a call. macOS refuses a lock whose whole size, added to every page already
// wired, passes vm.global_user_wire_limit, the pages Metal wires for a run counted even when they are
// the ones being locked: one call over a 1.3 GB pool of a cache Metal holds was refused
// where slices pass. 0, or -1 with errno set and nothing of the range locked.
#define MAGMA_LOCK_SLICE (64ull << 20)
int magma_mem_lock(const void *p, uint64_t len, int on);

const magma_kv *magma_gguf_find(const magma_gguf *g, const char *key);
const magma_tensor *magma_gguf_tensor(const magma_gguf *g, const char *name);
int magma_str_eq(magma_str s, const char *c);
// Writes a shape as "2048x512x256", truncated to fit buf.
void magma_shape_str(char *buf, size_t len, uint32_t n_dims, const uint64_t *ne);

// Typed metadata reads: 0, or -1 with the reason when the key is missing or of another type.
int magma_gguf_uint(const magma_gguf *g, const char *key, uint64_t *out, char *err, size_t err_len);
int magma_gguf_float(const magma_gguf *g, const char *key, double *out, char *err, size_t err_len);
int magma_gguf_string(const magma_gguf *g, const char *key, magma_str *out, char *err, size_t err_len);
int magma_gguf_array(const magma_gguf *g, const char *key, uint32_t want_type, uint64_t *len,
                   const uint8_t **data, char *err, size_t err_len);

// Name of a ggml type id, or NULL for an id ggml does not define.
const char *magma_type_name(uint32_t type);
// Elements per block and bytes per block; 0 for a type this engine cannot size.
int magma_type_block(uint32_t type, uint32_t *block, uint32_t *bytes);

#endif
