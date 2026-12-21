// The bound tensors but the routed experts and the copied routers, handed to Metal without copies:
// page-aligned ranges of the read-only file mapping, each wrapped as one buffer, every tensor wholly
// inside one of them with the bytes the kernels read past it (magma_weights_read_bytes). The experts live in the expert cache (experts.h), the F32 routers as the
// forward's BF16 copies (magma_is_copied_router); left out here, their pages of the mapping are
// never wired for the GPU.
#ifndef MAGMA_WEIGHTS_H
#define MAGMA_WEIGHTS_H

#include "gpu.h"
#include "model.h"

typedef struct {
    int n;
    magma_range *ranges;
    magma_buf **bufs;
    int *range_of;  // per bound tensor, in m->bound order; -1 for a routed expert tensor or a copied router
    const uint8_t *base;  // the mapping the ranges start in
    int held;             // locked in memory by magma_weights_hold
} magma_weights;

int magma_weights_map(magma_weights *w, magma_gpu *gpu, const magma_model *m, char *err, size_t err_len);
void magma_weights_unmap(magma_weights *w);
// Bytes of the mapping the ranges wrap: pages the GPU reads every token, so resident.
uint64_t magma_weights_bytes(const magma_weights *w);
// The warm window of magma serve: with on, every range advised at once and then
// locked in memory (mlock), which waits for the pages the system dropped to come back from the
// file; with 0, unlocked, so the system may drop them again (clean pages, never swapped). Returns
// the bytes locked (0 when unlocking or held already), or -1 with the reason in err and nothing locked.
int64_t magma_weights_hold(magma_weights *w, int on, char *err, size_t err_len);
// What magma_weights_bytes reports for m mapped on a GPU whose largest buffer is max_buffer bytes
// (a profile's, which magma_profile_use sets on the GPU), without a GPU. 0, or -1
// with the reason in err.
int magma_weights_plan_bytes(const magma_model *m, uint64_t max_buffer, uint64_t *bytes, char *err, size_t err_len);
// Buffer holding bound tensor i (index into m->bound, not a routed expert tensor nor a copied
// router) and the tensor's byte offset in it.
magma_buf *magma_weights_at(const magma_weights *w, const magma_model *m, uint32_t i, uint64_t *offset);
// Bytes from t's start that the matrix-vector kernels may read: its size, or more when its rows end
// inside a group of rows, whose rest the kernels read and discard (magma_k_matvec_read_bytes).
uint64_t magma_weights_read_bytes(const magma_tensor *t);
// The kernel argument of tensor t: 0, or -1 when t is not mapped (not bound, a routed expert or a
// copied router).
int magma_weights_arg(const magma_weights *w, const magma_model *m, const magma_tensor *t, magma_arg *a);

#endif
