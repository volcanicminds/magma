// The CPU reference with GPU blocks plugged in (magma_ref_set_hook), to check a GPU block inside
// the whole forward. Per part (DeltaNet mixers, attention mixers, MoE blocks, whole layers):
// MAGMA_REFGPU_OFF leaves it to the reference; MAGMA_REFGPU_SWAP runs it on the GPU instead of the
// reference, so a trace of the run can be compared with llama.cpp's; MAGMA_REFGPU_CHECK runs both
// from the reference's inputs, each with its own states, and keeps the worst error per layer.
#ifndef MAGMA_REFGPU_H
#define MAGMA_REFGPU_H

#include <stdio.h>

#include "ref.h"

typedef enum { MAGMA_REFGPU_OFF, MAGMA_REFGPU_SWAP, MAGMA_REFGPU_CHECK } magma_refgpu_mode;
typedef struct {
    magma_refgpu_mode deltanet, attention, moe, layer;  // layer excludes the other three
} magma_refgpu_modes;
typedef struct magma_refgpu magma_refgpu;

// Opens the GPU, maps m's weights and plugs into r, taking over r's trace: trace, when not NULL,
// still receives every intermediate, the swapped parts' from the GPU (the routing as
// ffn_moe_topk and ffn_moe_weights_norm; a MoE block's ffn_moe_out and ffn_shexp_gated, fused on
// the GPU, are missing). When attention or whole layers are checked, the reference rounds its
// queries and KV cache to f16 as the GPU does (magma_ref_set_f16_attention) until the plug-in is
// freed.
// routes, when not NULL, needs whole layers on the GPU and gets one line per token and layer
// (magma_fwd_write_route), with next filled below the last layer.
// profile_path: the hardware profile (hwprobe.h, magma_profile_use).
// r, m and routes must outlive the plug-in. NULL with the reason in err.
magma_refgpu *magma_refgpu_new(magma_ref *r, const magma_model *m, const magma_refgpu_modes *modes, FILE *routes,
                           magma_ref_trace trace, void *trace_ctx, const char *profile_path, char *err, size_t err_len);
// Prints the GPU time per part and, for each part checked, the worst error of each layer over the
// tokens run; for MoE blocks and whole layers also the tokens whose experts differ (as sets) and
// the worst error of the weights, for whole layers the tokens whose next-layer predictor differs
// from the reference's (magma_ref_predict) and, whenever whole layers ran, how many of each
// layer's experts the previous layer's predictor named. Returns 0, or 1 when a checked layer was
// never compared, exceeds MAGMA_CHECK_TOL (MAGMA_CHECK_TOL_F16_ATTN for attention mixers and whole
// attention layers), or chose or predicted other experts.
int magma_refgpu_report(const magma_refgpu *g);
void magma_refgpu_free(magma_refgpu *g);

#endif
