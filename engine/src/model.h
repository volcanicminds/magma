// The qwen35moe and qwen4exp models as stored in a GGUF: hyperparameters, every tensor of the
// compute layers bound by name with its shape checked, and the layout of the expert slices. A
// single MTP layer (nextn_predict_layers 1, the last block) is bound the same way for the draft
// but kept out of the weights' buffers; more MTP layers are parsed, not bound.
#ifndef MAGMA_MODEL_H
#define MAGMA_MODEL_H

#include "exl3.h"
#include "gguf.h"

#define MAGMA_MAX_LAYERS 64
// Slots of the arrays indexed by layer that also hold the MTP layer, at index n_layer
// (magma_layer_at): read_hparams allows n_layer up to MAGMA_MAX_LAYERS with an MTP block after it.
#define MAGMA_MAX_LAYER_SLOTS (MAGMA_MAX_LAYERS + 1)
#define MAGMA_PLE_MAX_NGRAM 8    // as llama.cpp's LLAMA_MAX_PLE_NGRAM (llama-hparams.h at fac2b15)
#define MAGMA_PLE_MAX_HEADS 64   // LLAMA_MAX_PLE_HEADS

// general.architecture of the files magma_model_open takes, in the order of magma_arch.
typedef enum { MAGMA_ARCH_QWEN35MOE, MAGMA_ARCH_QWEN4EXP } magma_arch;
extern const char *const magma_arch_names[];  // NULL terminated

typedef struct {
    magma_arch arch;
    uint32_t n_layer_all;      // block_count, MTP included
    uint32_t n_layer;          // compute layers
    uint32_t n_embd;
    uint32_t n_head, n_head_kv, head_dim;
    uint32_t n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    uint32_t n_expert_norm;    // the file's own count, whose sum divides the weights of the n_expert_used kept
    uint32_t ssm_d_conv, ssm_d_state, ssm_n_group, ssm_dt_rank, ssm_d_inner;
    uint32_t full_attn_interval;
    uint64_t recurrent;  // bit il set for a DeltaNet layer, il < n_layer
    uint32_t rope_dims;
    int32_t rope_sections[4];
    double rope_freq_base, rms_eps;
    uint32_t n_vocab;
    // qwen4exp only, zero for qwen35moe. Residual streams and the rank of their mixers.
    uint32_t hc, hc_rank;
    // The indexer of the sparse attention: heads, head width, tokens kept, keys pooled per block.
    uint32_t idx_n_head, idx_head_dim, idx_top_k, idx_pool;
    // The n-gram block: its layer (-1 without one), n-gram size, hash heads (ngram - 1 times the
    // heads per n-gram), row width, convolution taps, the end-of-text id that cuts the context and
    // the id hashed for a position fed as an embedding (an image; text never uses it); multipliers
    // per n-gram position, row range per head.
    int32_t ple_layer;
    uint32_t ple_ngram, ple_n_heads, ple_head_dim, ple_conv, ple_eos, ple_self;
    uint64_t ple_mult[MAGMA_PLE_MAX_NGRAM];
    uint32_t ple_offset[MAGMA_PLE_MAX_HEADS], ple_vocab[MAGMA_PLE_MAX_HEADS];
} magma_hparams;

// The width of the trunk state the MTP draft reads (magma_ref_hidden, magma_fwd_hidden): qwen4exp's
// hc streams before the head mixer, hc n_embd floats; qwen35moe's state after the output norm.
static inline uint32_t magma_hidden_len(const magma_hparams *hp) {
    return hp->arch == MAGMA_ARCH_QWEN4EXP ? hp->hc * hp->n_embd : hp->n_embd;
}

typedef enum { MAGMA_LAYER_DELTANET, MAGMA_LAYER_ATTENTION } magma_layer_kind;

enum { MAGMA_PROJ_GATE, MAGMA_PROJ_UP, MAGMA_PROJ_DOWN, MAGMA_N_PROJ };

typedef struct {
    magma_layer_kind kind;
    const magma_tensor *attn_norm, *post_norm;  // qwen35moe
    // qwen4exp's mixers, one before the token mixer and one before the MoE: the grouped norm
    // [n_embd * hc], the bottleneck with the hc injection rows after it [n_embd * hc, rank + hc]
    // and the gate [rank, n_embd * hc].
    const magma_tensor *hc_attn_norm, *hc_attn_down, *hc_attn_up, *hc_ffn_norm, *hc_ffn_down, *hc_ffn_up;
    // Gated DeltaNet layers. qwen4exp merges qkv with the gate (wqkvz, [n_embd, conv + value]) and
    // beta with alpha (ssm_ba, [n_embd, 2 * dt_rank]); qwen35moe keeps the four apart.
    const magma_tensor *wqkv, *wqkv_gate, *ssm_conv1d, *ssm_dt_bias, *ssm_a, *ssm_beta, *ssm_alpha, *ssm_norm,
        *ssm_out;
    const magma_tensor *wqkvz, *ssm_ba;
    // Attention layers; wq carries the output gate next to the queries.
    const magma_tensor *wq, *wk, *wv, *wo, *q_norm, *k_norm;
    // qwen4exp's indexer on the attention layers.
    const magma_tensor *idx_q, *idx_k, *idx_q_norm, *idx_k_norm;
    // qwen4exp's n-gram block, on ple_layer only; ple_conv1d is [taps, n_embd * hc].
    const magma_tensor *ple_key, *ple_value, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d;
    // Mixture of experts.
    const magma_tensor *router, *exps[MAGMA_N_PROJ];
    const magma_tensor *shexp_gate_inp, *shexp[MAGMA_N_PROJ];
    uint64_t expert_bytes[MAGMA_N_PROJ];  // one expert's contiguous slice of each projection
    // The experts a layer of EXL3's at 2 bits keeps at 3 as well (b3.h), all five or none and NULL.
    const magma_tensor *b3[MAGMA_B3_N];
    const magma_tensor *exl3[MAGMA_EXL3_N];  // experts of type MAGMA_T_EXL3 (all three, or none and NULL)
} magma_layer;

typedef struct {
    magma_gguf gguf;
    magma_gguf ple_gguf;  // --ple's file, holding ple_embd (magma_tensor_data reads it there); else unopened
    magma_hparams hp;
    const magma_tensor *tok_embd, *output_norm, *output;
    // qwen4exp: the head mixer in place of output_norm, and the n-gram table, read by row on the
    // CPU and never loaded whole ([ple_head_dim, rows], 11.5 GB for Qwen4-35B-A3B IQ2_S).
    const magma_tensor *output_hc_norm, *output_hc_down, *output_hc_up, *ple_embd;
    magma_layer layers[MAGMA_MAX_LAYERS];
    uint32_t n_bound;            // tensors used by the compute layers on the GPU
    const magma_tensor **bound;    // sorted by offset
    uint32_t n_cpu;              // tensors the CPU decodes and the GPU never maps (tok_embd; qwen4exp's ple_embd, ple_conv1d)
    const magma_tensor **cpu;
    uint32_t n_skipped;          // tensors of MTP layers not bound (more than one MTP layer)
    // The MTP layer, when the file has exactly one: an attention layer at blk.<n_layer> bound as the
    // compute layers are, and its nextn tensors: eh_proj [2 n_embd, n_embd], enorm [n_embd], hnorm
    // (qwen35moe [n_embd], qwen4exp [n_embd * hc]), qwen35moe's shared_head_norm and qwen4exp's
    // head mixer, shaped as output_hc_*. Its tensors are in neither bound nor cpu.
    int has_mtp;
    magma_layer mtp;
    const magma_tensor *mtp_eh_proj, *mtp_enorm, *mtp_hnorm, *mtp_head_norm, *mtp_hc_head_norm, *mtp_hc_head_down,
        *mtp_hc_head_up;
    uint32_t n_mtp;
    const magma_tensor **mtp_tensors;  // sorted by offset
} magma_model;

// Opens the file, refusing an architecture not in magma_arch_names before reading its tensors, and
// binds it. Returns 0, or -1 with the reason in err.
int magma_model_open(magma_model *m, const char *path, char *err, size_t err_len);
void magma_model_close(magma_model *m);
// Experts a token in every model opened after the call, in place of the model's own count; 0 keeps
// the model's. magma_model_open refuses a count above the model's. The option --experts sets it.
void magma_model_set_experts(uint32_t n);
// The n-gram table of every qwen4exp model opened after the call read from path's
// per_layer_token_embd.weight, the model file's own left unread; NULL reads the model file's. The
// option --ple sets it (GSQ-RCO's file ships its table apart).
void magma_model_set_ple(const char *path);

// 1 for the sixteen weight types the GPU multiplies by (F32, BF16, Q4_0, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K,
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS), 0 for any other.
int magma_weight_type_ok(uint32_t type);

// The shapes the reference and the kernels index with: KV heads dividing the query heads, rotary
// on an even width within the head, a DeltaNet convolution of 2 or more and nonzero head counts.
// Returns 0, or -1 with the reason in err, so that a crafted file fails here and not as an access
// out of bounds later.
int magma_hparams_check(const magma_hparams *hp, char *err, size_t err_len);

// The file holding a tensor's bytes (--ple's for the n-gram table read from there, else the
// model's), for reads that bypass the mapping at its data_start + offset.
const magma_gguf *magma_tensor_file(const magma_model *m, const magma_tensor *t);
// A tensor's bytes in the file mapping, and the bytes of one of its rows of ne[0] values (a
// weight type: magma_model_open checks every tensor it binds).
const uint8_t *magma_tensor_data(const magma_model *m, const magma_tensor *t);
uint64_t magma_tensor_row_bytes(const magma_tensor *t);
// File offset of expert e's slice of projection proj in layer il.
uint64_t magma_expert_offset(const magma_model *m, uint32_t il, int proj, uint32_t e);
// Bytes of every routed expert of every layer.
uint64_t magma_expert_total(const magma_model *m);
// 1 when t is one of the routed expert tensors (a layer's exps), which the expert cache holds.
int magma_is_expert_tensor(const magma_model *m, const magma_tensor *t);
// 1 for a tensor of the bound MTP layer.
int magma_is_mtp_tensor(const magma_model *m, const magma_tensor *t);
// 1 when t is a compute layer's F32 router, which the forward holds as a BF16 copy
// and the weights leave out of the GPU's mapping.
int magma_is_copied_router(const magma_model *m, const magma_tensor *t);
// Compute layer il, the bound MTP layer at il == n_layer, NULL past them.
const magma_layer *magma_layer_at(const magma_model *m, uint32_t il);

typedef struct {
    uint64_t start, len;  // file offsets, page aligned
} magma_range;

// Splits extents (sorted by start) into page-aligned ranges of at most max_len bytes, each extent
// inside one range; a hole larger than a page starts a new range, so unbound tensors stay out.
// Writes each extent's range index; returns the number of ranges, or -1 with the reason in err.
int magma_split_ranges(const uint64_t *start, const uint64_t *len, uint32_t n, uint64_t page, uint64_t max_len,
                     magma_range *out, int max_out, int *range_of, char *err, size_t err_len);

#endif
