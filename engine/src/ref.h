// The slow forward of one token on the CPU, the oracle for the Metal kernels. Weights are decoded
// exactly as llama.cpp decodes them; dot products, norms and softmax run in double. Tokens go in
// one at a time and each step carries its own state: the convolution windows and f32 delta rule
// states of the DeltaNet layers, and an f32 KV cache for the attention layers. Formulas follow
// llama.cpp's qwen35moe graph, and its qwen4exp graph at fac2b15 for that architecture: the hc
// residual streams with their mixers, the n-gram block's convolution history and the head mixer
// (engine/README.md lists the files). qwen4exp's attention is the dense one, which its sparse
// attention equals up to idx_top_k + idx_pool - 1 positions; magma_ref_new refuses a longer context.
#ifndef MAGMA_REF_H
#define MAGMA_REF_H

#include "model.h"

// The most experts a token may use in the reference; magma_ref_new refuses a model with more.
#define MAGMA_REF_MAX_USED 16

typedef struct magma_ref magma_ref;

// Receives the named intermediates of a step, named as llama.cpp's graph names them
// (il is -1 for the ones after the last layer). x is valid during the call only. A tensor of
// qwen4exp's hc streams comes one call per stream, and a layer's second mixer, whose names
// llama.cpp repeats, carries "#2" (hc_norm#2).
typedef void (*magma_ref_trace)(void *ctx, const char *name, int il, const float *x, uint32_t n);

// n_ctx bounds the positions the KV cache holds. Returns NULL with the reason in err.
magma_ref *magma_ref_new(const magma_model *m, uint32_t n_ctx, char *err, size_t err_len);
void magma_ref_free(magma_ref *r);
void magma_ref_set_trace(magma_ref *r, magma_ref_trace fn, void *ctx);
// The blocks of a layer offered to a hook, in this order, each with n_embd floats in and out:
// the whole layer (in: the residual stream entering it, out: the stream leaving it; qwen4exp's
// hc streams, hc * n_embd floats), then its token mixer, DeltaNet or attention (in: attn_norm's
// output; qwen4exp: the first mixer's, hc_mixed), then its MoE block (in: attn_post_norm's
// output; qwen4exp: hc_mixed#2; out: ffn_out).
typedef enum { MAGMA_REF_LAYER, MAGMA_REF_MIXER, MAGMA_REF_FFN } magma_ref_block;
// Offered every block of every layer, to plug in another implementation. Returns 1 after writing
// the outputs to out, which then replace the reference's: the reference skips the block, with
// its traces (a layer's blocks are then not offered), and the layer's state stops advancing
// when it holds one; 0 to let the reference compute the block; -1 with the reason in err to fail
// the step, after which the reference must not be stepped again.
typedef int (*magma_ref_hook)(void *ctx, magma_ref_block block, uint32_t il, const float *in, float *out, char *err,
                            size_t err_len);
void magma_ref_set_hook(magma_ref *r, magma_ref_hook fn, void *ctx);
// With on, rounds as llama.cpp's CPU backend does: activations to Q8_K or Q8_0 before each product
// with quantized weights, queries and the KV cache to f16. Only for checking the reference against
// llama-eval-callback; flash attention's f16 accumulation of V is not reproduced.
void magma_ref_set_like_llama_cpu(magma_ref *r, int on);
// With on, rounds only the queries and the KV cache to f16, as the GPU attention reads them.
void magma_ref_set_f16_attention(magma_ref *r, int on);
// Position of the next token.
uint32_t magma_ref_pos(const magma_ref *r);
// The token of the step in progress, for a hook (qwen4exp's n-gram layer reads it).
uint32_t magma_ref_token(const magma_ref *r);
// Positions the KV cache holds.
uint32_t magma_ref_n_ctx(const magma_ref *r);
// Runs token at the next position and writes n_vocab logits. 0, or -1 with the reason in err.
int magma_ref_step(magma_ref *r, uint32_t token, float *logits, char *err, size_t err_len);
// The trunk's state after the last step that the MTP draft reads at the next position,
// magma_hidden_len floats: qwen35moe's after the output norm (result_norm), qwen4exp's hc streams
// before the head mixer (h_nextn).
const float *magma_ref_hidden(const magma_ref *r);
// The MTP draft (llama.cpp's graph_mtp for qwen35moe and qwen4exp): token at pos with h, the
// trunk's state of position pos - 1 (magma_ref_hidden after that step; zeros at position 0), writes
// n_vocab logits for the token at pos + 1, and the draft's own state into h_out (magma_hidden_len
// floats, a chained draft's h: qwen35moe's normed state, qwen4exp's hc streams) unless NULL. Its KV
// cache (qwen4exp: and its indexer's) is its own: the call writes cell pos and attends to cells 0 to
// pos, so every position before pos must have had its call, and a call at an earlier position
// rewinds it. h may be magma_ref_hidden's, which the call leaves as it is. Traces and hooks are
// not offered. 0, or -1 with the reason in err (no MTP layer the reference runs: none
// in the file, or a tensor it cannot decode).
int magma_ref_mtp(magma_ref *r, const float *h, uint32_t token, uint32_t pos, float *logits, float *h_out, char *err,
                size_t err_len);
// The next-layer predictor on layer il's output x (n_embd floats): layer il + 1's router on x
// normed with layer il + 1's post_attention_norm, its n_expert_used experts into sel as
// magma_ref_route orders them. Callable from a trace callback. 0, or -1 when il is the last layer
// or the model is qwen4exp, whose router reads a mixer's output, not the residual.
int magma_ref_predict(magma_ref *r, uint32_t il, const float *x, uint32_t *sel);

// The steps of the forward, shared with the GPU kernel checks. Sums run in double over decoded f32.
// y[0..rows) = W x for `rows` rows of ncols values of `type`, row_bytes apart from data; exact
// weights, x as given. 0, or -1 with y untouched when the type does not decode (magma_dequant) or
// ncols is not whole blocks of at most MAGMA_REF_MAX_ROW: rows are decoded into a stack buffer of that size.
#define MAGMA_REF_MAX_ROW 8192  // longest weight row decoded at once (qwen4exp's hc down rows: n_embd * hc)
__attribute__((warn_unused_result)) int magma_ref_matvec(uint32_t type, const uint8_t *data, uint64_t row_bytes,
                                                       uint32_t ncols, uint32_t rows, const float *x, float *y);
// Whether the reference can take t: a type that decodes, rows within its buffers. A matrix of one row
// reads as a vector (gguf.h), so the limit holds for every shape.
int magma_ref_tensor_ok(const magma_tensor *t);
// y = x / sqrt(mean(x^2) + eps) * w over n values.
void magma_ref_rms_norm(const float *x, const float *w, uint32_t n, double eps, float *y);
// y = silu(g) * u over n values; y may be g.
void magma_ref_swiglu(const float *g, const float *u, uint32_t n, float *y);
// Rotary of the first n_rot values of x at position pos, pairs (i, i + n_rot/2) by the angle
// pos * base^(-2i/n_rot), in double.
void magma_ref_rope(float *x, uint32_t n_rot, double base, uint32_t pos);
// One query head q of hd values attends to n positions of k and v, rows `stride` floats apart:
// o = softmax(q k^T * scale) v * sigmoid(gate), over the positions t with vis[t] set, or all of
// them with vis NULL (vis must keep one). scores holds n floats.
void magma_ref_attend(const float *q, const float *gate, const float *k, const float *v, size_t stride, uint32_t n,
                    const uint8_t *vis, uint32_t hd, double scale, float *scores, float *o);
// qwen4exp's sparse attention, shared by the
// reference's forward and the check of the GPU's (magma kl --check-qsa).
// The pooled key of `pool` consecutive raw indexer keys, rows of n: their mean in f32 (summed in
// row order, then scaled, as llama.cpp), RMSNorm with w, rotary at pos (the first member's
// position), rounded to f16 when f16 is set (llama.cpp's indexer cache).
void magma_ref_qsa_pool(const float *raw, uint32_t pool, uint32_t n, const float *w, double eps, uint32_t n_rot,
                      double base, uint32_t pos, int f16, float *out);
// score[p] for each of n_pool pooled keys (rows of n): the sum over n_head query heads (rows of n)
// of max(q_h . k_p, 0), over sqrt(n), in double.
void magma_ref_qsa_scores(const float *q, uint32_t n_head, uint32_t n, const float *pooled, uint32_t n_pool,
                        float *score);
// The cells the token at pos attends, vis[0..pos]: of its (pos + 1) / pool whole pools, the n_top
// with the highest scores, equal scores taken lowest pool first (llama.cpp's Metal top_k), then
// the (pos + 1) % pool cells after the last whole pool; with no more than n_top whole pools, every
// cell. sorted holds (pos + 1) / pool floats of scratch. Returns the n_top-th score, 0 when every
// cell is kept.
float magma_ref_qsa_select(const float *score, uint32_t n_top, uint32_t pool, uint32_t pos, float *sorted,
                         uint8_t *vis);
// Router: logits become softmax probabilities (f32); sel gets the n_used most probable experts,
// highest first, ties to the lower id, and weight their probabilities over the sum of the n_norm
// most probable, clamped from below at MAGMA_MOE_MIN_WEIGHT_SUM. n_used <= n_norm <= n_expert <=
// MAGMA_ROUTE_MAX_EXPERTS.
void magma_ref_route(float *logits, uint32_t n_expert, uint32_t n_used, uint32_t n_norm, uint32_t *sel, double *weight);

#endif
