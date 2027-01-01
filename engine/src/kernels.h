// The kernels as batch steps, those of one token and the batched prompt's matrix products: each
// call checks its shapes and encodes one dispatch (two for the batched gathered product)
// with the launch parameters llama.cpp uses for the same kernel (ggml-metal-device.cpp,
// ggml-metal-ops.cpp). Vectors are f32. Every argument must lie in its buffer for the bytes the
// kernel reads or writes, at an offset that is a multiple of 16. Returns 0, or -1 with the reason
// in err.
#ifndef MAGMA_KERNELS_H
#define MAGMA_KERNELS_H

#include "gpu.h"

// Every argument's offset in its buffer is a multiple of this (float4 and block loads; GGUF aligns
// tensors to 32): a launch with another offset fails with the reason in err.
#define MAGMA_ARG_ALIGN 16

// y[0..nrows) = W x for a row-major matrix of `type` with rows of ncols values. The kernels read
// whole groups of rows, so nrows must be a multiple of magma_k_rows_per_group(type, ncols).
int magma_k_matvec(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, magma_arg w, magma_arg x, magma_arg y,
                 char *err, size_t err_len);
// magma_k_matvec for n_tok vectors in one launch: x holds n_tok vectors of ncols
// floats back to back, y gets n_tok results of nrows floats back to back, each bit for bit the
// result magma_k_matvec gives for that vector alone. 1 <= n_tok <= MAGMA_MATVEC_MAX_TOK.
#define MAGMA_MATVEC_MAX_TOK 8
int magma_k_matvec_n(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w, magma_arg x,
                   magma_arg y, char *err, size_t err_len);
// Rows each threadgroup of the matrix-vector kernel covers, 0 for a type it does not handle.
uint32_t magma_k_rows_per_group(uint32_t type, uint32_t ncols);
// Bytes magma_k_matvec reads from w for this shape: up to the end of the last group of rows, past
// the matrix when nrows is not a multiple of the group; 0 for a shape it refuses. A buffer that
// holds the matrix alone (a copy, not the mapped file) must be this long.
uint64_t magma_k_matvec_read_bytes(uint32_t type, uint32_t ncols, uint32_t nrows);
// The kernel magma_k_matvec launches for this shape, NULL for a type it does not handle.
const char *magma_k_matvec_kernel(uint32_t type, uint32_t ncols, uint32_t nrows);

// Whether routed experts of `type` have the gathered products, a step's and a prompt's.
int magma_k_matvec_id_has(uint32_t type);

// The gathered expert product over the expert cache's pool w of n_slot slots, for each of n_tok
// tokens: for s < n_ids, y[t][s][0..nrows) = W x_ts with W the matrix in slot slots[ids[t][s]]
// (int32 both), at w + slot * expert_bytes, and x_ts = x[t] when shared_x, else x[t][s]. Only the
// chosen experts' rows are read; an id of -1, or a slot outside [0, n_slot) such as the -1 of an
// expert not cached, gives zeros. ids must lie in [-1, n_table), n_table the slot table's entries:
// the kernel does not check. Each token's results are bit for bit those of its own 1-token launch:
// every (token, slot) pair runs the same kernel on its own pointers.
int magma_k_matvec_id(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                    uint64_t expert_bytes, uint32_t n_ids, uint32_t n_tok, int shared_x, magma_arg w, magma_arg x,
                    magma_arg ids, magma_arg slots, uint32_t n_table, magma_arg y, char *err, size_t err_len);
// Two magma_k_matvec_id products on the shared input x with the same type, shape, ids and slot
// table, pool w into y and pool w_b into y_b (the experts' gate and up): one launch
// where the type has the pair kernel, two otherwise, the results bit for bit those of the two
// single launches. y and y_b must not overlap.
int magma_k_matvec_id_pair(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                         uint64_t expert_bytes, uint32_t n_ids, uint32_t n_tok, magma_arg w, magma_arg w_b, magma_arg x,
                         magma_arg ids, magma_arg slots, uint32_t n_table, magma_arg y, magma_arg y_b, char *err,
                         size_t err_len);
// The dense gate w and up w_b with the SwiGLU after them in one launch for one vector:
// y = silu(w x) * (w_b x), bit for bit magma_k_matvec of each then magma_k_swiglu.
// Only where magma_k_matvec_swiglu_has(type, ncols, nrows); an error otherwise.
int magma_k_matvec_swiglu_has(uint32_t type, uint32_t ncols, uint32_t nrows);
int magma_k_matvec_swiglu(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, magma_arg w, magma_arg w_b,
                        magma_arg x, magma_arg y, char *err, size_t err_len);
// The gate's and up's products and the SwiGLU after them in one launch: y gets silu(wg x) * (wu x)
// per expert row, bit for bit magma_k_matvec_id of each then magma_k_swiglu, an expert outside the
// pool zeros. g_bytes and u_bytes are each tensor's bytes an expert, equal for one type and packed
// rows for two. Only where magma_k_matvec_id_swiglu_has; an error otherwise.
int magma_k_matvec_id_swiglu_has(uint32_t gtype, uint32_t utype, uint32_t ncols, uint32_t nrows);
int magma_k_matvec_id_swiglu(magma_batch *b, uint32_t gtype, uint32_t utype, uint32_t ncols, uint32_t nrows,
                           uint32_t n_slot, uint64_t g_bytes, uint64_t u_bytes, uint32_t n_ids, uint32_t n_tok,
                           magma_arg wg, magma_arg wu, magma_arg x, magma_arg ids, magma_arg slots, uint32_t n_table,
                           magma_arg y, char *err, size_t err_len);
// A step's ids, [n_tok][n_used] and below n_expert, grouped by expert into runs, magma_k_moe_runs_bytes of
// them, for a layer's products from 2 tokens on; type is EXL3 or one of magma_k_moe_runs_has. It reads no
// slot, so it may run before the experts are there.
uint64_t magma_k_moe_runs_bytes(void);
int magma_k_moe_runs(magma_batch *b, uint32_t type, uint32_t n_embd, uint32_t n_ff, uint32_t n_expert, uint32_t n_used,
                     uint32_t n_tok, magma_arg ids, magma_arg runs, char *err, size_t err_len);
// magma_k_matvec_id_swiglu of w and *wu, of one type, or with wu NULL magma_k_matvec_id of w on an input an
// id, with an expert's weights decoded once for the tokens of a run. The rows of an expert that one token
// chose are bit for bit those launches', the others' equal to the rounding: the same sums in another order.
// Only where magma_k_moe_runs_has(type, ncols, nrows); an error otherwise.
int magma_k_moe_runs_has(uint32_t type, uint32_t ncols, uint32_t nrows);
int magma_k_matvec_id_runs(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                           uint64_t expert_bytes, uint32_t n_ids, uint32_t n_tok, magma_arg w, const magma_arg *wu,
                           magma_arg x, magma_arg ids, magma_arg runs, magma_arg slots, uint32_t n_table, magma_arg y,
                           char *err, size_t err_len);

// The batched prompt's products: y[t][0..nrows) = W x[t] for each of n_tok token
// vectors, W as magma_k_matvec's but rows a multiple of 32 values and any nrows. The matrix and the
// vectors are rounded to f16 on the way into the simdgroup products and accumulated in f32, as
// llama.cpp's kernel_mul_mm does for a batch. From 64 vectors on, F32, Q8_0, Q4_K, Q5_K, Q6_K and
// BF16 matrices run on a tile of 64 vectors instead of 32, every result bit for bit
// the 32-vector tile's.
int magma_k_matmul(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w, magma_arg x,
                 magma_arg y, char *err, size_t err_len);
// magma_k_matmul of n products in one concurrent group, MAGMA_K_MM_GROUP at most: none may read or write
// what another writes. From MAGMA_K_MM_HALF_TOK vectors on a Q4_K, Q5_K or Q6_K matrix is first decoded
// to halves in spare, spare_len bytes nothing else uses meanwhile, and so are the vectors of a matrix of
// MAGMA_K_MM_HALF_ROWS rows, once for the products that share them: every result is bit for bit
// magma_k_matmul's, which a product without room or of another type goes through.
#define MAGMA_K_MM_GROUP 4
#define MAGMA_K_MM_HALF_TOK 512
#define MAGMA_K_MM_HALF_ROWS 2048
typedef struct {
    uint32_t type, ncols, nrows, n_tok;
    magma_arg w, x, y;
} magma_k_mm;
int magma_k_matmul_group(magma_batch *b, const magma_k_mm *p, uint32_t n, magma_arg spare, uint64_t spare_len, char *err,
                         size_t err_len);
// Whether magma_k_matmul_group decodes matrices of this type.
int magma_k_matmul_halves_has(uint32_t type);
// magma_k_matmul always on the 32-vector tile: `magma kernels`' reference for the 64-vector one.
int magma_k_matmul32(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w,
                     magma_arg x, magma_arg y, char *err, size_t err_len);
// Whether magma_k_matmul has the 64-vector tile for a matrix of this type.
int magma_k_matmul64_has(uint32_t type);
// magma_k_matmul of a BF16 matrix rounded to f16 on the way in, as the F32 kernel rounds its matrix
// (magma_k_matmul's BF16 kernel rounds the vectors to bf16 instead): a BF16 copy of an F32 matrix
// whose values BF16 holds gives the F32 product bit for bit (the routers' copies).
int magma_k_matmul_bf16_as_f32(magma_batch *b, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w,
                               magma_arg x, magma_arg y, char *err, size_t err_len);
// magma_k_matmul on a tile of 8 vectors instead of 32, for a verified step's dense products:
// every result equals magma_k_matmul's for the same row and vector bit for bit.
// F32, Q8_0, Q4_K, Q5_K, Q6_K and BF16 only; magma_k_matmul8_has tells which.
int magma_k_matmul8_has(uint32_t type);
int magma_k_matmul8(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w,
                    magma_arg x, magma_arg y, char *err, size_t err_len);
// The fast mode's dense product of up to 8 vectors, W and the layouts as
// magma_k_matmul's: the register tile of rtile.metal, the matrix's codes exact and the vectors in
// f32, each block's scale applied once per group of 32 (Q6_K 16) values. A vector's results are
// the same bit for bit at every n_tok, but not those of magma_k_matmul or magma_k_matvec_n.
// Q4_K, Q5_K, Q6_K, Q8_0 and BF16 only; magma_k_matmul_rt_has tells which. At most
// MAGMA_K_RT_MAX_TOK vectors. nrows of the matrix's shape_rows rows are launched (w at the first):
// the split over the row's blocks depends on the type, ncols, shape_rows and parts only, so a row's
// results are also the same in any slice of the matrix. A matrix of few long rows may be split
// along K across MAGMA_K_RT_SPLIT groups too, at the caller's request, its product
// left as that many partial sums, y [parts][n_tok][nrows], for the consumer to add in order
// (magma_k_hc_bottleneck's parts): magma_k_matmul_rt_parts tells how many a shape splits into, and
// the caller passes it or 1, one sum with no split.
#define MAGMA_K_RT_MAX_TOK 8
#define MAGMA_K_RT_SPLIT 8
int magma_k_matmul_rt_has(uint32_t type);
uint32_t magma_k_matmul_rt_parts(uint32_t type, uint32_t ncols, uint32_t shape_rows);
int magma_k_matmul_rt(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t shape_rows,
                      uint32_t n_tok, uint32_t parts, magma_arg w, magma_arg x, magma_arg y, char *err,
                      size_t err_len);
// magma_k_matmul_rt of n_rows listed rows of the matrix: rows holds their numbers (uint32_t, each
// below shape_rows, the caller's word) and y is [n_tok][n_rows] in the list's order, each value the
// one magma_k_matmul_rt gives that row, bit for bit. One sum, no split. Only where
// magma_k_matmul_rt_rows_has: the types of magma_k_matmul_rt_has, over a matrix whose plain launch
// takes the tile of 16 rows (305 rows or more).
int magma_k_matmul_rt_rows_has(uint32_t type, uint32_t shape_rows);
int magma_k_matmul_rt_rows(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t n_rows, uint32_t shape_rows,
                           uint32_t n_tok, magma_arg w, magma_arg rows, magma_arg x, magma_arg y, char *err,
                           size_t err_len);
// y[i] = silu(Wg x[i]) (Wu x[i]) for n_tok <= MAGMA_K_RT_MAX_TOK vectors through the register tile:
// the gate's and the up's rows, of the same type and shape (nrows of ncols), in one
// launch, each sum in an order set by the shape alone, so a vector's results are the same at every
// n_tok. Types as magma_k_matmul_rt_has.
int magma_k_matmul_rt_swiglu(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok,
                             magma_arg wg, magma_arg wu, magma_arg x, magma_arg y, char *err, size_t err_len);
// magma_k_matmul_hc_mixed with magma_k_matmul_rt's products of the whole matrix (hc n rows of ncols):
// in one launch for a Q8_0 or Q6_K w with one sum a row, 4 streams and n a multiple
// of 8, the gates never written; otherwise the two kernels, the gates in g. y bit for bit the two
// kernels' either way.
int magma_k_matmul_rt_hc_mixed(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t n, uint32_t hc,
                               uint32_t n_tok, magma_arg w, magma_arg x, magma_arg xn, magma_arg g, magma_arg y,
                               char *err, size_t err_len);
// The gathered product over a batch: for token t and its expert s < n_used (8 only),
// y[t][s][0..nrows) = W x_ts with W the matrix in slot slots[ids[t][s]] of the pool w (n_slot
// slots, expert_bytes apart), x_ts = x[t] when shared_x, else x[t][s]; rounding as magma_k_matmul. A
// slot outside [0, n_slot) leaves the expert's rows unwritten, so the experts can be multiplied in
// rounds, each through a slot table of its own, into the same y. ids, [n_tok][n_used] int32, must
// lie in [0, n_expert), the slot table's entries: an id outside matches no expert and leaves its
// row unwritten. scratch holds magma_k_matmul_id_scratch_bytes and the grouping of the entries
// by expert that magma_k_matmul_id_map wrote there for the same ids, n_tok, n_used and n_expert:
// one grouping serves every product over the same ids until the ids or the scratch change.
uint64_t magma_k_matmul_id_scratch_bytes(uint32_t n_tok, uint32_t n_used, uint32_t n_expert);
int magma_k_matmul_id_map(magma_batch *b, uint32_t n_tok, uint32_t n_used, uint32_t n_expert, magma_arg ids,
                        magma_arg scratch, char *err, size_t err_len);
int magma_k_matmul_id(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                    uint64_t expert_bytes, uint32_t n_tok, uint32_t n_used, uint32_t n_expert, int shared_x,
                    magma_arg w, magma_arg x, magma_arg slots, magma_arg scratch, magma_arg y, char *err,
                    size_t err_len);
// magma_k_matmul_id over xh, x rounded to f16 ([n_tok][n_used][ncols] f16, or [n_tok][ncols] when
// shared_x): y as magma_k_matmul_id writes it from x, bit for bit
// (its stage rounds x to f16 the same way). IQ2_XS, IQ3_S and IQ4_XS take the down kernel, every
// other type with a gathered kernel that kernel's f16 variant; _has tells whether the type has
// either.
int magma_k_matmul_id_h_has(uint32_t type);
int magma_k_matmul_id_h(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                        uint64_t expert_bytes, uint32_t n_tok, uint32_t n_used, uint32_t n_expert, int shared_x,
                        magma_arg w, magma_arg xh, magma_arg slots, magma_arg scratch, magma_arg y, char *err,
                        size_t err_len);
// The gate and up products of magma_k_matmul_id (shared x) and magma_k_swiglu's silu(gate) * up in
// one launch, for gate and up pools wg and wu of one shape, of
// types type_g and type_u (one or two) and their own expert bytes, reading xh, x rounded to f16
// (magma_k_to_f16), [n_tok][ncols]: y, [n_tok][n_used][nrows] f16, the f16 rounding of what the
// three kernels write from x, bit for bit (their stage rounds x to f16 the same way), so
// magma_k_matmul_id_h reads it as the down product's input; the rows of an expert outside the slot
// table unwritten. _has tells whether the types and shape have a fused kernel.
int magma_k_matmul_id_swiglu_has(uint32_t type_g, uint32_t type_u, uint32_t ncols, uint32_t nrows);
int magma_k_matmul_id_swiglu(magma_batch *b, uint32_t type_g, uint32_t type_u, uint32_t ncols, uint32_t nrows,
                             uint32_t n_slot, uint64_t expert_bytes_g, uint64_t expert_bytes_u, uint32_t n_tok,
                             uint32_t n_used, uint32_t n_expert, magma_arg wg, magma_arg wu, magma_arg xh,
                             magma_arg slots, magma_arg scratch, magma_arg y, char *err, size_t err_len);

// Each of `rows` rows of n values: y = x / sqrt(mean(x^2) + eps) * w, with w of n values.
int magma_k_rms_norm(magma_batch *b, uint32_t n, uint32_t rows, float eps, magma_arg x, magma_arg w, magma_arg y,
                   char *err, size_t err_len);
// The same with w_rows rows of n weights (at most rows), row r taking row r % w_rows: qwen4exp's
// grouped norm, one row per stream.
int magma_k_rms_norm_rows(magma_batch *b, uint32_t n, uint32_t rows, uint32_t w_rows, float eps, magma_arg x, magma_arg w,
                        magma_arg y, char *err, size_t err_len);
// magma_k_rms_norm then the gate in one launch, bit for bit the two: each of
// `rows` contiguous rows of n values (at most MAGMA_NORM_GATE_MAX), y = x / sqrt(mean(x^2) + eps) *
// w * sigmoid(g) (magma_k_sigmoid_mul's), or * silu(g) with silu (magma_k_swiglu's), g laid out as
// x. y may be x or g.
int magma_k_rms_norm_gate(magma_batch *b, uint32_t n, uint32_t rows, float eps, int silu, magma_arg x, magma_arg w,
                        magma_arg g, magma_arg y, char *err, size_t err_len);

// For each of n_tok tokens, tok_stride values apart, `rows` contiguous rows of n values: y = x /
// sqrt(sum(x^2) + eps). y may be x.
int magma_k_l2_norm(magma_batch *b, uint32_t n, uint32_t rows, uint32_t n_tok, uint32_t tok_stride, float eps, magma_arg x,
                  magma_arg y, char *err, size_t err_len);
// Causal convolution of n_tok tokens in order over n_ch channels, x and y [n_tok][n_ch]: y[t][c] =
// silu(sum of the window, the d_conv - 1 inputs in state then x[t][c], times w[c][0..d_conv));
// state, [d_conv - 1][n_ch] oldest first, then drops its oldest input and keeps x[t].
int magma_k_conv(magma_batch *b, uint32_t n_ch, uint32_t d_conv, uint32_t n_tok, magma_arg x, magma_arg w, magma_arg state,
               magma_arg y, char *err, size_t err_len);
// As magma_k_conv for a draft's verification: the window read from state_in, any of state's windows
// or another buffer; state holds n_snap windows (1 to n_tok), the first the live one and window s
// the live one as it was after token n_tok - 1 - s. Each token's output and window are bit for bit
// those of n_tok one-token calls in order.
int magma_k_conv_steps(magma_batch *b, uint32_t n_ch, uint32_t d_conv, uint32_t n_tok, uint32_t n_snap, magma_arg x,
                     magma_arg w, magma_arg state_in, magma_arg state, magma_arg y, char *err, size_t err_len);
// As magma_k_conv on one window, state, for a forward that keeps one: the first
// n_pend rows of tape ([n][n_ch], the inputs of a verification's tokens it kept) enter the window
// before the n_tok tokens (0 with n_pend > 0: the fold alone). Taped, for a verification, the
// tokens' inputs go to the tape and state keeps the window after the fold, which with n_pend k
// next time comes out as after k of them; else the window after the last token. Bit for bit the
// windows and outputs of one-token calls in order.
int magma_k_conv_tape(magma_batch *b, uint32_t n_ch, uint32_t d_conv, uint32_t n_tok, uint32_t n_pend, int taped,
                      magma_arg x, magma_arg w, magma_arg state, magma_arg tape, magma_arg y, char *err, size_t err_len);
// magma_k_conv_steps with n_snap 1, then magma_k_l2_norm on each token's first n_norm heads, in
// one launch parallel over the tokens and bit for bit the two: the n_ch
// channels in heads of `head` values (a multiple of 32, at most 256). y must not overlap x;
// state_in may be state.
int magma_k_conv_l2(magma_batch *b, uint32_t n_ch, uint32_t head, uint32_t n_norm, uint32_t d_conv, uint32_t n_tok,
                    float eps, magma_arg x, magma_arg w, magma_arg state_in, magma_arg state, magma_arg y, char *err,
                    size_t err_len);
// The gated delta rule of n_tok tokens in order (at most 32767) over n_v_heads value heads of
// `head` values (128 only): for each token, value head h reads key head h % n_k_heads of q and k
// (L2-normed), decays its state [n_v_heads][head][head] (value row, then key index) by exp(a[h] *
// softplus(alpha[h] + dt_bias[h])), adds k times (v - S k) * sigmoid(beta[h]) and writes y = S q /
// sqrt(head). q, k and v of token t lie t * tok_stride values after the arguments; alpha and beta
// are [n_tok][n_v_heads], y [n_tok][n_v_heads][head]. The state is updated in place.
int magma_k_gated_delta_net(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                          uint32_t tok_stride, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha, magma_arg beta,
                          magma_arg dt_bias, magma_arg a, magma_arg state, magma_arg y, char *err, size_t err_len);
// As magma_k_gated_delta_net for a draft's verification, llama.cpp's snapshots: the state read from
// state_in, any of state's snapshots or another buffer; state holds n_snap states (1 to n_tok),
// the first the live one and snapshot s the state after token n_tok - 1 - s. Each token's output
// and state are bit for bit those of n_tok one-token calls in order.
int magma_k_gated_delta_net_steps(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                                uint32_t tok_stride, uint32_t n_snap, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha,
                                magma_arg beta, magma_arg dt_bias, magma_arg a, magma_arg state_in, magma_arg state, magma_arg y,
                                char *err, size_t err_len);
// As magma_k_gated_delta_net_steps with one state kept, for a prompt's batch: the same rule with
// four lanes a row, another order of each row's sums, so its outputs and state differ from the
// one-token calls' by rounding. The selftest's reference for magma_k_gated_delta_net_prompt.
int magma_k_gated_delta_net_l4(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                             uint32_t tok_stride, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha, magma_arg beta,
                             magma_arg dt_bias, magma_arg a, magma_arg state_in, magma_arg state, magma_arg y, char *err,
                             size_t err_len);
// A prompt's batch, magma_k_gated_delta_net_l4's arithmetic with blocks of tokens staged in
// threadgroup memory (gdn_scan): heads of 128, q, k and v at 16 bytes, tok_stride a multiple of 4.
// The GPU compiler orders the two kernels' fast-math sums differently, so they agree to rounding
// (the selftest's bound), not bit for bit.
int magma_k_gated_delta_net_prompt(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                                 uint32_t tok_stride, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha,
                                 magma_arg beta, magma_arg dt_bias, magma_arg a, magma_arg state_in, magma_arg state,
                                 magma_arg y, char *err, size_t err_len);
// The rest of a DeltaNet layer after its convolution in one launch, bit for bit the four launches
// it replaces: magma_k_l2_norm over the query and key heads, magma_k_gated_delta_net_steps,
// magma_k_rms_norm by w (head values) and magma_k_sigmoid_mul by z, or with silu_gate
// magma_k_swiglu(z, norm). conv holds each token's query, key and value heads, tok_stride values
// apart; z rows z_stride apart; y [n_tok][n_v_heads][head]. One state, read from state_in (state or
// another buffer), written to state. The first n_pend rows of tape (MAGMA_DN_TAPE_ROW floats each,
// a verification's tokens it kept) update it before the n_tok tokens (0 with n_pend > 0: the fold
// alone). Taped, for a verification, the tokens' delta rule inputs go to the tape and state keeps
// the state after the fold, which with n_pend k next time comes out as after k of them; else the
// state after the last token. Heads of 128 only.
int magma_k_dn_tail(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                    uint32_t tok_stride, uint32_t z_stride, uint32_t n_pend, int taped, int silu_gate, float eps,
                    magma_arg conv, magma_arg alpha, magma_arg beta, magma_arg dt_bias, magma_arg a, magma_arg state_in,
                    magma_arg state, magma_arg tape, magma_arg w, magma_arg z, magma_arg y, char *err, size_t err_len);
// Per head of n values, n_head heads for each of n_tok tokens, all rows x_stride and y_stride
// values apart: y = x / sqrt(mean(x^2) + eps) * w, then the first n_rot values rotated at the
// token's position, pos + t, pairs (i, i + n_rot/2) by the angle (pos + t) * base^(-2i/n_rot). y
// is f32, or f16 with f16_out. y may be x when both are f32 with equal strides.
int magma_k_head_norm_rope(magma_batch *b, uint32_t n, uint32_t n_head, uint32_t n_tok, uint32_t x_stride,
                         uint32_t y_stride, uint32_t n_rot, uint32_t pos, float base, float eps, int f16_out,
                         magma_arg x, magma_arg w, magma_arg y, char *err, size_t err_len);
// As magma_k_head_norm_rope with token t at pos + t * pos_step: qwen4exp's pooled keys, each at its
// pool's first position.
int magma_k_head_norm_rope_step(magma_batch *b, uint32_t n, uint32_t n_head, uint32_t n_tok, uint32_t x_stride,
                              uint32_t y_stride, uint32_t n_rot, uint32_t pos, uint32_t pos_step, float base, float eps,
                              int f16_out, magma_arg x, magma_arg w, magma_arg y, char *err, size_t err_len);
// y[h][i] = x[h][i] * sigmoid(g[h][i]) over n_head heads of n values, x and y contiguous, g rows
// g_stride values apart. y may be x.
int magma_k_sigmoid_mul(magma_batch *b, uint32_t n, uint32_t n_head, uint32_t g_stride, magma_arg x, magma_arg g, magma_arg y,
                      char *err, size_t err_len);
// y = x rounded to f16, n values.
int magma_k_to_f16(magma_batch *b, uint32_t n, magma_arg x, magma_arg y, char *err, size_t err_len);
// The 8-bit KV cache's cells: llama.cpp's q8_0 blocks, an f16 step and 32 int8 for 32 values.
#define MAGMA_Q8_BLOCK 32
#define MAGMA_Q8_BLOCK_BYTES 34
// Bytes of n values (a multiple of MAGMA_Q8_BLOCK) as q8_0 blocks.
static inline uint64_t magma_k_q8_bytes(uint64_t n) { return n / MAGMA_Q8_BLOCK * MAGMA_Q8_BLOCK_BYTES; }
// n_blocks blocks of k into kq and as many of v into vq, each 32 floats to one q8_0 block: the step
// d = max|x| / 127 rounded to f16, the values round(x / d) within -127 to 127. With v4 (a
// quality screen) the values take q4_0's 16 levels in the same blocks: d = max / -8 rounded to f16
// (max the value of largest magnitude), each byte min(15, (int) (x / d + 8.5)) - 8.
int magma_k_kv_to_q8_0(magma_batch *b, uint32_t n_blocks, magma_arg k, magma_arg v, magma_arg kq, magma_arg vq, int v4,
                       char *err, size_t err_len);
// qwen4exp's sparse attention (ref.c's magma_ref_qsa_* the oracle), for the
// n_tok tokens at pos to pos + n_tok - 1; token t at pos + t has n_pool(t) = (pos + t + 1) / pool
// whole pools, and its score row is n_pool(n_tok - 1) floats apart from the next.
// y[g] (f32) = the mean of f16 rows g * n_rows to (g + 1) * n_rows - 1 of x, n values each, summed
// in row order, for n_out groups.
int magma_k_mean_rows_f16(magma_batch *b, uint32_t n, uint32_t n_rows, uint32_t n_out, magma_arg x, magma_arg y, char *err,
                        size_t err_len);
// score[t][p] (f32) = sum over token t's n_head query heads q[t] (f32 rows of n, staged as f16) of
// max(q_h . k_p, 0) * scale, for its n_pool(t) f16 pooled keys k, rows of n (a multiple of 32, k at
// a 16-byte offset, at most MAGMA_QSA_MAX_HEAD heads). A token's scores are the bits of its own
// one-token launch; entries past its n_pool(t) in its row may be written too, up to the n_pool of
// the last token of its tile of 8.
int magma_k_qsa_score(magma_batch *b, uint32_t n, uint32_t n_head, uint32_t pool, uint32_t pos, uint32_t n_tok, float scale,
                    magma_arg q, magma_arg k, magma_arg score, char *err, size_t err_len);
// The cells token t sees, into idx as magma_k_flash_attn_sparse's index lists of n_sel cells: of its
// n_pool(t) whole pools, the cells of the n_top best scores (ties to the lower pool) and the cells
// after the last whole pool up to pos + t; with n_pool(t) <= n_top every cell up to pos + t. n_sel
// is at least the n_top * pool + pool - 1 a row can show.
int magma_k_qsa_list(magma_batch *b, uint32_t n_top, uint32_t pool, uint32_t pos, uint32_t n_tok, uint32_t n_sel,
                   magma_arg score, magma_arg idx, char *err, size_t err_len);
// The causal masks of n_tok tokens at pos onward, as magma_k_flash_attn reads them: rows n_kv halves
// apart (n_kv a multiple of 4, at least pos + n_tok), token t's cells 0 up to pos + t, -MAXHALF past it.
int magma_k_causal_mask(magma_batch *b, uint32_t pos, uint32_t n_tok, uint32_t n_kv, magma_arg mask, char *err,
                        size_t err_len);
// Bytes of the flash attention's tmp argument for n_q queries split over the cache (one query, or
// magma_k_flash_attn_steps) and n_head query heads.
uint64_t magma_k_flash_attn_tmp_bytes(uint32_t n_q, uint32_t n_head);
// Bytes of magma_k_flash_attn's tmp argument for n_q queries (20 or more) over n_kv cached positions.
uint64_t magma_k_flash_attn_blk_bytes(uint32_t n_q, uint32_t n_kv);
// Attention of n_q queries over n_kv cached positions (whole blocks of 32; of 64 from 20 queries
// up): query head h of query t, `head` values (256 only) at (t * n_head + h) * q_stride, attends
// with scale to KV head h / (n_head / n_head_kv) of the f16 caches k and v, [n_kv][n_head_kv][head];
// mask, [n_q][n_kv] halves, is added to the scores, 0 for a visible position and -MAXHALF (-65504)
// for a hidden one. y gets [n_q][n_head][head] floats. One query takes two dispatches, the
// attention split over the cache and its reduction, with tmp holding
// magma_k_flash_attn_tmp_bytes(1, n_head) bytes; with 8 query heads per KV head the attention reads
// each cached position once per KV head (fa_gqa), otherwise once per query head (llama.cpp's vector
// kernel). 2 to 19 queries take one dispatch and do not read tmp; 20 or more take
// llama.cpp's matrix kernel after a pass writing the mask's block flags into tmp,
// magma_k_flash_attn_blk_bytes(n_q, n_kv) bytes.
int magma_k_flash_attn(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                     uint32_t n_q, uint32_t n_kv, float scale, magma_arg q, magma_arg k, magma_arg v, magma_arg mask,
                     magma_arg tmp, magma_arg y, char *err, size_t err_len);
// Bytes of magma_k_flash_attn_sparse's idx argument for n_q queries of at most n_sel visible cells.
uint64_t magma_k_flash_attn_idx_bytes(uint32_t n_q, uint32_t n_sel);
// As magma_k_flash_attn for masks whose rows show at most n_sel cells (1 to 4,096), the attention
// reading only the rows of k and v that idx lists: per query, n_sel cells rounded up to blocks of
// 32 ints, its mask's visible cells in order, then -1. With 8 query heads a KV head, fa_gqa_sparse
// (one query, split and reduced) or fa_gqa_sparse_p (2 or more, each in one workgroup, tmp not
// read), which read no mask: every listed cell is visible, as qsa_list lists them, and mask may
// have no buffer. Otherwise llama.cpp's sparse vector path, which adds it. With gated
// (fa_gqa_sparse_p's path only, else an error), y as magma_k_flash_attn_steps' gated gives it, the
// gate applied in fa_gqa_sparse_p's write of y.
int magma_k_flash_attn_sparse(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                            uint32_t n_q, uint32_t n_kv, uint32_t n_sel, float scale, magma_arg q, magma_arg k, magma_arg v,
                            magma_arg mask, magma_arg idx, magma_arg tmp, magma_arg y, int gated, char *err,
                            size_t err_len);
// A draft's verification: n_q queries (1 to MAGMA_FA_MAX_STEP) at positions pos to pos + n_q - 1, as
// magma_k_flash_attn (n_sel 0) or magma_k_flash_attn_sparse with mask rows of n_kv, the last query's
// own blocks. Query r's output is bit for bit what that call gives for query r alone, its mask row
// over its own (pos + r) / 32 + 1 blocks: each query splits the cache over the workgroups and
// reduces, tmp holding magma_k_flash_attn_tmp_bytes(n_q, n_head) bytes. On fa_gqa's path the queries
// go in one launch pair; on the vector kernel's, the queries whose own walk gets a different
// simdgroup count from the first's (dense, across 2,048 or 4,096 positions) go in a second one.
// With n_sel, the first n_dense queries (fewer than n_q; 0 without n_sel) are magma_k_flash_attn's
// alone instead: a step across qwen4exp's first sparse position, whose earlier tokens attend densely;
// with 8 query heads a KV head theirs are then the only mask rows read.
// With gated, y = the attention times sigmoid of the gate, the head values after each query head's
// in q (q_stride at least 2 head), as magma_k_sigmoid_mul gives it.
#define MAGMA_FA_MAX_STEP 8
int magma_k_flash_attn_steps(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                           uint32_t n_q, uint32_t pos, uint32_t n_kv, uint32_t n_sel, uint32_t n_dense, float scale,
                           magma_arg q, magma_arg k, magma_arg v, magma_arg mask, magma_arg idx, magma_arg tmp, magma_arg y,
                           int gated, char *err, size_t err_len);
// The 8-bit KV cache: as magma_k_flash_attn_sparse with the cells read from kq and vq, q8_0 blocks
// ([n_kv][n_head_kv][head / 32], magma_k_kv_to_q8_0's), through llama.cpp's q8_0 vector kernel.
int magma_k_flash_attn_sparse_q8(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                                 uint32_t n_q, uint32_t n_kv, uint32_t n_sel, float scale, magma_arg q, magma_arg kq,
                                 magma_arg vq, magma_arg mask, magma_arg idx, magma_arg tmp, magma_arg y, int gated,
                                 char *err, size_t err_len);
// As magma_k_flash_attn_steps with n_sel above 0, its sparse queries reading kq and vq as
// magma_k_flash_attn_sparse_q8; the first n_dense read the f16 caches k and v, which hold the
// positions up to the last dense query's blocks only.
int magma_k_flash_attn_steps_q8(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                                uint32_t n_q, uint32_t pos, uint32_t n_kv, uint32_t n_sel, uint32_t n_dense, float scale,
                                magma_arg q, magma_arg k, magma_arg v, magma_arg kq, magma_arg vq, magma_arg mask,
                                magma_arg idx, magma_arg tmp, magma_arg y, int gated, char *err, size_t err_len);
// EXL3's 2-bit mcg product (exl3.metal, timed by `magma codetime`, not used by the
// forward): y = W x for n_vec vectors (1, 4 or 8), W of nrows x ncols in 16 x 16 tiles at w, with
// levels 2 adding scale2 times a second stream at w2 (the residual proxy; w2 ignored at levels 1);
// nsg simdgroups a threadgroup (1, 2 or 4), one tile row each.
int magma_k_exl3_mcg(magma_batch *b, uint32_t ncols, uint32_t nrows, uint32_t n_vec, int levels, float scale2,
                     uint32_t nsg, magma_arg w, magma_arg w2, magma_arg x, magma_arg y, char *err, size_t err_len);
// EXL3's rotation: y = H128 diag(sign) x / sqrt(128) on every block of 128 values of n_vec vectors of
// n values (a multiple of 128), sign holding n halves.
int magma_k_had128(magma_batch *b, uint32_t n, uint32_t n_vec, magma_arg x, magma_arg sign, magma_arg y, char *err,
                   size_t err_len);
// A layer's routed experts from EXL3's codes (moe_exl3.metal; exl3.h has the format): n_embd and n_ff
// multiples of 128, the pools' slots of expert_bytes each, one slot table for the three; scale holds
// the F16 tensors from MAGMA_EXL3_SU on, by expert, not by slot.
typedef struct {
    uint32_t bits;  // of a weight, 2 or 3
    uint32_t n_embd, n_ff, n_expert, n_used, n_slot;
    uint64_t expert_bytes;
    magma_arg gate, up, down, slots;
    magma_arg su, sv_gate, sv_up, su_down, sv_down;
    // The pools of the experts at 3 bits beside a layer at 2, b3.h's: the slots below -1 read there, a slot's place
    // -2 less it. Without them, buf NULL, no slot is below -1.
    magma_arg three[4];
} magma_k_exl3;
// The MoE input x, [n_tok][n_embd], scaled and turned for the layer's gates and ups, into y as floats or
// halves. Once for every product over the same x.
int magma_k_exl3_in(magma_batch *b, const magma_k_exl3 *m, uint32_t n_tok, int half, magma_arg x, magma_arg y,
                    char *err, size_t err_len);
// A decode step of up to MAGMA_MATVEC_MAX_TOK tokens, from 2 on over magma_k_moe_runs' list of its ids:
// with xr of magma_k_exl3_in, the gate and up into g, silu(gate) * up as the down reads it,
// [n_tok][n_used][n_ff] floats, and the down of g into y, [n_tok][n_used][n_embd]. Zeros for an expert
// with no slot.
int magma_k_exl3_step(magma_batch *b, const magma_k_exl3 *m, uint32_t n_tok, magma_arg xr, magma_arg ids, magma_arg runs,
                      magma_arg g, magma_arg y, char *err, size_t err_len);
// The pairs a step's first launches left as zeros, their experts' slots masked in the table those read
// (m->slots here the whole table): late is a list the host wrote, magma_k_moe_runs' layout with class 0
// alone filled, first 0 and both grids, an entry a pair. The one-pair kernels write the same g and y
// as a run's, bit for bit; a count of 0 launches nothing.
int magma_k_exl3_late(magma_batch *b, const magma_k_exl3 *m, uint32_t n_tok, magma_arg xr, magma_arg late, magma_arg g,
                      magma_arg y, char *err, size_t err_len);
// The same products of a prompt's batch over magma_k_matmul_id_map's grouping in scratch: xr and g
// halves, the rows of an expert with no slot unwritten.
int magma_k_exl3_prompt(magma_batch *b, const magma_k_exl3 *m, uint32_t n_tok, magma_arg xr, magma_arg scratch,
                        magma_arg g, magma_arg y, char *err, size_t err_len);
// y = silu(g) * u over n values; y may be g or u.
int magma_k_swiglu(magma_batch *b, uint32_t n, magma_arg g, magma_arg u, magma_arg y, char *err, size_t err_len);

// Router, for each of n_tok tokens: softmax over its n_expert logits, the n_used most probable
// (highest first, ties to the lower id) into ids (int32) and their probabilities over the sum of
// the n_norm most probable into weights (f32), the sum clamped from below at
// MAGMA_MOE_MIN_WEIGHT_SUM; logits are [n_tok][n_expert], ids and weights [n_tok][n_used], n_used
// at most n_norm, the model's own count. Ids stay in [0, n_expert) even when the logits are not
// finite, so magma_k_matvec_id may read them.
int magma_k_route(magma_batch *b, uint32_t n_expert, uint32_t n_used, uint32_t n_norm, uint32_t n_tok, magma_arg logits,
                magma_arg ids, magma_arg weights, char *err, size_t err_len);
// magma_k_route on n_tok tokens and, in the same launch, on n_guess more rows of guess_logits into
// guess_ids and guess_weights: bit for bit the two routes apart. n_guess
// is 1 (a token's guess) or n_tok (a wide step's, one a token).
int magma_k_route_pair(magma_batch *b, uint32_t n_expert, uint32_t n_used, uint32_t n_norm, uint32_t n_tok,
                     magma_arg logits, magma_arg ids, magma_arg weights, magma_arg guess_logits, magma_arg guess_ids,
                     magma_arg guess_weights, uint32_t n_guess, char *err, size_t err_len);
// The MoE block's output over n values, for each of n_tok tokens: y = the sum over the n_used slots
// in order of weights[s] times down[s] (the token's slots' rows one after the other) +
// sigmoid(dot(gate_inp, x)) times shared. down is [n_tok][n_used][n], weights [n_tok][n_used], the
// rest [n_tok][n] but gate_inp, n values shared by the tokens.
int magma_k_moe_combine(magma_batch *b, uint32_t n, uint32_t n_used, uint32_t n_tok, magma_arg down, magma_arg weights,
                      magma_arg shared, magma_arg gate_inp, magma_arg x, magma_arg y, char *err, size_t err_len);
// y = x1 + x2 over n values; y may be x1 or x2.
int magma_k_add(magma_batch *b, uint32_t n, magma_arg x1, magma_arg x2, magma_arg y, char *err, size_t err_len);
// rows rows of n values, row r from x + r x_stride to y + r y_stride (strides in floats; an x_stride
// of 0 repeats one row). y's rows must not overlap x's, nor each other (y_stride at least n).
int magma_k_copy_rows(magma_batch *b, uint32_t n, uint32_t rows, magma_arg x, uint32_t x_stride, magma_arg y,
                    uint32_t y_stride, char *err, size_t err_len);

// qwen4exp's hyper-connections for n_tok tokens, each token's residual hc streams of n values
// ([n_tok][hc][n]). The bottleneck over the down product's rows values per token (rank, or rank +
// hc with the injection rows after them), [n_tok][rows]: each divided by hc, then silu on the first
// rank into bot, [n_tok][rank], the injections into inj, [n_tok][hc]. lo may hold the product as
// parts partial sums, [parts][n_tok][rows] (magma_k_matmul_rt_parts), added in order first. One
// token may run in place (bot = lo, inj = lo + rank); more tokens need outputs apart from lo.
int magma_k_hc_bottleneck(magma_batch *b, uint32_t hc, uint32_t rank, uint32_t rows, uint32_t n_tok, uint32_t parts,
                        magma_arg lo, magma_arg bot, magma_arg inj, char *err, size_t err_len);
// y[t][c] = the mean over the streams of x[t][s][c] * sigmoid(g[t][s][c]), y [n_tok][n].
int magma_k_hc_mixed(magma_batch *b, uint32_t n, uint32_t hc, uint32_t n_tok, magma_arg x, magma_arg g, magma_arg y, char *err,
                   size_t err_len);
// magma_k_matmul of x, [n_tok][ncols], by w's hc * n rows into the gate, then magma_k_hc_mixed of
// the streams xn with it into y: in one launch for a Q8_0 w, 4 streams, n a multiple
// of 16 and from 64 vectors on, the gate never written; otherwise the two kernels, the gate in g.
// y bit for bit the two kernels' either way.
int magma_k_matmul_hc_mixed(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t n, uint32_t hc, uint32_t n_tok,
                            magma_arg w, magma_arg x, magma_arg xn, magma_arg g, magma_arg y, char *err,
                            size_t err_len);
// Whether it takes one launch.
int magma_k_matmul_hc_mixed_fused(uint32_t type, uint32_t n, uint32_t hc, uint32_t n_tok);
// The same with magma_k_matvec_n's products: in one launch for one vector, a Q8_0
// w whose rows the q8_0_sg kernels take or a Q6_K w of one block a row, 4 streams and n a
// multiple of their simdgroups, the gate never written; otherwise the two kernels, the gate in g. y
// bit for bit the two kernels' either way.
int magma_k_matvec_hc_mixed(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t n, uint32_t hc, uint32_t n_tok,
                            magma_arg w, magma_arg x, magma_arg xn, magma_arg g, magma_arg y, char *err,
                            size_t err_len);
// res[t][s][c] += block[t][c] * 2 sigmoid(inject[t][s]), block [n_tok][n], inject [n_tok][hc].
int magma_k_hc_combine(magma_batch *b, uint32_t n, uint32_t hc, uint32_t n_tok, magma_arg block, magma_arg inject, magma_arg res,
                     char *err, size_t err_len);
// magma_k_hc_combine, then magma_k_rms_norm_rows of the hc * n_tok stream rows with w's hc rows into
// y, in one launch of a threadgroup a row: res and y bit for bit the two kernels'.
// y must not overlap res.
int magma_k_hc_combine_norm(magma_batch *b, uint32_t n, uint32_t hc, uint32_t n_tok, float eps, magma_arg block,
                            magma_arg inject, magma_arg res, magma_arg w, magma_arg y, char *err, size_t err_len);
// qwen4exp's n-gram gate for n_tok tokens: per token t and stream s, v = dot(key[t][s], q[t][s]) /
// sqrt(n) and y[t][s] = value[t] * sigmoid(sgn(v) sqrt(max(|v|, 1e-6))); key, q and y
// [n_tok][hc][n], value [n_tok][n].
int magma_k_ple_gate(magma_batch *b, uint32_t n, uint32_t hc, uint32_t n_tok, magma_arg key, magma_arg q, magma_arg value,
                   magma_arg y, char *err, size_t err_len);
// qwen4exp's n-gram convolution over n_ch channels, w [n_ch][taps], for n_tok tokens in order, x,
// gated and res [n_tok][n_ch]: acc[c] = x[c] w[c][taps - 1] plus, per tap k < taps - 1, the input
// (taps - 1 - k) * dil positions back times w[c][k], read from state, [(taps - 1) * dil][n_ch]
// oldest first, which then drops its oldest position and keeps x; res[c] += gated[c] + silu(acc[c]).
int magma_k_ple_conv(magma_batch *b, uint32_t n_ch, uint32_t taps, uint32_t dil, uint32_t n_tok, magma_arg x, magma_arg w,
                   magma_arg state, magma_arg gated, magma_arg res, char *err, size_t err_len);

// The greedy pick: the index of the largest of n values, the lowest on ties, NaN never chosen over
// a number (MAGMA_ARGMAX_KEY), written to best (one int32). part holds magma_k_argmax_part_bytes(n)
// bytes. Two dispatches: chunks in parallel, then their partials.
int magma_k_argmax(magma_batch *b, uint32_t n, magma_arg x, magma_arg part, magma_arg best, char *err, size_t err_len);
uint64_t magma_k_argmax_part_bytes(uint32_t n);
// The same pick on the CPU, for checks; 0 when n is 0.
uint32_t magma_argmax(const float *x, uint32_t n);

// The DFlash 2 drafter (dflash.metal, magma_kargs_df_*). The block's dynamic
// convolution over n_rows rows of n channels, stage 0 (prepare) or 1 (plus res, when not NULL); d
// holds each row's 4 n / group projected taps. y must not be x; it may be res.
int magma_k_df_conv(magma_batch *b, uint32_t n, uint32_t n_rows, uint32_t group, uint32_t stage, magma_arg x,
                    magma_arg base, magma_arg d, const magma_arg *res, magma_arg y, char *err, size_t err_len);
// Per row of a projection's output, row_stride floats apart: the n_q query heads at 0 (none when
// n_q is 0) and the n_kv key heads at k_off normed (eps, the head's weight) and rotated (NeoX, theta)
// at pos0 + row, queries to q in f32, keys and the value heads at v_off as halves to k and v, at
// slot (pos0 + row) % slots, or at slot row of a block's MAGMA_DF_BLOCK when slots is 0.
int magma_k_df_qkv(magma_batch *b, uint32_t n_q, uint32_t n_kv, uint32_t n_rows, uint32_t row_stride, uint32_t k_off,
                   uint32_t v_off, uint32_t pos0, uint32_t slots, float eps, float theta, magma_arg x, magma_arg q_norm,
                   magma_arg k_norm, magma_arg q, magma_arg k, magma_arg v, char *err, size_t err_len);
// The block's attention for n_rows rows at n_ctx onward: each row sees the cached positions from
// first on inside its window (slots at least the window) and the block's rows up to its own, kb and
// vb as magma_k_df_qkv writes them with no slots. Output [row][n_q][MAGMA_DF_HEAD] floats. A key
// head's query heads must come in groups of MAGMA_DF_ATTN_GROUP.
int magma_k_df_attn(magma_batch *b, uint32_t n_q, uint32_t n_kv, uint32_t n_rows, uint32_t first, uint32_t n_ctx,
                    uint32_t window, uint32_t slots, float scale, magma_arg q, magma_arg kc, magma_arg vc, magma_arg kb,
                    magma_arg vb, magma_arg y, char *err, size_t err_len);

#endif
