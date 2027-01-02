#include "fwd.h"

#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "bytes.h"
#include "exl3.h"
#include "gguf.h"
#include "kargs.h"
#include "kernels.h"
#include "ple.h"
#include "quant.h"
#include "realign.h"

#define ALIGN 16       // offset of every kernel argument (kernels.h)
// Start of every region take_bytes reserves, a GPU cache line: with regions 16-byte aligned only,
// as a step layout's of 8 rows was after its 32 bytes of ids, a step of 8 rows took 1.5% longer.
#define REGION_ALIGN 128
#define KV_BLOCK 32    // the flash attention reads the cache in whole blocks (magma_k_flash_attn)
#define KV_BLOCK_BATCH 64  // and in whole blocks of 64 from 20 queries up, a micro-batch's
#define MASK_HIDDEN ((_Float16)-65504.0f)  // -MAXHALF: the kernel skips blocks with nothing above it
#define HC_PARTS MAGMA_K_RT_SPLIT  // a mixer's bottleneck region holds the most partial sums a product gives (hc_mix)
_Static_assert(MAGMA_FWD_MAX_STEP <= MAGMA_FWD_ATTN_ROWS && MAGMA_FWD_ATTN_ROWS <= MAGMA_FWD_UBATCH,
               "a step's mask rows fit one attention chunk's");
// A micro-batch past MAGMA_FWD_ATTN_ROWS splits into chunks of more than half of it, so a chunk keeps
// the 20 or more queries of the flash attention's matrix kernel the whole batch takes.
_Static_assert(MAGMA_FWD_ATTN_ROWS >= 40, "an attention chunk keeps the batch's flash attention kernel");

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

// The tensors of a DeltaNet layer as kernel arguments; qwen4exp's merged wqkvz and ba in place of
// wqkv with wqkv_gate and of beta with alpha.
typedef struct {
    magma_arg wqkv, wqkv_gate, beta, alpha, conv1d, dt_bias, a, norm, out;
    magma_arg wqkvz, ba;
    magma_arg conv_state;  // [d_conv - 1][conv_dim], oldest first
    magma_arg state;       // [n_v_heads][head][head]: value row, then key index
    // With steps (n_slot > 1): a step's tokens' inputs, [n_slot][conv_dim] raw qkv rows and
    // [n_slot][MAGMA_DN_TAPE_ROW] delta rule rows (kargs.h), the next launch folds pend of them.
    magma_arg conv_tape, dn_tape;
} dn_layer;

// The tensors of a full-attention layer as kernel arguments, and its f16 KV cache. qwen4exp's
// indexer: its tensors, its f16 ring of raw keys ([raw_rows][idx_head_dim], raw_row) and its f16
// cache of pooled keys ([n_kv_max / idx_pool][idx_head_dim]), and in qsa the last sparse token's query
// heads, pool scores and index list, kept per layer for magma_fwd_qsa.
typedef struct {
    magma_arg wq, wk, wv, wo, q_norm, k_norm;
    // [n_ctx][n_head_kv][head_dim] halves each; with the 8-bit cache (kv_q8) the first kv_f16
    // positions only, and kq and vq hold every position as q8_0 blocks, [n_ctx][n_head_kv][head_dim / 32]
    magma_arg kcache, vcache, kq, vq;
    magma_arg idx_q, idx_k, idx_q_norm, idx_k_norm;
    magma_arg iraw, ipool, iq, iscore, ilist;
    // This layer's cache at 8 bits: the trunk's attention layers when the forward's is (kv_q8),
    // never the MTP layer, whose caches are f16 of every position (mtp_layout). Every write and
    // read of a layer's cells tests this, not kv_q8.
    int q8;
} at_layer;

// The tensors every layer has: its two norms and its MoE block but the routed experts, which the
// expert cache holds.
typedef struct {
    magma_arg attn_norm, post_norm, router, shexp_gate_inp, shexp[MAGMA_N_PROJ];
    magma_arg exl3[MAGMA_EXL3_N];  // the scales of EXL3's experts, from MAGMA_EXL3_SU on, when they are that type
} ffn_layer;

// qwen4exp's hyper-connection tensors of a layer, in place of its two norms, and those of its
// n-gram block on ple_layer.
typedef struct {
    magma_arg attn_norm, attn_down, attn_up, ffn_norm, ffn_down, ffn_up;
    magma_arg ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv;
} hc_layer;

// Streaming: every MoE block publishes its routing after its router and pauses the
// GPU after its shared expert (magma_batch_publish, magma_batch_await),
// and a service thread releases each pause once the layer's experts are in the cache. Token k's
// layer il pauses at fence value base_k + FENCE_STRIDE il + 1 and the service's last release for it
// is base_k + FENCE_STRIDE (il + 1), so a token takes FENCE_STRIDE n_layer values and the next
// token's base is where the last one ended.
#define STREAM_RING 4
// The fence's values a layer of a forward takes: its pause's own; the release that ends the pause or,
// in a split layer, lets the GPU start on the experts the cache held; the release after the reads.
#define FENCE_STRIDE 3
typedef struct {
    uint32_t base, n_tok, ahead;
    int split;  // the pauses of its EXL3 layers are split (moe)
} stream_fwd;
typedef struct {
    int on;
    magma_fence *fence;
    pthread_t thread;
    pthread_mutex_t lock;
    pthread_cond_t cond;
    uint64_t armed;   // tokens handed to the service, under lock
    uint64_t opened;  // of them, those whose GPU work may start: a queued forward's at its feed; under lock
    uint32_t next;    // the base of the token magma_fwd_token encodes next
    int in_token;     // magma_fwd_token or magma_fwd_steps is encoding: the only callers of the MoE block allowed
    int broken;       // a token failed after it was armed: the service may wait for a pause never committed
    uint32_t ahead;   // the most experts one read-ahead reads (magma_fwd_set_ahead), 0 for none; under lock
    uint32_t ahead_wide;  // the same for a step of more tokens (magma_fwd_set_ahead_wide); under lock
    uint32_t token_ahead;      // the forward being encoded's: ahead or ahead_wide by its tokens
    // A split pause: a step's EXL3 layer launches the experts the cache held as soon as the service has
    // named the misses, through a copy of the slot table with those masked, and the misses' pairs after
    // the reads, from a list the service writes. Zeros first and the values after: the rows are the same.
    uint32_t split;   // steps of this many tokens or more split their pauses (magma_fwd_set_pause_split), 0 for none; under lock
    int token_split;  // the forward being encoded's
    magma_buf *split_buf;  // the masked table, [n_expert] slots, then at split_list the list (magma_k_moe_runs_bytes)
    uint64_t split_list;
    _Atomic uint64_t overran;  // read-aheads that ended with the GPU already at the next pause
    double spin;      // magma_fwd_set_pause_spin's seconds, negative to spin for the whole wait; under lock
    double *expect;   // [MAGMA_FWD_MAX_STEP + 1][n_layer], the service's own (pause_wait)
    int32_t *seen;    // [n_layer][MAGMA_FWD_MAX_STEP * n_expert_used], the ids each pause served
    _Atomic uint64_t done;  // forwards the service has served all the layers of
    uint64_t checked;       // the last forward magma_fwd_stream_status compared seen for
    double ticks_per_s;        // mach_absolute_time's
    _Atomic uint64_t slept;    // waits the service slept in
    _Atomic uint64_t late;     // those of them that woke with the GPU already at the pause
    _Atomic uint64_t over_ticks;  // how long after their timers the sleeps ended, summed
    // Written by the service alone, read after an acquire of done (magma_fwd_step_share): plain
    // counters, since atomics at every expert of every pause would sit on the GPU's critical path.
    uint64_t share[MAGMA_FWD_MAX_STEP + 1];  // experts of a step's layer by the tokens using them
    uint64_t share_layers, share_tokens;      // such layer steps, and their tokens summed
    uint64_t split_waits, split_pairs;  // split pauses that read with the GPU at work, and the pairs left for after them
    atomic_int stop;  // magma_fwd_free
    atomic_int failed;
    char err[512];    // the service's failure, written before failed is set
    // Each armed forward's base, tokens and read-ahead by its count, forward k at (k - 1) % STREAM_RING:
    // a queued forward (magma_fwd_queue) is armed while the one before is served. Under lock.
    stream_fwd ring[STREAM_RING];
} stream;

// The queued forward: the next one-token forward encoded and committed while the
// current one runs, so the GPU goes on without waiting for the host. Its first dispatch awaits
// start + 1 on fence, before anything reads the token's row; its n-gram block awaits ple + 1,
// before the rows are read; the host writes both and releases them (magma_fwd_queue_feed). With on,
// every one-token forward's head publishes a value of its own last, which the host spins for
// (magma_fwd_queue_wait) in place of the command buffer's end. A forward takes QUEUE_VALUES values
// from next: base + 1 the start, base + 3 the n-gram rows, base + 5 the head.
#define QUEUE_VALUES 8
typedef struct {
    int on;
    magma_fence *fence;
    uint32_t next;     // the next forward's base
    uint32_t mark;     // the value the forward being encoded publishes after its pick, 0 for none
    uint32_t head;     // the value the last fed or plain forward's head publishes: magma_fwd_queue_wait's
    int encoding;      // magma_fwd_queue is encoding: the parts that read the token wait for the feed
    int pending;       // a queued forward awaits its token
    uint32_t pos, start, ple, queued_head;  // the pending forward's
    double ticks_per_s;  // mach_absolute_time's
    double head_expect;  // the head's time after the segments before it end, as pause_wait's expect
    double head_margin;  // how long before head_expect the sleep ends: the timer's lateness, learnt
    uint64_t waits, slept, late;  // magma_fwd_queue_wait's calls, sleeps, and wakes after the publish
    double spun, over;   // seconds spent spinning for the publish, and the sleeps' ends after their timers
} queue;
// The sleep before the head's publish ends head_margin before the time expected: a wake after the
// publish costs the GPU's time, the margin only a core's. A thread outside the time-constraint
// class wakes up to about 0.3 ms after its timer, so the margin
// starts there, takes 1.5 times any lateness at least as long at once, up to head_expect, and
// shrinks by 1% every other wait, down to QUEUE_HEAD_MARGIN_MIN. Sleepless waits shrink it too: a
// margin widened past head_expect by one long stall stops every sleep, and shrinking only after a
// sleep kept it there for the rest of the run.
#define QUEUE_HEAD_MARGIN 300e-6
#define QUEUE_HEAD_MARGIN_MIN 100e-6

// Where the trunk's state at n_pos - 1 that the MTP draft reads is (magma_hidden_len floats: after
// the output norm, qwen4exp's hc streams before the head mixer): nowhere (no position yet, or the
// MTP draft set mid-sequence), row 0 of mtp_rows (after a prompt or a restore), magma_fwd_hidden's
// (after magma_fwd_token), or the last kept row of the step's (magma_fwd_steps).
typedef enum { MTP_H_NONE, MTP_H_ROWS, MTP_H_TOKEN, MTP_H_STEP } mtp_source;

// The attention layers' caches of every position: the keys and the values, f16 or with the 8-bit
// cache q8_0 blocks, and qwen4exp's pooled keys. Each array is a stretch of one mapping as long as
// the whole context needs, with a Metal buffer over the rows it has now (kv_rows), so it grows and
// shrinks in place, no cell copied and no memory held past the buffers (magma_fwd_kv_resize).
typedef enum { KV_KEYS, KV_VALUES, KV_POOLED, KV_ARRAYS } kv_array;
typedef struct {
    uint8_t *base;
    uint64_t len;
    magma_buf *buf[MAGMA_MAX_LAYERS][KV_ARRAYS];
} kv_cells;

// What one of several sequences holds of its own (magma_fwd_set_seqs): its token
// mixers' states, KV and indexer caches and mask, and the fields that follow them. The selected
// sequence's live in the forward's own fields, which every call reads; its entry here is stale
// until seq_swap stores it.
typedef struct {
    magma_buf *states, *caches, *mask;
    kv_cells kv;
    uint32_t n_pos, qsa_pos, step_n, step_pos;
    uint64_t seq;
    int32_t prev[MAGMA_PLE_MAX_NGRAM];
} fwd_seq;

// magma_fwd_seqs_step's tokens while it encodes: token i is sequence seqs[i]'s, at pos[i]; sel the
// sequence selected before, selected again after each sequence's mixer.
typedef struct {
    uint32_t n, sel;
    const uint32_t *seqs, *tokens;
    uint32_t pos[MAGMA_FWD_MAX_SEQS];
} fwd_multi;

// The byte offsets of pscratch's regions for a number of rows (p_layout; magma_fwd's p).
typedef struct {
    uint64_t slog, spart, sbest;
    uint64_t mcat, mx, mh, mk, mv, mxn, mlo, mbot, minj, mhgate, mik, mimean;
    uint64_t ids, x, h, mix, res;
    uint64_t pemb, inj;
    uint64_t qkv, conv, z, beta, alpha, core;
    uint64_t qfull, k, v, attn;
    uint64_t ik, iq, imean, aspare, iscore;  // aspare: a prompt's Q, K and V products' halves, to the regions' end
    uint64_t logits, eids, ew, eg, eu, ed, sg, su, sd, mm_id;
    uint64_t xn, lo, bot, hgate, pkey, pval;
} fwd_p;

struct magma_fwd {
    const magma_model *m;
    magma_gpu *gpu;
    magma_experts *x;
    stream st;
    queue q;
    uint32_t key_dim, value_dim, conv_dim;
    uint32_t n_ctx, kv_dim;
    dn_layer dn[MAGMA_MAX_LAYERS];  // by layer index, set for the DeltaNet layers
    at_layer at[MAGMA_MAX_LAYER_SLOTS];  // by layer index, set for the attention layers and the MTP layer
    ffn_layer ff[MAGMA_MAX_LAYER_SLOTS];  // the MTP layer at n_layer
    magma_arg output_norm, output;
    magma_dflash *df;  // the drafter fed by the forward (magma_fwd_set_dflash), or NULL
    magma_headscreen *screen;  // the head's codes (magma_fwd_set_screen), or NULL
    uint32_t top;              // the logits of a row the head gives exact with them, 0 for all
    int (*stop)(void *ctx);  // the prompt's check between micro-batches (magma_fwd_set_stop), or NULL
    void *stop_ctx;
    // qwen4exp (q4): the residual is hc streams of n_embd floats, res_len in all; each block sits
    // between a hyper-connection mixer and a combine; the n-gram block on ple_layer. The n-gram table
    // and its convolution stay on the host, as either model's token table (the loader's split): the
    // token's rows are decoded there, the taps widened to f32 into ple_w once.
    int q4;
    uint32_t res_len;
    hc_layer hc[MAGMA_MAX_LAYER_SLOTS];  // qwen4exp, the MTP layer at n_layer
    magma_arg output_hc_norm, output_hc_down, output_hc_up;
    magma_buf *ple_w;
    uint64_t ple_state;  // offset in states of the n-gram convolution's history, [(taps - 1) * dil][res_len]
    int32_t prev[MAGMA_PLE_MAX_NGRAM];  // the tokens before the next, oldest first, -1 for none (magma_ple_rows)
    // A group's n-gram rows (fetch_set), MAGMA_FWD_GROUP micro-batches' at most, ple_n_heads a token.
    uint32_t *prep_rows;
    // A prompt's next group, whose token rows' pages ahead_touch faults in and whose n-gram rows it
    // reads into ple_raw (prep_rows's order, row_bytes each) on ahead_group while the host encodes
    // the group before; waited for before prep_rows or ple_raw changes. ahead_failed and ahead_err:
    // the fetch's first failure, reported by fetch_wait.
    dispatch_group_t ahead_group;
    const uint32_t *fetch_tokens;
    uint32_t fetch_n;
    atomic_uint fetch_next;  // the next token a fetch's thread takes (fetch_tokens)
    qos_class_t fetch_qos;   // the fetch's threads' (ahead_touch)
    uint8_t *ple_raw;
    atomic_int ahead_failed;
    char ahead_err[256];
    // A step's n-gram rows, decoded across the cores from the step's start (ple_launch) into its
    // n-gram embedding and waited for by ple: one token's from ple_rows (ple_start), a step of more
    // tokens' from prep_rows (encode).
    dispatch_group_t ple_group;
    uint32_t ple_rows[MAGMA_PLE_MAX_HEADS], ple_token;
    const uint32_t *ple_src;  // the rows in flight, ple_n of them, row i decoded at ple_dst + i * ple_head_dim
    float *ple_dst;
    uint32_t ple_n;
    int ple_pending;  // ple_launch ran, ple_wait has not
    magma_fwd_ple_time ple_time;  // magma_fwd_ple_waits
    atomic_int ple_failed;
    char ple_err[256];  // the first failure's
    uint64_t states_len, n_kv_max, dense_kv;  // dense_kv: fwd_layout's, where the dense reads stop
    // Speculative steps (magma_fwd_set_step): states holds one window and state of
    // each DeltaNet layer and, for steps of up to n_slot tokens, its tapes. Every launch first folds
    // the pend rows on the tapes into the window and state. A step's then writes the state they
    // leave and its own tokens' rows to the tapes, so magma_fwd_step_keep keeps k of them by
    // setting pend to k, copying nothing; any other launch writes the state after its tokens. What
    // reads the states on the host or in a prompt folds the rows first (settle). Steps and several
    // sequences exclude each other, so pend is 0 with several. step_pos and step_n are the last
    // step's, step_n 0 once kept or when the last call was not a step. canon_len is a checkpoint's
    // bytes: each layer's window and state, then the n-gram history.
    uint32_t n_slot, pend, step_pos, step_n;
    uint64_t canon_len;
    // qwen4exp's raw indexer keys: a pool's are read once, when its last token completes it, so each
    // attention layer keeps the last raw_rows positions' alone, position p's in row p % raw_rows.
    // Invariant: raw_rows is a multiple of the pool, so no pool wraps, and holds a micro-batch and
    // the incomplete pool before it, or it is n_kv_max and nothing wraps.
    uint32_t raw_rows;
    // qwen4exp's steps: the n-gram history and the convolution's window before the last step (ple_pre,
    // ple_bytes on the host) and the step's tokens, from which magma_fwd_step_keep rebuilds both for
    // the kept tokens.
    int32_t step_prev[MAGMA_PLE_MAX_NGRAM];
    uint32_t step_tok[MAGMA_FWD_MAX_STEP];
    uint8_t *ple_pre;
    // io: magma_fwd_token's residual stream (res_len floats), its normed copy (qwen4exp: the head
    // mixer's output), the logits, the argmax's partials and its pick; qwen4exp's n-gram embedding,
    // which the host writes.
    // caches: the attention layers' parts whose size does not follow the context, qwen4exp's ring of
    // raw keys and the 8-bit cache's halves (NULL without either); kv: the cells of every position,
    // kv_rows of them now.
    magma_buf *states, *caches, *mask, *scratch, *route, *io;
    kv_cells kv;
    uint32_t kv_rows;
    uint64_t io_normed, io_logits, io_part, io_best, io_ple;
    // qwen4exp: the indexer's per-layer outputs (at_layer's iq, iscore, ilist); dense keeps the
    // causal mask at every length (magma_fwd_set_dense); qsa_pos the last position encoded sparse,
    // UINT32_MAX for none since the last reset or restore. A sparse row shows at most n_sel cells,
    // the top_k cells of the best pools and the tail of an unfinished pool; qidx (in qsa) holds the
    // flash attention's index lists, an attention chunk's MAGMA_FWD_ATTN_ROWS rows, shared by the layers.
    magma_buf *qsa;
    int dense;
    // The fast mode (magma_fwd_set_fast): the decode's dense products by type (dense_n), its experts by
    // runs (moe).
    int fast;
    // The 8-bit KV cache (magma_fwd_new): qwen4exp's sparse rows read q8_0 blocks, the dense reads,
    // which end before the first sparse position, the halves of the first kv_f16 positions. With
    // kv_v4 the value blocks hold q4_0's 16 levels (MAGMA_KV_V4).
    int kv_q8, kv_v4;
    uint32_t kv_f16;
    uint32_t qsa_pos, n_sel;
    uint64_t qidx;
    uint32_t split;  // magma_fwd_set_split
    // Byte offsets in scratch.
    uint64_t qkv, conv, z, beta, alpha, core;
    uint64_t qfull, k, v, attn, tmp;
    uint64_t ik, imean;                       // qwen4exp's indexer: the raw key, a pool's mean
    uint64_t logits, eg, eu, ed, sg, su, sd;  // the MoE block
    uint64_t runs;                            // a step's experts grouped (magma_k_moe_runs)
    uint64_t glogits;                         // the read-ahead guesses' router logits, one a token
    uint64_t node[MAGMA_FWD_N_NODES];           // magma_fwd_layer's intermediates
    uint64_t pred_norm;                       // the next layer's router input
    // qwen4exp: a mixer's normed streams, bottleneck (the injections after its rank values) and
    // gate; the n-gram block's key, value, gated value and convolution input.
    uint64_t xn, lo, hgate, pkey, pval, pgated, pconv;
    // The batched prompt (magma_fwd_prompt): pscratch holds the token ids and, MAGMA_FWD_UBATCH rows
    // each, the residual stream, the layer's normed input and mixer or MoE output, the residual
    // sum, then one region the DeltaNet, attention and MoE intermediates take in turn; pmask an
    // attention chunk's causal masks (prompt_attention), written on the GPU, as pmask_bytes sizes
    // them. qwen4exp: x holds the hc streams; before
    // the shared region, the n-gram embeddings the host writes before the batch and the injections
    // of the last mixer, which outlive the block between it and its combine; in the attention's
    // region the indexer's raw keys, query heads and pool means, and a chunk's scores; a fourth
    // region holds the mixers' and the n-gram block's intermediates, the n-gram block's gated value
    // over the gate's. A
    // speculative step (magma_fwd_steps) takes the same regions for its n tokens, its dense rows in pmask
    // and, in the shared region, its logits, argmax partials and picks (slog, spart, sbest). After
    // those, the MTP draft's cells of a prompt or of a kept step's tokens take MAGMA_MATVEC_MAX_TOK
    // tokens' rows at a time (mtp_cells, rows_mtp): the input's concatenations, its products, the
    // mixer's normed input, keys and values, qwen4exp's mixer rows, indexer keys and pool means.
    // Two layouts of these regions (p_layout): p_prompt's for MAGMA_FWD_UBATCH rows, p_prompt_len
    // bytes, and p_step's for a step's MAGMA_FWD_MAX_STEP; p is the one in use, in pcur. pscratch
    // holds p_step, and a prompt takes p_prompt in the first p_prompt_len bytes of the area the
    // expert cache lends it, so the decode's cache has them; nothing a
    // prompt leaves there is read after it. p_held: pscratch holds p_prompt, for prompts and steps
    // alike, as a cache that holds every expert lends no area (magma_fwd_hold_prompt).
    magma_buf *pscratch, *pmask, *pcur;
    fwd_p p, p_prompt, p_step;
    uint64_t p_prompt_len;
    int p_held;
    // qwen4exp's prompt in groups: what a micro-batch carries from layer to layer
    // and, within a MoE layer, from its routes to its products and from its products (ed, sd: the
    // routed experts' and the shared one's, which a layer's staging rounds over the whole group fill
    // before any combine) to its combine, x to sd at these offsets in a unit's block of unit_len
    // bytes (0 for other models). area, lent by the expert cache for the prompt
    // (magma_experts_lend_area), holds the prompt's p_prompt regions unless p_held, whose last bytes
    // are the first micro-batch's ed, then the later ones' ed, ed_len bytes each; from unit_base the
    // routes, every micro-batch's ids and then their weights, eids_len and ew_len bytes each (the
    // mixers' regions of pscratch overlap the MoE block's), then group - 1 unit blocks; the first
    // micro-batch keeps p_prompt's other regions. So a group's ids and products lie as one run of
    // rows (prompt_whole). A unit's pemb, dead past the n-gram layer, holds its drafter captures' sum
    // (group_fits). group 1 outside a prompt or when its units have no area; area NULL outside a
    // prompt or when none was lent.
    struct {
        uint64_t x, h, mix, pemb, inj, sd;
    } u;
    uint64_t unit_len, eids_len, ew_len, ed_len, unit_base;
    magma_buf *area;
    uint32_t group;
    // With staging slots (a cache that lacks experts): a batched layer's experts and those it
    // stages, n_expert each, and the batch's routes to each expert; all NULL when the cache holds
    // every expert.
    int32_t *uni, *rest;
    uint32_t *seen;
    // The guess of what each layer stages in the prompt's next micro-batch: what it staged in this
    // one, n_guess[il] experts at guess[il * a set's most slots], most routed first, with their routes
    // in guess_routes and that micro-batch's tokens in guess_tok[il] (a layer's guess is replaced
    // when the layer runs, so the layers past it still hold the micro-batch before); none before a
    // prompt's first micro-batch; guess_key, n_expert, sorts them. stage_busy is the staging sets the
    // products encoded last read, bit s for set s, none once their batch has ended: until then the
    // other sets may be written once the segments before the last committed one have ended, and
    // those sets only after the products' own segment. stage_short is 1 once a layer of the prompt needed a second
    // staging round: the cache then lends the sets more slots (prompt_run).
    int32_t *guess;
    uint32_t *guess_routes, *n_guess, *guess_tok;  // guess_tok follows n_guess in one block
    uint64_t *guess_key;
    uint32_t stage_busy;
    int stage_short;
    // The tokens of the prompt's last group while it runs, 0 otherwise: each layer's staged experts
    // take cache slots from the earlier layers' fewest routed (prompt_admit, magma_experts_take), so
    // the decode starts on them. Only the last, since a later group would read the earlier layers'
    // experts again.
    uint32_t take;
    // Per layer in route: ids and weights of the routing, of the next-layer prediction and of the
    // read-ahead guess (route_slot); after all layers' routes, each layer's MoE input as f16
    // (magma_fwd_router_input).
    uint64_t route_stride, router_in, router_in_stride;
    uint8_t routed[MAGMA_MAX_LAYER_SLOTS], predicted[MAGMA_MAX_LAYER_SLOTS];  // set when encoded, the MTP layer at n_layer
    int router_inputs;
    // The batched prompt's (magma_fwd_keep_prompt_inputs): layer il's kept rows at
    // il * kept_rows * n_embd halves, the token at kept_from + k * kept_every in row k; its routes in
    // kept_ids at il * kept_rows * kept_every * n_expert_used, every token's. Both NULL when off.
    magma_buf *kept, *kept_ids;
    uint32_t kept_every, kept_rows, kept_from;
    uint32_t n_pos;  // magma_fwd_position
    // A reset's or restore's number, from seq_ctr, which counts them over every sequence: a
    // checkpoint is valid only within its own, so only on the sequence it was saved from.
    uint64_t seq, seq_ctr;
    // Several sequences (magma_fwd_set_seqs): n_seqs of them, cur the selected one; multi set while
    // magma_fwd_seqs_step encodes.
    fwd_seq seqs[MAGMA_FWD_MAX_SEQS];
    uint32_t n_seqs, cur;
    const fwd_multi *multi;
    int profile;
    magma_fwd_seg seg[MAGMA_BATCH_MAX_SEGMENTS];  // the kinds of the token's segments, when profiling
    uint32_t n_seg;
    magma_fwd_prompt_time pt;  // magma_fwd_prompt_times
    double pt_end;             // the prompt's last ended batch's end on the GPU (magma_gpu_now), 0 before one
    int pt_start;              // the next ended batch is a micro-batch's first
    // The read-ahead's fitted guess (magma_fwd_set_ahead_fit): layer il's matrix for layer il + 1's
    // experts at il * ahead_fit_stride, each padded with zeros to what the matrix kernel reads;
    // NULL without one, the guess then the next layer's router.
    magma_buf *ahead_fit;
    uint64_t ahead_fit_stride;
    // The routers' BF16 copies (routers_bf16), layer il's at il * router16_stride
    // and bound in ff[il].router, their tensors with the BF16 type (a layer whose router is not
    // copied keeps a zeroed one); NULL when no router is copied. router_rounded counts the values
    // the copies do not hold exactly.
    magma_buf *router16;
    magma_tensor *router16_t;
    uint64_t router16_stride, router_rounded;
    // The MTP draft (magma_fwd_set_mtp): its layer's tensors copied into mtp_w, each at mtp_off[i]
    // (m->mtp_tensors order) and padded to what the matrix kernels read; its layer's arguments in
    // at[n_layer], ff[n_layer] and (qwen4exp) hc[n_layer]; in mtp_io its KV cache (at[n_layer];
    // qwen4exp also its indexer's caches and outputs), its mask (n_kv_max halves the host writes,
    // cells 0 to mtp_vis - 1 shown), the identity slot table of its experts, its input h, the
    // concatenated normed embedding and h (qwen4exp one pair per hc stream), its residual stream
    // (qwen4exp its hc streams), its normed state, logits, the argmax's partials and pick, and
    // mtp_rows: qwen35moe's prompt micro-batch's trunk states after the output norm in rows 1 to n,
    // row 0 the one before the batch's first token (qwen4exp row 0 alone, the batch's own rows
    // read where the batch left them). mtp_emb holds the embedding rows the host decodes,
    // MAGMA_FWD_UBATCH rows, position p's in row p modulo their count, so a batch's cells (a
    // micro-batch at most) never share one. Its routing is route's slot n_layer. Cells 0 to
    // mtp_done - 1 hold the current sequence's tokens; mtp_src says where the trunk's state at
    // n_pos - 1 is, the h of a draft or prompt at n_pos.
    magma_buf *mtp_w, *mtp_io;
    mtp_source mtp_src;
    uint64_t *mtp_off;
    magma_arg mtp_eh_proj, mtp_enorm, mtp_hnorm, mtp_head_norm, mtp_pool[MAGMA_N_PROJ];
    magma_arg mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up;
    uint64_t mtp_mask, mtp_table, mtp_h, mtp_cat, mtp_x, mtp_normed, mtp_logits, mtp_part, mtp_best, mtp_rows, mtp_emb;
    uint32_t mtp_vis, mtp_done, mtp_head;  // mtp_head: the draft head's rows, the output matrix's first
    uint32_t prompt_last;  // the last prompt micro-batch's tokens, whose states magma_fwd_prompt_hidden reads
};
// The MTP layer's arguments and routing sit at index n_layer, which read_hparams allows up to
// MAGMA_MAX_LAYERS: every array magma_fwd_mtp indexes by layer needs that slot.
#define FWD_SLOTS(a) (sizeof ((struct magma_fwd *)0)->a / sizeof ((struct magma_fwd *)0)->a[0])
_Static_assert(FWD_SLOTS(at) > MAGMA_MAX_LAYERS && FWD_SLOTS(ff) > MAGMA_MAX_LAYERS && FWD_SLOTS(routed) > MAGMA_MAX_LAYERS,
               "the MTP layer at n_layer = MAGMA_MAX_LAYERS needs a slot in at, ff and routed");

static uint64_t align_up(uint64_t n) { return (n + ALIGN - 1) / ALIGN * ALIGN; }
static uint64_t region_up(uint64_t n) { return (n + REGION_ALIGN - 1) / REGION_ALIGN * REGION_ALIGN; }

// Reserves `bytes` bytes at *at, returning their offset: every region starts and ends on
// REGION_ALIGN, so a layout's whole length does too and a layout placed after another stays aligned.
static uint64_t take_bytes(uint64_t *at, uint64_t bytes) {
    const uint64_t off = region_up(*at);
    *at = off + region_up(bytes);
    return off;
}

// Reserves `floats` floats at *at, returning their offset.
static uint64_t take(uint64_t *at, uint64_t floats) { return take_bytes(at, floats * sizeof(float)); }

// Bytes of a DeltaNet layer's window ([d_conv - 1][conv_dim]) and state, and of qwen4exp's n-gram
// convolution history.
static uint64_t conv_bytes(const magma_fwd *f) {
    return (uint64_t)(f->m->hp.ssm_d_conv - 1) * f->conv_dim * sizeof(float);
}
static uint64_t state_bytes(const magma_fwd *f) {
    const magma_hparams *hp = &f->m->hp;
    return (uint64_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * sizeof(float);
}
static uint64_t ple_bytes(const magma_fwd *f) {
    const magma_hparams *hp = &f->m->hp;
    return f->q4 && hp->ple_layer >= 0 ? (uint64_t)(hp->ple_conv - 1) * hp->ple_ngram * f->res_len * sizeof(float) : 0;
}

uint64_t magma_model_key(const magma_model *m) {
    const magma_tensor *r = m->layers[1].router;
    return magma_fnv64(magma_tensor_data(m, r), r->size < MAGMA_AHEAD_FIT_KEY_BYTES ? r->size : MAGMA_AHEAD_FIT_KEY_BYTES);
}

// Lays out states: each DeltaNet layer's window and state, the n-gram history, then for steps of
// up to slots tokens (slots > 1) each layer's tapes of slots rows; returns its bytes.
static uint64_t layout_states(magma_fwd *f, uint32_t slots) {
    const magma_hparams *hp = &f->m->hp;
    uint64_t len = 0;
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        if (f->m->layers[il].kind != MAGMA_LAYER_DELTANET) continue;
        f->dn[il].conv_state.offset = take_bytes(&len, conv_bytes(f));
        f->dn[il].state.offset = take_bytes(&len, state_bytes(f));
    }
    if (ple_bytes(f)) f->ple_state = take_bytes(&len, ple_bytes(f));
    const uint64_t dn_row = (uint64_t)MAGMA_DN_TAPE_ROW(hp->ssm_dt_rank, hp->ssm_d_state) * sizeof(float);
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        dn_layer *D = &f->dn[il];
        D->conv_tape.offset = D->dn_tape.offset = 0;
        if (slots < 2 || f->m->layers[il].kind != MAGMA_LAYER_DELTANET) continue;
        D->conv_tape.offset = take_bytes(&len, (uint64_t)slots * f->conv_dim * sizeof(float));
        D->dn_tape.offset = take_bytes(&len, slots * dn_row);
    }
    return len;
}

static magma_arg arg_at(magma_arg a, uint64_t offset) {
    a.offset += offset;
    return a;
}

static int bind(const magma_fwd *f, const magma_weights *w, const magma_tensor *t, int f32_only, magma_arg *a, char *err,
                size_t err_len) {
    // The convolution, gate and norm kernels read f32 vectors; the products decode their weights.
    if (f32_only && t->type != MAGMA_T_F32) {
        magma_errf(err, err_len, "%.*s: type %u, the kernels read f32", (int)t->name.len, t->name.ptr, t->type);
        return -1;
    }
    if (magma_weights_arg(w, f->m, t, a) != 0) {
        magma_errf(err, err_len, "%.*s is not bound", (int)t->name.len, t->name.ptr);
        return -1;
    }
    return 0;
}

// A row of t's bytes at src decoded into dst, the row's ne[0] floats.
static int decode_bytes(const magma_tensor *t, const uint8_t *src, float *dst, char *err, size_t err_len) {
    if (magma_dequant(t->type, src, dst, (uint64_t)t->ne[0]) == 0) return 0;
    magma_errf(err, err_len, "%.*s: type %u does not decode", (int)t->name.len, t->name.ptr, t->type);
    return -1;
}

static float *arg_host(magma_arg a) { return (float *)((uint8_t *)magma_buf_ptr(a.buf) + a.offset); }

// Token `token`'s embedding row, decoded from the table's mapping into each of the `streams` streams
// of n_embd floats at dst. The token table stays on the host (the loader's split).
static int embed(const magma_fwd *f, uint32_t token, uint32_t streams, float *dst, char *err, size_t err_len) {
    const magma_model *m = f->m;
    const magma_tensor *E = m->tok_embd;
    const uint32_t n = m->hp.n_embd;
    if (decode_bytes(E, magma_tensor_data(m, E) + token * magma_tensor_row_bytes(E), dst, err, err_len)) return -1;
    for (uint32_t s = 1; s < streams; s++) memcpy(dst + (size_t)s * n, dst, n * sizeof(float));
    return 0;
}

// Rows the host decodes for n_tok tokens, a call of row a token across the cores (dispatch_apply_f).
typedef struct {
    const magma_fwd *f;
    const uint32_t *tokens;
    uint32_t streams;  // embed_rows: the streams each token's row fills
    uint32_t first;    // ple_decode: the tokens' first row in ple_raw, in tokens
    float *dst;
    atomic_int failed;
    char err[256];  // the first failure's
} host_job;

static void host_failed(host_job *J, const char *err) {
    if (!atomic_exchange(&J->failed, 1)) memcpy(J->err, err, sizeof J->err);
}

static int host_rows(host_job *J, uint32_t n_tok, void (*row)(void *ctx, size_t t), char *err, size_t err_len) {
    atomic_init(&J->failed, 0);
    dispatch_apply_f(n_tok, DISPATCH_APPLY_AUTO, J, row);
    if (!atomic_load(&J->failed)) return 0;
    magma_errf(err, err_len, "%s", J->err);
    return -1;
}

static void embed_token(void *ctx, size_t t) {
    host_job *J = ctx;
    char err[sizeof J->err];
    if (embed(J->f, J->tokens[t], J->streams, J->dst + t * J->streams * J->f->m->hp.n_embd, err, sizeof err))
        host_failed(J, err);
}

// The n_tok tokens' embedding rows (embed), back to back at dst.
static int embed_rows(const magma_fwd *f, const uint32_t *tokens, uint32_t n_tok, uint32_t streams, float *dst,
                      char *err, size_t err_len) {
    host_job J = {.f = f, .tokens = tokens, .streams = streams, .dst = dst};
    return host_rows(&J, n_tok, embed_token, err, err_len);
}

// The n-gram table's rows are read from its file, uncached, and never through the mapping: a
// mapped row faulted in about 29 KB of the SSD around its 72 bytes, 0.41 to 0.63 MB a generated
// token, 2.1 to 3.4 GB an 8K prompt, while its hash spreads a token's 16
// rows across 11.5 GB, so the neighbours a fault brought in were rarely wanted. A direct read
// takes the 4 KiB block holding the row, two when it crosses a block's end. The token table stays
// mapped: a prompt's tokens repeat, and the file cache keeps the frequent rows that a step's first
// dispatch waits on. PLE_ROW_MAX bounds a row (IQ4_NL's 72 bytes at 128 values; F32's 512), and
// PLE_BOUNCE its read, magma_read_aligned_bytes of a row up to a block.
#define PLE_ROW_MAX 1024
#define PLE_BOUNCE (3 * MAGMA_READ_BLOCK)

static int read_ple_row(const magma_model *m, uint64_t row, uint8_t *raw, char *err, size_t err_len) {
    const magma_tensor *t = m->ple_embd;
    const magma_gguf *g = magma_tensor_file(m, t);
    const uint64_t len = magma_tensor_row_bytes(t);
    _Alignas(MAGMA_READ_PAGE) uint8_t bounce[PLE_BOUNCE];
    const int e = magma_read_aligned(g->fd, raw, len, g->data_start + t->offset + row * len, bounce);
    if (!e) return 0;
    magma_errf(err, err_len, "n-gram row %llu: %s", (unsigned long long)row, strerror(e));
    return -1;
}

// qwen4exp's n-gram convolution taps, [res_len][ple_conv] as the loader shapes ple_conv1d, widened
// to the f32 that magma_k_ple_conv reads.
static uint64_t ple_taps_bytes(const magma_fwd *f) {
    const magma_hparams *hp = &f->m->hp;
    return f->q4 && hp->ple_layer >= 0 ? (uint64_t)hp->ple_conv * f->res_len * sizeof(float) : 0;
}

static int ple_taps(magma_fwd *f, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const magma_tensor *t = f->m->layers[hp->ple_layer].ple_conv1d;
    const uint64_t n = ple_taps_bytes(f) / sizeof(float);
    if (!(f->ple_w = magma_buf_new(f->gpu, n * sizeof(float)))) {
        magma_errf(err, err_len, "cannot allocate %llu bytes of n-gram taps", (unsigned long long)(n * sizeof(float)));
        return -1;
    }
    if (magma_dequant(t->type, magma_tensor_data(f->m, t), magma_buf_ptr(f->ple_w), n) != 0) {
        magma_errf(err, err_len, "%.*s: type %u does not decode", (int)t->name.len, t->name.ptr, t->type);
        return -1;
    }
    return 0;
}

// The n-gram table's direct reads (read_ple_row): its file uncached, a row within the stack
// buffers, ple_raw and prep_rows for a group's rows. F_NOCACHE marks the descriptor, not the file:
// the mapping keeps its cache, and the model's descriptor, when the table is in the model's file,
// is the expert reads' too, already uncached (magma_experts_new).
static int ple_reads(magma_fwd *f, char *err, size_t err_len) {
    const magma_model *m = f->m;
    const magma_gguf *g = magma_tensor_file(m, m->ple_embd);
    const uint64_t len = magma_tensor_row_bytes(m->ple_embd);
    if (len > PLE_ROW_MAX) {  // ple_head's and read_ple_row's stack buffers
        magma_errf(err, err_len, "n-gram rows of %llu bytes, more than %d", (unsigned long long)len, PLE_ROW_MAX);
        return -1;
    }
    if (fcntl(g->fd, F_NOCACHE, 1) == -1) {
        magma_errf(err, err_len, "n-gram table: F_NOCACHE: %s", strerror(errno));
        return -1;
    }
    const uint64_t rows = (uint64_t)MAGMA_FWD_GROUP * MAGMA_FWD_UBATCH * m->hp.ple_n_heads, raw = rows * len;
    f->ple_raw = malloc(raw);
    f->prep_rows = malloc(rows * sizeof *f->prep_rows);
    if (!f->ple_raw || !f->prep_rows) {
        magma_errf(err, err_len, "cannot allocate %llu bytes of n-gram rows",
                   (unsigned long long)(raw + rows * sizeof *f->prep_rows));
        return -1;
    }
    return 0;
}

// Layer il's part k of route: 0 and 1 the routing's ids and weights, [n][n_expert_used] for a
// forward of n tokens (MAGMA_FWD_MAX_STEP at most), 2 and 3 the next-layer prediction's
// (magma_fwd_layer's predict), 4 and 5 the guesses of the next layer's experts that streaming reads
// ahead (magma_fwd_moe), one a token, as many tokens as the routing's.
enum { ROUTE_PARTS = 6 };
static magma_arg route_slot(const magma_fwd *f, uint32_t il, int k) {
    return (magma_arg){f->route, il * f->route_stride + (uint64_t)k * (f->route_stride / ROUTE_PARTS)};
}

static void stream_fail(stream *st, const char *err) {
    snprintf(st->err, sizeof st->err, "%s", err);
    atomic_store(&st->failed, 1);
}


// Puts the calling thread in the time-constraint class, or back in the standard one. A sleep of the
// standard class ended 230 to 255 us after its timer on the M1 Pro, at the default and at the user
// interactive QoS alike, a third of a layer's GPU time; in the time-constraint class 2 to 5 us.
// The figures say: a layer's work comes about every
// 750 us, takes the thread up to 150 us of spin and its loads, and is worth nothing 300 us late.
static int service_class(const stream *st, int timed) {
    const thread_act_t self = pthread_mach_thread_np(pthread_self());
    if (!timed) {
        thread_standard_policy_data_t std = {0};
        return thread_policy_set(self, THREAD_STANDARD_POLICY, (thread_policy_t)&std, THREAD_STANDARD_POLICY_COUNT) ==
                       KERN_SUCCESS
                   ? 0
                   : -1;
    }
    const double us = st->ticks_per_s * 1e-6;
    thread_time_constraint_policy_data_t tc = {.period = (uint32_t)(750 * us),
                                               .computation = (uint32_t)(150 * us),
                                               .constraint = (uint32_t)(300 * us),
                                               .preemptible = 1};
    return thread_policy_set(self, THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&tc,
                             THREAD_TIME_CONSTRAINT_POLICY_COUNT) == KERN_SUCCESS
               ? 0
               : -1;
}

// The service's wait for the GPU to reach pause v. Spinning on the
// fence for the whole wait, the default (spin negative), costs a core for as long as a token runs.
// With spin 0 or more the service sleeps until spin seconds before the time it expects the pause,
// and spins from there. *expect is that
// time for this layer and this number of tokens, counted from from (the release of the layer
// before, the arming for layer 0): the last one seen while spinning, the only way to see it, taken
// at once when shorter and by a quarter of the difference when longer. A wake that finds the pause
// reached came late by a time nobody saw, so the layer's next wait spins all the way and measures
// again. A late wake costs the GPU's time and never a result: the GPU spins until the release.
// With spin negative neither the clock nor *expect is touched, and from is not read.
// Returns -1 when the forward is being freed.
#define PAUSE_SLEEP_MIN 100e-6  // a shorter sleep saves less than its wake costs
static int pause_wait(stream *st, uint32_t v, double from, double *expect, double spin) {
    if (spin < 0) {
        while (magma_fence_reached(st->fence) < v)
            if (atomic_load_explicit(&st->stop, memory_order_relaxed)) return -1;
        return 0;
    }
    int slept = 0;
    if (*expect > 0) {
        const double left = from + *expect - spin - now();
        if (left >= PAUSE_SLEEP_MIN && magma_fence_reached(st->fence) < v) {
            const uint64_t due = mach_absolute_time() + (uint64_t)(left * st->ticks_per_s);
            mach_wait_until(due);
            const uint64_t woke = mach_absolute_time();
            slept = 1;
            atomic_fetch_add_explicit(&st->slept, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&st->over_ticks, woke > due ? woke - due : 0, memory_order_relaxed);
        }
    }
    if (magma_fence_reached(st->fence) >= v) {
        // Without a sleep the GPU was ahead of the service (a read, a read-ahead): nothing seen.
        if (slept) {
            *expect = 0;
            atomic_fetch_add_explicit(&st->late, 1, memory_order_relaxed);
        }
        return 0;
    }
    while (magma_fence_reached(st->fence) < v)
        if (atomic_load_explicit(&st->stop, memory_order_relaxed)) return -1;
    const double seen = now() - from;
    *expect = *expect <= 0 || seen < *expect ? seen : *expect + 0.25 * (seen - *expect);
    return 0;
}

// A step's guesses, n_tok rows of nu ids each most likely first, as one list without repeats:
// the experts more rows name first, then those named at a better place in some row,
// then those named first. Returns the list's length, at most n_tok * nu <= MAGMA_CACHE_MAX_STEP.
static uint32_t guess_union(const int32_t *g, uint32_t n_tok, uint32_t nu, int32_t *out) {
    uint8_t votes[MAGMA_CACHE_MAX_STEP], best[MAGMA_CACHE_MAX_STEP];
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_tok * nu; i++) {
        uint32_t j = 0;
        while (j < n && out[j] != g[i]) j++;
        if (j == n) {
            out[n] = g[i];
            votes[n] = 0;
            best[n++] = (uint8_t)(i % nu);
        }
        votes[j]++;
        if (i % nu < best[j]) best[j] = (uint8_t)(i % nu);
    }
    // Insertion sort, stable, so ties keep the order of first naming.
    for (uint32_t i = 1; i < n; i++) {
        const int32_t id = out[i];
        const uint8_t v = votes[i], r = best[i];
        uint32_t j = i;
        for (; j > 0 && (votes[j - 1] < v || (votes[j - 1] == v && best[j - 1] > r)); j--) {
            out[j] = out[j - 1];
            votes[j] = votes[j - 1];
            best[j] = best[j - 1];
        }
        out[j] = id;
        votes[j] = v;
        best[j] = r;
    }
    return n;
}

static int is_exl3(const magma_fwd *f, uint32_t il);

// Waits for each pause of each armed token, loads the layer's experts and lets the GPU go on; with
// ahead on, then reads the next layer's guessed experts (a step's: the union of its tokens') while
// the GPU runs this layer's MoE block and the next layer's mixer, the only layer's experts in use
// being this one's, which the guess leaves alone. In a split layer it names the misses first and
// lets the GPU start on the experts the cache held while it reads them. It releases every pause it
// reaches even after a failure, or the GPU would spin for ever; the failure stops the forward
// instead (magma_fwd_stream_status).
static void *stream_service(void *arg) {
    magma_fwd *f = arg;
    stream *st = &f->st;
    const uint32_t n_layer = f->m->hp.n_layer, nu = f->m->hp.n_expert_used;
    const uint8_t *route = magma_buf_ptr(f->route);
    uint64_t served = 0;
    int timed = 0;  // this thread is in the time-constraint class
    for (;;) {
        pthread_mutex_lock(&st->lock);
        // A queued forward waits here until its feed, the GPU's work before it then free of the spin below.
        while (st->opened == served && !atomic_load(&st->stop)) pthread_cond_wait(&st->cond, &st->lock);
        const stream_fwd fw = st->ring[served % STREAM_RING];
        const uint32_t base = fw.base, n_tok = fw.n_tok, ahead = fw.ahead;
        const int stop = atomic_load(&st->stop);
        double spin = st->spin;
        pthread_mutex_unlock(&st->lock);
        // Woken by magma_fwd_free: no batch is in flight, so no pause is left to release.
        if (stop) return NULL;
        // Sleeping needs the class; where the system refuses it the service spins as without it.
        if ((spin >= 0) != timed && service_class(st, spin >= 0) == 0) timed = spin >= 0;
        if (!timed) spin = -1.0;
        double *const expect = st->expect + (size_t)n_tok * n_layer;
        double from = spin >= 0 ? now() : 0.0;
        for (uint32_t il = 0; il < n_layer; il++) {
            const uint32_t v = base + FENCE_STRIDE * il + 1;
            if (pause_wait(st, v, from, &expect[il], spin) != 0) return NULL;
            char err[512];
            // One read of the route into seen: magma_fwd_stream_status compares it with what the
            // batch ended with, and the union below must not see a value change under it.
            int32_t *const seen = st->seen + (size_t)il * MAGMA_FWD_MAX_STEP * nu;
            memcpy(seen, route + route_slot(f, il, 0).offset, (size_t)n_tok * nu * sizeof *seen);
            const int32_t *ids = seen;
            // A step's tokens share experts: the union, in the order the tokens name them.
            int32_t uni[MAGMA_CACHE_MAX_STEP];
            uint32_t n_uni = nu;
            if (n_tok > 1) {
                uint8_t used[MAGMA_CACHE_MAX_STEP];  // the tokens naming uni[j]: a token names an expert once
                n_uni = 0;
                for (uint32_t i = 0; i < n_tok * nu; i++) {
                    uint32_t j = 0;
                    while (j < n_uni && uni[j] != ids[i]) j++;
                    if (j == n_uni) {
                        uni[n_uni] = ids[i];
                        used[n_uni++] = 0;
                    }
                    used[j]++;
                }
                // The router names distinct experts a token, so used[j] <= n_tok <= MAGMA_FWD_MAX_STEP;
                // a route that repeated one (a bug elsewhere) must not write past share.
                for (uint32_t j = 0; j < n_uni; j++)
                    if (used[j] <= n_tok) st->share[used[j]]++;
                st->share_layers++;
                st->share_tokens += n_tok;
                ids = uni;
            }
            magma_cache_miss miss[MAGMA_CACHE_MAX_STEP];
            int n_miss = 0;
            if (!atomic_load(&st->failed) && (n_miss = magma_experts_step(f->x, il, ids, n_uni, miss, err, sizeof err)) < 0)
                stream_fail(st, err);
            if (fw.split && is_exl3(f, il)) {
                // The table as the first launches read it, the misses' slots out: those are not read
                // yet. Then the misses' pairs, one an entry, for the launches after the reads.
                int32_t *const masked = magma_buf_ptr(st->split_buf);
                magma_moe_runs *const head = (magma_moe_runs *)((uint8_t *)masked + st->split_list);
                magma_moe_run *const entry = (magma_moe_run *)(head + 1);
                const magma_arg table = magma_experts_table(f->x, il);
                memcpy(masked, (const uint8_t *)magma_buf_ptr(table.buf) + table.offset,
                       (size_t)f->m->hp.n_expert * sizeof *masked);
                uint32_t n_late = 0;
                if (n_miss > 0) {
                    for (int i = 0; i < n_miss; i++) masked[miss[i].expert] = -1;
                    for (uint32_t i = 0; i < n_tok * nu; i++)
                        if (masked[seen[i]] == -1)
                            entry[n_late++] = (magma_moe_run){.expert = seen[i], .n = 1, .at = {(int32_t)i}};
                }
                head->first[0] = 0;
                for (int d = 0; d < 2; d++) {
                    head->grid[d][0][0] = (d ? f->m->hp.n_embd : f->m->hp.n_ff_exp) / MAGMA_EXL3_ROWS;
                    head->grid[d][0][1] = n_late;
                    head->grid[d][0][2] = 1;
                }
                if (n_miss > 0) {
                    // A release store, as the last one below: the table and the list reach memory first.
                    magma_fence_release(st->fence, v + 1);
                    st->split_waits++;
                    st->split_pairs += n_late;
                }
            }
            if (n_miss > 0 && magma_experts_read(f->x, il, miss, (uint32_t)n_miss, err, sizeof err) != 0)
                stream_fail(st, err);
            // Copied before the release: the next token's batch may overwrite them once this one ends.
            int32_t keep[MAGMA_CACHE_MAX_STEP], guess[MAGMA_CACHE_MAX_STEP];
            const int guessing = ahead > 0 && il + 1 < n_layer;
            uint32_t n_guess = nu;
            if (guessing) {
                memcpy(keep, ids, n_uni * sizeof *keep);
                const int32_t *g = (const int32_t *)(route + route_slot(f, il, 4).offset);
                if (n_tok > 1) n_guess = guess_union(g, n_tok, nu, guess);
                else memcpy(guess, g, nu * sizeof *guess);  // most likely first
            }
            // A release store: the slices and the slot table reach memory before the GPU reads them.
            magma_fence_release(st->fence, v + FENCE_STRIDE - 1);
            if (spin >= 0) from = now();
            if (guessing && !atomic_load(&st->failed)) {
                if (magma_experts_prefetch(f->x, il + 1, guess, n_guess, ahead, il, keep, n_uni, err, sizeof err) < 0)
                    stream_fail(st, err);
                else if (magma_fence_reached(st->fence) >= v + FENCE_STRIDE)
                    atomic_fetch_add_explicit(&st->overran, 1, memory_order_relaxed);
            }
        }
        served++;
        atomic_store_explicit(&st->done, served, memory_order_release);  // seen is whole for this forward
    }
}

int magma_fwd_stream(magma_fwd *f, char *err, size_t err_len) {
    stream *st = &f->st;
    if (st->on) return 0;
    st->fence = magma_fence_new(f->gpu);
    if (!st->fence) {
        magma_errf(err, err_len, "streaming: no fence");
        return -1;
    }
    st->next = 0;
    atomic_init(&st->stop, 0);
    atomic_init(&st->failed, 0);
    atomic_init(&st->slept, 0);
    atomic_init(&st->late, 0);
    atomic_init(&st->over_ticks, 0);
    st->spin = MAGMA_FWD_PAUSE_SPIN_DEFAULT;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    st->ticks_per_s = 1e9 * tb.denom / tb.numer;
    atomic_init(&st->done, 0);
    st->checked = 0;
    st->expect = calloc((size_t)(MAGMA_FWD_MAX_STEP + 1) * f->m->hp.n_layer, sizeof *st->expect);
    st->seen = calloc((size_t)MAGMA_FWD_MAX_STEP * f->m->hp.n_expert_used * f->m->hp.n_layer, sizeof *st->seen);
    st->split_list = align_up((uint64_t)f->m->hp.n_expert * sizeof(int32_t));
    st->split_buf = magma_buf_new(f->gpu, st->split_list + magma_k_moe_runs_bytes());
    st->split = 0;  // magma_fwd_set_pause_split
    st->token_split = 0;
    st->split_waits = st->split_pairs = 0;
    if (!st->expect || !st->seen || !st->split_buf) {
        free(st->expect);
        free(st->seen);
        if (st->split_buf) magma_buf_free(st->split_buf);
        magma_fence_free(st->fence);
        magma_errf(err, err_len, "streaming: out of memory");
        return -1;
    }
    if (pthread_mutex_init(&st->lock, NULL) != 0) {
        free(st->expect);
        free(st->seen);
        magma_buf_free(st->split_buf);
        magma_fence_free(st->fence);
        magma_errf(err, err_len, "streaming: no mutex");
        return -1;
    }
    if (pthread_cond_init(&st->cond, NULL) != 0) {
        pthread_mutex_destroy(&st->lock);
        free(st->expect);
        free(st->seen);
        magma_buf_free(st->split_buf);
        magma_fence_free(st->fence);
        magma_errf(err, err_len, "streaming: no condition variable");
        return -1;
    }
    if (pthread_create(&st->thread, NULL, stream_service, f) != 0) {
        pthread_cond_destroy(&st->cond);
        pthread_mutex_destroy(&st->lock);
        free(st->expect);
        free(st->seen);
        magma_buf_free(st->split_buf);
        magma_fence_free(st->fence);
        magma_errf(err, err_len, "streaming: no service thread");
        return -1;
    }
    st->on = 1;
    return 0;
}

int magma_fwd_streaming(const magma_fwd *f) { return f->st.on; }

magma_experts *magma_fwd_experts(const magma_fwd *f) { return f->x; }

// The ids each pause of forward k, the k-th armed, served against those its route holds now,
// once the service has served it whole and before the next forward's routes overwrite
// the slots: with streaming on nothing else writes them (the MTP layer has its own), so the check may
// wait for the next forward's call, and a queued forward's feed runs it before the release
// (magma_fwd_queue_feed). A difference means the service read the route before moe_route's stores
// reached the CPU, or before moe_route ran (a timed batch's encoders out of order did so): it
// loaded experts the batch did not use, whose products then read as zeros, so it is an error,
// reported before the failures it may have caused (a step's repeated expert, say).
static int stream_check(magma_fwd *f, uint64_t k, char *err, size_t err_len) {
    stream *st = &f->st;
    if (k == 0 || k <= st->checked || atomic_load_explicit(&st->done, memory_order_acquire) < k) return 0;
    st->checked = k;
    const uint32_t nu = f->m->hp.n_expert_used, n_ids = f->st.ring[(k - 1) % STREAM_RING].n_tok * nu;
    const uint8_t *route = magma_buf_ptr(f->route);
    for (uint32_t il = 0; il < f->m->hp.n_layer; il++) {
        const int32_t *seen = st->seen + (size_t)il * MAGMA_FWD_MAX_STEP * nu;
        const int32_t *now = (const int32_t *)(route + route_slot(f, il, 0).offset);
        uint32_t n_diff = 0;
        for (uint32_t i = 0; i < n_ids; i++) n_diff += seen[i] != now[i];
        if (n_diff) {
            magma_errf(err, err_len,
                       "streaming: layer %u's pause served %u of %u expert ids the route no longer holds: the "
                       "service read them before moe_route's stores reached it",
                       il, n_diff, n_ids);
            return -1;
        }
    }
    return 0;
}

int magma_fwd_stream_status(magma_fwd *f, char *err, size_t err_len) {
    stream *st = &f->st;
    if (!st->on) return 0;
    // The last armed forward, or with a queued one awaiting its token the one before.
    if (stream_check(f, st->armed - (f->q.pending ? 1 : 0), err, err_len)) return -1;
    if (atomic_load(&st->failed)) {
        magma_errf(err, err_len, "streaming: %s", st->err);
        return -1;
    }
    if (st->broken) {
        magma_errf(err, err_len, "streaming: stopped after a token that failed to encode");
        return -1;
    }
    return 0;
}

// The bytes of each GPU buffer magma_fwd_new makes (fwd_layout), the order of its error message.
typedef struct {
    uint64_t states, caches, mask, scratch, route, io, p, pmask, qsa;
    uint64_t kv;  // kv_cells' buffers over the whole context
} fwd_lens;

static uint64_t fwd_lens_sum(const fwd_lens *l) {
    return l->states + l->caches + l->mask + l->scratch + l->route + l->io + l->p + l->pmask + l->qsa + l->kv;
}

// The KV cache that grows (kv_cells). rows are positions, whole blocks of KV_BLOCK_BATCH.

static uint32_t kv_rows_of(const magma_fwd *f, uint32_t positions) {
    const uint64_t rows = ((uint64_t)positions + KV_BLOCK_BATCH - 1) / KV_BLOCK_BATCH * KV_BLOCK_BATCH;
    return (uint32_t)(rows < f->n_kv_max ? rows : f->n_kv_max);
}

// The bytes of a layer's array a over rows positions, whole pages as a wrapped buffer wants them.
static uint64_t kv_array_bytes(const magma_fwd *f, kv_array a, uint64_t rows) {
    const magma_hparams *hp = &f->m->hp;
    uint64_t bytes = 0;
    switch (a) {
    case KV_KEYS:
    case KV_VALUES:
        bytes = f->kv_q8 ? rows * magma_k_q8_bytes(f->kv_dim) : rows * f->kv_dim * sizeof(_Float16);
        break;
    case KV_POOLED:
        if (!f->q4) return 0;
        bytes = (rows / hp->idx_pool ? rows / hp->idx_pool : 1) * hp->idx_head_dim * sizeof(_Float16);
        break;
    case KV_ARRAYS:
        break;
    }
    const uint64_t page = (uint64_t)getpagesize();
    return (bytes + page - 1) / page * page;
}

static uint64_t kv_bytes(const magma_fwd *f, uint64_t rows) {
    uint64_t layer = 0, total = 0;
    for (int a = 0; a < KV_ARRAYS; a++) layer += kv_array_bytes(f, (kv_array)a, rows);
    for (uint32_t il = 0; il < f->m->hp.n_layer; il++)
        if (f->m->layers[il].kind == MAGMA_LAYER_ATTENTION) total += layer;
    return total;
}

static void kv_cells_free(kv_cells *s) {
    for (uint32_t il = 0; il < MAGMA_MAX_LAYERS; il++)
        for (int a = 0; a < KV_ARRAYS; a++)
            if (s->buf[il][a]) magma_buf_free(s->buf[il][a]);
    if (s->base) munmap(s->base, s->len);
    memset(s, 0, sizeof *s);
}

// Buffers over the first rows positions of each array of s's mapping into buf, of which nothing is
// left on a failure.
static int kv_wrap(const magma_fwd *f, const kv_cells *s, uint32_t rows, magma_buf *buf[MAGMA_MAX_LAYERS][KV_ARRAYS],
                   char *err, size_t err_len) {
    memset(buf, 0, sizeof s->buf);
    uint64_t off = 0;
    for (uint32_t il = 0; il < f->m->hp.n_layer; il++) {
        if (f->m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        for (int a = 0; a < KV_ARRAYS; a++) {
            const uint64_t whole = kv_array_bytes(f, (kv_array)a, f->n_kv_max), len = kv_array_bytes(f, (kv_array)a, rows);
            if (whole == 0) continue;
            if (!(buf[il][a] = magma_buf_wrap(f->gpu, s->base + off, len))) {
                for (uint32_t j = 0; j <= il; j++)
                    for (int k = 0; k < KV_ARRAYS; k++)
                        if (buf[j][k]) magma_buf_free(buf[j][k]);
                magma_errf(err, err_len, "Metal refused %llu bytes of KV cache", (unsigned long long)len);
                return -1;
            }
            off += whole;
        }
    }
    return 0;
}

// The mapping of the whole context, no memory until it is written, with buffers over its first rows
// positions. Its pages start at zero: the attention reads whole blocks, and the rows past a token's
// position, masked, must hold finite values.
static int kv_cells_new(const magma_fwd *f, kv_cells *s, uint32_t rows, char *err, size_t err_len) {
    memset(s, 0, sizeof *s);
    const uint64_t len = kv_bytes(f, f->n_kv_max);
    if (len == 0) return 0;
    void *base = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (base == MAP_FAILED) {
        magma_errf(err, err_len, "mapping %llu bytes of KV cache: %s", (unsigned long long)len, strerror(errno));
        return -1;
    }
    s->base = base;
    s->len = len;
    if (kv_wrap(f, s, rows, s->buf, err, err_len) != 0) {
        memset(s->buf, 0, sizeof s->buf);
        kv_cells_free(s);
        return -1;
    }
    return 0;
}

// The attention layers' caches bound to the selected sequence's buffers.
static void kv_bind(magma_fwd *f) {
    for (uint32_t il = 0; il < f->m->hp.n_layer; il++) {
        if (f->m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        at_layer *A = &f->at[il];
        magma_buf *const *kv = f->kv.buf[il];
        A->kcache.buf = f->kv_q8 ? f->caches : kv[KV_KEYS];
        A->vcache.buf = f->kv_q8 ? f->caches : kv[KV_VALUES];
        A->kq.buf = f->kv_q8 ? kv[KV_KEYS] : NULL;
        A->vq.buf = f->kv_q8 ? kv[KV_VALUES] : NULL;
        A->iraw.buf = f->caches;
        A->ipool.buf = kv[KV_POOLED];
    }
}

// Guard: a token's cells need rows the cache has now; the caller grows it first (magma_fwd_kv_resize).
static int kv_room(const magma_fwd *f, uint64_t end, char *err, size_t err_len) {
    if (end <= f->kv_rows) return 0;
    magma_errf(err, err_len, "%llu positions, the KV cache now has room for %u of the context's %u",
               (unsigned long long)end, f->kv_rows, f->n_ctx);
    return -1;
}

uint32_t magma_fwd_n_ctx(const magma_fwd *f) { return f->n_ctx; }

uint32_t magma_fwd_kv_room(const magma_fwd *f) { return f->kv_rows < f->n_ctx ? f->kv_rows : f->n_ctx; }

uint64_t magma_fwd_kv_bytes(const magma_fwd *f, uint32_t positions) { return kv_bytes(f, kv_rows_of(f, positions)); }

int magma_fwd_kv_resize(magma_fwd *f, uint32_t positions, char *err, size_t err_len) {
    const uint32_t rows = kv_rows_of(f, positions), had = f->kv_rows;
    if (rows == had) return 0;
    if (f->n_seqs > 1) {  // the other sequences' positions are not known here
        magma_errf(err, err_len, "the KV cache of %u sequences does not change size", f->n_seqs);
        return -1;
    }
    if (rows == 0 || rows < f->n_pos) {
        magma_errf(err, err_len, "a KV cache of %u positions under the %u the forward holds", rows, f->n_pos);
        return -1;
    }
    magma_buf *buf[MAGMA_MAX_LAYERS][KV_ARRAYS];
    if (kv_wrap(f, &f->kv, rows, buf, err, err_len) != 0) return -1;
    for (uint32_t il = 0; il < MAGMA_MAX_LAYERS; il++)
        for (int a = 0; a < KV_ARRAYS; a++)
            if (f->kv.buf[il][a]) magma_buf_free(f->kv.buf[il][a]);
    memcpy(f->kv.buf, buf, sizeof buf);
    f->kv_rows = rows;
    kv_bind(f);
    if (rows > had) return 0;
    // Once Metal no longer holds the longer buffers, the pages past the shorter ones go back to the
    // system: mapped afresh, they are no memory until written again.
    magma_gpu_settle(f->gpu);
    uint64_t off = 0;
    for (uint32_t il = 0; il < f->m->hp.n_layer; il++) {
        if (f->m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        for (int a = 0; a < KV_ARRAYS; a++) {
            const uint64_t from = kv_array_bytes(f, (kv_array)a, rows), to = kv_array_bytes(f, (kv_array)a, had);
            if (from < to && mmap(f->kv.base + off + from, to - from, PROT_READ | PROT_WRITE,
                                  MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED) {
                magma_errf(err, err_len, "giving back %llu bytes of KV cache: %s", (unsigned long long)(to - from),
                           strerror(errno));
                return -1;
            }
            off += kv_array_bytes(f, (kv_array)a, f->n_kv_max);
        }
    }
    return 0;
}

// The first position qwen4exp's indexer makes sparse: its token sees n_top + 1 whole pools.
static uint32_t first_sparse(const magma_hparams *hp) {
    return (hp->idx_top_k / hp->idx_pool + 1) * hp->idx_pool - 1;
}

// How many of a step's n tokens at pos attend densely, its first ones: all without a sparse
// attention or in dense mode.
static uint32_t step_dense(const magma_fwd *f, uint32_t pos, uint32_t n) {
    if (!f->q4 || f->dense) return n;
    const uint32_t first = first_sparse(&f->m->hp);
    return pos >= first ? 0 : first - pos < n ? first - pos : n;
}

// pmask's bytes: the rows of an attention chunk's MAGMA_FWD_ATTN_ROWS or a step's
// MAGMA_FWD_MAX_STEP dense tokens. qwen4exp's sparse queries read no mask, and out of dense mode
// its chunks attend densely below dense_kv only, its steps' dense rows running at most a block past
// it with the sparse tokens after them; dense mode takes full rows.
static uint64_t pmask_bytes(const magma_fwd *f, int dense) {
    const uint64_t over = f->dense_kv + KV_BLOCK_BATCH, full = f->n_kv_max;
    const int part = f->q4 && !dense;
    const uint64_t chunk = (uint64_t)MAGMA_FWD_ATTN_ROWS * (part ? f->dense_kv : full),
                   step = (uint64_t)MAGMA_FWD_MAX_STEP * (part && over < full ? over : full);
    return (chunk > step ? chunk : step) * sizeof(_Float16);
}

// pscratch's regions for ub rows in *p, MAGMA_FWD_UBATCH for a prompt's micro-batch or
// MAGMA_FWD_MAX_STEP for a step (magma_fwd's p_prompt and p_step), after fwd_layout has set the
// mixers' widths; their bytes. A step's head and the MTP cells' chunk take their own rows at either
// size, a chunk of the indexer's scores at most MAGMA_FWD_ATTN_ROWS rows, and a mixer's bottleneck
// up to HC_PARTS partial sums of a step's tokens (hc_mix). A prompt's ed ends the regions, where the
// later micro-batches' follow it, and its grouping takes a whole group's entries (prompt_whole).
static uint64_t p_layout(const magma_fwd *f, uint64_t ub, uint64_t n_pool_max, fwd_p *p) {
    const magma_hparams *hp = &f->m->hp;
    const int q4 = f->q4, prompt = ub == MAGMA_FWD_UBATCH;
    const uint64_t n = hp->n_embd, nu = hp->n_expert_used, idx_n = q4 ? hp->idx_head_dim : 0,
                   chunk = ub < MAGMA_FWD_ATTN_ROWS ? ub : MAGMA_FWD_ATTN_ROWS,
                   lo_rows = ub > HC_PARTS * MAGMA_FWD_MAX_STEP ? ub : HC_PARTS * MAGMA_FWD_MAX_STEP;
    memset(p, 0, sizeof *p);
    uint64_t p_len = 0;
    p->ids = take_bytes(&p_len, ub * sizeof(int32_t));
    p->x = take(&p_len, ub * f->res_len);
    p->h = take(&p_len, ub * n);
    p->mix = take(&p_len, ub * n);
    p->res = take(&p_len, ub * n);
    if (q4) {
        p->pemb = take(&p_len, ub * n);
        p->inj = take(&p_len, ub * hp->hc);
    }
    const uint64_t shared = p_len;
    uint64_t at = shared;  // the DeltaNet mixer's
    p->qkv = take(&at, ub * f->conv_dim);
    p->conv = take(&at, ub * f->conv_dim);
    p->z = take(&at, ub * f->value_dim);
    p->beta = take(&at, ub * hp->ssm_dt_rank);
    p->alpha = take(&at, ub * hp->ssm_dt_rank);
    p->core = take(&at, ub * f->value_dim);  // the scan's output, normed and gated in place
    p_len = at;
    at = shared;  // the attention mixer's
    p->qfull = take(&at, ub * hp->n_head * hp->head_dim * 2);
    p->k = take(&at, ub * f->kv_dim);
    p->v = take(&at, ub * f->kv_dim);
    p->attn = take(&at, ub * hp->n_head * hp->head_dim);
    if (q4) {
        p->ik = take(&at, ub * idx_n);
        p->iq = take(&at, ub * hp->idx_n_head * idx_n);
        p->imean = take(&at, ((ub + hp->idx_pool - 1) / hp->idx_pool + 1) * idx_n);  // the pools a batch completes
        p->iscore = take(&at, chunk * (n_pool_max ? n_pool_max : 1));
        p->aspare = p->iscore;  // scored after the products
    } else {
        p->aspare = at;
    }
    if (at > p_len) p_len = at;
    at = shared;  // the MoE block's
    p->logits = take(&at, ub * hp->n_expert);
    p->eids = take_bytes(&at, ub * nu * sizeof(int32_t));
    p->ew = take(&at, ub * nu);
    p->eg = take(&at, ub * nu * hp->n_ff_exp);
    // It also holds the input turned for EXL3's experts, n_embd values: more than the ups of a few experts.
    p->eu = take(&at, ub * (nu * hp->n_ff_exp > n ? nu * hp->n_ff_exp : n));
    if (!prompt) p->ed = take(&at, ub * nu * n);
    p->sg = take(&at, ub * hp->n_ff_shexp);
    p->su = take(&at, ub * hp->n_ff_shexp);
    p->sd = take(&at, ub * n);
    p->mm_id = take_bytes(&at, magma_k_matmul_id_scratch_bytes((uint32_t)(prompt && q4 ? MAGMA_FWD_GROUP * ub : ub),
                                                             (uint32_t)nu, hp->n_expert));
    if (prompt) take(&at, ub * nu * n);  // ed's room
    if (at > p_len) p_len = at;
    at = shared;  // a step's head (magma_fwd_steps)
    p->slog = take(&at, (uint64_t)MAGMA_FWD_MAX_STEP * hp->n_vocab);
    p->spart = take_bytes(&at, MAGMA_FWD_MAX_STEP * align_up(magma_k_argmax_part_bytes(hp->n_vocab)));
    p->sbest = take_bytes(&at, MAGMA_FWD_MAX_STEP * ALIGN);  // one aligned pick per token
    {  // the MTP cells' chunk, past the step's outputs, which stay readable while a kept step's cells are written
        const uint64_t c = MAGMA_MATVEC_MAX_TOK, hs = q4 ? hp->hc : 1;
        p->mcat = take(&at, c * hs * 2 * n);
        p->mx = take(&at, c * f->res_len);
        p->mh = take(&at, c * n);
        p->mk = take(&at, c * f->kv_dim);
        p->mv = take(&at, c * f->kv_dim);
        if (q4) {
            p->mxn = take(&at, c * f->res_len);
            p->mlo = take(&at, HC_PARTS * c * (hp->hc_rank + hp->hc));
            p->mbot = take(&at, c * hp->hc_rank);
            p->minj = take(&at, c * hp->hc);
            p->mhgate = take(&at, c * f->res_len);
            p->mik = take(&at, c * idx_n);
            p->mimean = take(&at, ((c + hp->idx_pool - 1) / hp->idx_pool + 1) * idx_n);
        }
    }
    if (at > p_len) p_len = at;
    if (q4) {
        at = shared;  // qwen4exp's mixers and n-gram block
        p->xn = take(&at, ub * f->res_len);
        p->hgate = take(&at, ub * f->res_len);
        p->lo = take(&at, lo_rows * (hp->hc_rank + hp->hc));
        p->bot = take(&at, ub * hp->hc_rank);
        p->pkey = take(&at, ub * f->res_len);
        p->pval = take(&at, ub * n);
        if (at > p_len) p_len = at;
    }
    if (prompt) {
        uint64_t ed_len = 0;
        take(&ed_len, ub * nu * n);
        p->ed = p_len - ed_len;
    }
    return p_len;
}

// Every offset of *p on REGION_ALIGN (fwd_p holds offsets only).
static int p_aligned(const fwd_p *p) {
    const uint64_t *o = (const uint64_t *)p;
    for (size_t i = 0; i < sizeof *p / sizeof *o; i++)
        if (o[i] % REGION_ALIGN) return 0;
    return 1;
}

static int fwd_layout(magma_fwd *f, const magma_model *m, uint32_t n_ctx, int kv_q8, fwd_lens *len, char *err,
                      size_t err_len) {
    const magma_hparams *hp = &m->hp;
    if (n_ctx == 0 || n_ctx > UINT32_MAX - KV_BLOCK_BATCH) {
        magma_errf(err, err_len, "a context of %u tokens", n_ctx);
        return -1;
    }
    const int q4 = hp->arch == MAGMA_ARCH_QWEN4EXP;
    if (kv_q8 != MAGMA_KV_F16 && kv_q8 != MAGMA_KV_Q8 && kv_q8 != MAGMA_KV_V4) {
        magma_errf(err, err_len, "KV cache format %d unknown", kv_q8);
        return -1;
    }
    // Only the sparse vector kernel reads q8_0 blocks: a model whose attention is dense at every
    // length has no kernel for them.
    if (kv_q8 && (!q4 || hp->head_dim % MAGMA_Q8_BLOCK)) {
        magma_errf(err, err_len, "the 8-bit KV cache needs qwen4exp's sparse attention and heads of whole blocks of %d",
                 MAGMA_Q8_BLOCK);
        return -1;
    }
    // As the reference (magma_ref_new): the n-gram hash takes ids under 2^31. The injections follow
    // the bottleneck's rank values in lo, as a kernel argument whose offset must be a multiple of 16
    // bytes. The indexer's query heads fit qsa_score's staging and tiles: at most MAGMA_QSA_MAX_HEAD
    // heads of whole runs of 32 values.
    if (q4 && (hp->n_vocab > INT32_MAX || hp->hc_rank % 4 || hp->idx_head_dim % 32 ||
               hp->idx_n_head > MAGMA_QSA_MAX_HEAD || hp->idx_head_dim > MAGMA_QSA_MAX_Q / hp->idx_n_head)) {
        magma_errf(err, err_len, "qwen4exp: a vocabulary of %u, a rank of %u, %u indexer heads of %u", hp->n_vocab,
                 hp->hc_rank, hp->idx_n_head, hp->idx_head_dim);
        return -1;
    }
    // The grouped sparse kernels read the index lists alone; the others would read a mask nobody writes.
    if (q4 && hp->n_head != hp->n_head_kv * MAGMA_FA_GQA_G) {
        magma_errf(err, err_len, "qwen4exp: %u query heads over %u KV heads, not %d each", hp->n_head, hp->n_head_kv,
                 MAGMA_FA_GQA_G);
        return -1;
    }
    f->m = m;
    f->n_ctx = n_ctx;
    f->split = MAGMA_FWD_SPLIT_DEFAULT;
    f->q4 = q4;
    f->res_len = q4 ? hp->hc * hp->n_embd : hp->n_embd;
    f->kv_dim = hp->n_head_kv * hp->head_dim;
    // The last block the attention reads may run past n_ctx: the cache and masks hold whole blocks,
    // a micro-batch's being the larger.
    const uint64_t n_kv_max = ((uint64_t)n_ctx + KV_BLOCK_BATCH - 1) / KV_BLOCK_BATCH * KV_BLOCK_BATCH;
    // qwen4exp's dense reads stop at dense_kv (dense mode aside, magma_fwd_set_dense): a token, a
    // step's token or a batch attends densely only while it ends before the first sparse position,
    // (n_top + 1) * pool - 1, so over whole blocks up to that position's. With the 8-bit cache the
    // halves stop there.
    uint64_t dense_kv = n_kv_max;
    if (q4) {
        const uint64_t kv = ((uint64_t)first_sparse(hp) + KV_BLOCK_BATCH - 1) / KV_BLOCK_BATCH * KV_BLOCK_BATCH;
        if (kv < n_kv_max) dense_kv = kv;
    }
    f->kv_q8 = kv_q8 != MAGMA_KV_F16;
    f->kv_v4 = kv_q8 == MAGMA_KV_V4;
    if (f->kv_q8) f->kv_f16 = (uint32_t)dense_kv;
    const uint64_t halves = f->kv_q8 ? (uint64_t)f->kv_f16 * f->kv_dim * sizeof(_Float16) : 0;
    // magma_model_open checks d_inner = d_state * dt_rank and d_conv >= 2; key and value heads both
    // have d_state values.
    f->key_dim = hp->ssm_d_state * hp->ssm_n_group;
    f->value_dim = hp->ssm_d_inner;
    f->conv_dim = 2 * f->key_dim + f->value_dim;
    f->n_slot = 1;
    const uint64_t states_len = layout_states(f, 1);
    for (uint32_t il = 0; il < hp->n_layer; il++)
        if (m->layers[il].kind == MAGMA_LAYER_DELTANET) f->canon_len += conv_bytes(f) + state_bytes(f);
    f->canon_len += ple_bytes(f);
    uint64_t caches_len = 0, qsa_len = 0;
    const uint64_t n_pool_max = q4 ? n_kv_max / hp->idx_pool : 0, idx_n = q4 ? hp->idx_head_dim : 0;
    if (q4) {
        const uint64_t ring = (uint64_t)(MAGMA_FWD_UBATCH + 2 * hp->idx_pool - 2) / hp->idx_pool * hp->idx_pool;
        f->raw_rows = (uint32_t)(ring < n_kv_max ? ring : n_kv_max);
        // As llama.cpp's n_sel (qwen4exp.cpp's build_inp_kpool): kpool * (top_k / kpool) + kpool - 1.
        f->n_sel = hp->idx_top_k / hp->idx_pool * hp->idx_pool + hp->idx_pool - 1;
    }
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        if (m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        at_layer *A = &f->at[il];
        // The cells of every position are in kv_cells' buffers, at 0 of each; here the halves the
        // 8-bit cache keeps for the dense reads.
        A->q8 = f->kv_q8;
        if (f->kv_q8) {
            A->kcache.offset = take_bytes(&caches_len, halves);
            A->vcache.offset = take_bytes(&caches_len, halves);
        }
        if (!q4) continue;
        A->iraw.offset = take_bytes(&caches_len, (uint64_t)f->raw_rows * idx_n * sizeof(_Float16));
        A->iq.offset = take(&qsa_len, (uint64_t)hp->idx_n_head * idx_n);
        A->iscore.offset = take(&qsa_len, n_pool_max ? n_pool_max : 1);
        A->ilist.offset = take_bytes(&qsa_len, magma_k_flash_attn_idx_bytes(1, f->n_sel));
    }
    if (q4) f->qidx = take_bytes(&qsa_len, magma_k_flash_attn_idx_bytes(MAGMA_FWD_ATTN_ROWS, f->n_sel));
    uint64_t scratch_len = 0;
    // z right after qkv and alpha right after beta: one token's projections write each pair with
    // one product where the pair lies back to back (deltanet).
    f->qkv = take(&scratch_len, f->conv_dim);
    f->z = take(&scratch_len, f->value_dim);
    f->conv = take(&scratch_len, f->conv_dim);
    f->beta = take(&scratch_len, hp->ssm_dt_rank);
    f->alpha = take(&scratch_len, hp->ssm_dt_rank);
    f->core = take(&scratch_len, f->value_dim);
    f->qfull = take(&scratch_len, (uint64_t)hp->n_head * hp->head_dim * 2);
    f->k = take(&scratch_len, f->kv_dim);
    f->v = take(&scratch_len, f->kv_dim);
    f->attn = take(&scratch_len, (uint64_t)hp->n_head * hp->head_dim);
    // A step's reductions (one token's the first), or an attention chunk's block flags (prompt_attention).
    const uint64_t tmp_step = magma_k_flash_attn_tmp_bytes(MAGMA_FWD_MAX_STEP, hp->n_head),
                   tmp_batch = magma_k_flash_attn_blk_bytes(MAGMA_FWD_ATTN_ROWS, (uint32_t)n_kv_max);
    f->tmp = take_bytes(&scratch_len, tmp_step > tmp_batch ? tmp_step : tmp_batch);
    if (q4) {
        f->ik = take(&scratch_len, idx_n);
        f->imean = take(&scratch_len, idx_n);
    }
    const uint32_t n = hp->n_embd, nu = hp->n_expert_used;
    f->logits = take(&scratch_len, hp->n_expert);
    f->glogits = take(&scratch_len, (uint64_t)MAGMA_FWD_MAX_STEP * hp->n_expert);
    f->runs = take_bytes(&scratch_len, magma_k_moe_runs_bytes());
    f->eg = take(&scratch_len, (uint64_t)nu * hp->n_ff_exp);
    f->eu = take(&scratch_len, (uint64_t)nu * hp->n_ff_exp);
    f->ed = take(&scratch_len, (uint64_t)nu * n);
    f->sg = take(&scratch_len, hp->n_ff_shexp);
    f->su = take(&scratch_len, hp->n_ff_shexp);
    f->sd = take(&scratch_len, n);
    for (int k = 0; k < MAGMA_FWD_N_NODES; k++) f->node[k] = take(&scratch_len, n);
    f->pred_norm = take(&scratch_len, n);
    if (q4) {
        f->xn = take(&scratch_len, f->res_len);
        f->lo = take(&scratch_len, HC_PARTS * (hp->hc_rank + hp->hc));
        f->hgate = take(&scratch_len, f->res_len);
        f->pkey = take(&scratch_len, f->res_len);
        f->pval = take(&scratch_len, n);
        f->pgated = take(&scratch_len, f->res_len);
        f->pconv = take(&scratch_len, f->res_len);
    }
    // int32 ids and f32 weights alike
    f->route_stride = ROUTE_PARTS * align_up((uint64_t)MAGMA_FWD_MAX_STEP * nu * sizeof(float));
    f->router_in = (hp->n_layer + 1) * f->route_stride;  // route_slot of the MTP layer too
    f->router_in_stride = align_up((uint64_t)n * sizeof(_Float16));
    const uint64_t route_len = f->router_in + hp->n_layer * f->router_in_stride;
    const uint64_t mask_len = n_kv_max * sizeof(_Float16);
    uint64_t io_len = 0;
    take(&io_len, f->res_len);
    f->io_normed = take(&io_len, n);
    f->io_logits = take(&io_len, hp->n_vocab);
    f->io_part = take_bytes(&io_len, magma_k_argmax_part_bytes(hp->n_vocab));
    f->io_best = take_bytes(&io_len, sizeof(int32_t));
    if (q4) f->io_ple = take(&io_len, n);
    const uint64_t ub = MAGMA_FWD_UBATCH;
    if (q4) {
        uint64_t u_len = 0;
        f->eids_len = f->ew_len = f->ed_len = 0;
        take_bytes(&f->eids_len, ub * nu * sizeof(int32_t));
        take(&f->ew_len, ub * nu);
        take(&f->ed_len, ub * nu * n);
        f->u.x = take(&u_len, ub * f->res_len);
        f->u.h = take(&u_len, ub * n);
        f->u.mix = take(&u_len, ub * n);
        f->u.pemb = take(&u_len, ub * n);
        f->u.inj = take(&u_len, ub * hp->hc);
        f->u.sd = take(&u_len, ub * n);
        f->unit_len = u_len;
    }
    f->p_prompt_len = p_layout(f, MAGMA_FWD_UBATCH, n_pool_max, &f->p_prompt);
    const uint64_t p_len = p_layout(f, MAGMA_FWD_MAX_STEP, n_pool_max, &f->p_step);
    // Guard: the steps' and the prompts' regions, and the units placed after the prompt's in the
    // cache's area, start on REGION_ALIGN (take_bytes); off it a step of 8 rows runs 1.5% slower.
    if (!p_aligned(&f->p_prompt) || !p_aligned(&f->p_step) || f->p_prompt_len % REGION_ALIGN ||
        (f->eids_len | f->ew_len | f->ed_len | f->unit_len) % REGION_ALIGN) {
        magma_errf(err, err_len, "forward: a scratch region off the %d-byte line take_bytes keeps", REGION_ALIGN);
        return -1;
    }
    f->p = f->p_step;
    f->n_kv_max = n_kv_max;
    f->dense_kv = dense_kv;
    const uint64_t pmask_len = pmask_bytes(f, 0);
    *len = (fwd_lens){states_len, caches_len, mask_len, scratch_len, route_len, io_len, p_len, pmask_len, qsa_len,
                      kv_bytes(f, n_kv_max)};
    return 0;
}

static int routers_bf16(magma_fwd *f, char *err, size_t err_len);
static const magma_tensor *router_of(const magma_fwd *f, uint32_t il);

magma_fwd *magma_fwd_new(magma_gpu *gpu, const magma_model *m, const magma_weights *w, magma_experts *x, uint32_t n_ctx,
                     uint32_t kv_first, int kv_q8, char *err, size_t err_len) {
    const magma_hparams *hp = &m->hp;
    magma_fwd *f = calloc(1, sizeof *f);
    if (!f) {
        magma_errf(err, err_len, "out of memory");
        return NULL;
    }
    fwd_lens l;
    if (fwd_layout(f, m, n_ctx, kv_q8, &l, err, err_len) != 0) {
        free(f);
        return NULL;
    }
    f->gpu = gpu;
    f->n_seqs = 1;
    f->group = 1;
    const int q4 = f->q4;
    f->states = l.states ? magma_buf_new(gpu, l.states) : NULL;
    f->caches = l.caches ? magma_buf_new(gpu, l.caches) : NULL;
    f->mask = magma_buf_new(gpu, l.mask);
    f->scratch = magma_buf_new(gpu, l.scratch);
    f->route = magma_buf_new(gpu, l.route);
    f->io = magma_buf_new(gpu, l.io);
    f->pscratch = f->pcur = magma_buf_new(gpu, l.p);
    f->pmask = magma_buf_new(gpu, l.pmask);
    f->qsa = l.qsa ? magma_buf_new(gpu, l.qsa) : NULL;
    f->ple_pre = ple_bytes(f) ? malloc(ple_bytes(f)) : NULL;
    f->ple_group = q4 && hp->ple_layer >= 0 ? dispatch_group_create() : NULL;
    f->ahead_group = dispatch_group_create();
    if ((l.states && !f->states) || (l.caches && !f->caches) || !f->mask || !f->scratch || !f->route || !f->io ||
        !f->pscratch || !f->pmask || (l.qsa && !f->qsa) || !f->ahead_group ||
        (q4 && hp->ple_layer >= 0 && (!f->ple_group || !f->ple_pre))) {
        magma_errf(err, err_len,
                 "cannot allocate %llu bytes of states, %llu of KV caches, %llu of mask, %llu of scratch, %llu of "
                 "routing, %llu of input and output, %llu of batched prompt and %llu of sparse attention",
                 (unsigned long long)l.states, (unsigned long long)l.caches, (unsigned long long)l.mask,
                 (unsigned long long)l.scratch, (unsigned long long)l.route, (unsigned long long)l.io,
                 (unsigned long long)(l.p + l.pmask), (unsigned long long)l.qsa);
        magma_fwd_free(f);
        return NULL;
    }
    f->kv_rows = kv_rows_of(f, kv_first ? kv_first : n_ctx);
    if (kv_cells_new(f, &f->kv, f->kv_rows, err, err_len) != 0) {
        magma_fwd_free(f);
        return NULL;
    }
    kv_bind(f);
    f->states_len = l.states;
    memset(magma_buf_ptr(f->route), 0, l.route);
    // Positions past the token stay hidden; the attention still reads their cache rows, which must
    // hold finite values: zeros (kv_cells_new's are).
    if (f->caches) memset(magma_buf_ptr(f->caches), 0, l.caches);
    magma_fwd_reset(f);
    if (routers_bf16(f, err, err_len) != 0 || bind(f, w, m->output, 0, &f->output, err, err_len) ||
        (q4 ? bind(f, w, m->output_hc_norm, 1, &f->output_hc_norm, err, err_len) ||
                  bind(f, w, m->output_hc_down, 0, &f->output_hc_down, err, err_len) ||
                  bind(f, w, m->output_hc_up, 0, &f->output_hc_up, err, err_len) ||
                  (hp->ple_layer >= 0 && (ple_taps(f, err, err_len) || ple_reads(f, err, err_len)))
            : bind(f, w, m->output_norm, 1, &f->output_norm, err, err_len))) {
        magma_fwd_free(f);
        return NULL;
    }

    for (uint32_t il = 0; il < hp->n_layer; il++) {
        const magma_layer *L = &m->layers[il];
        if (L->kind != MAGMA_LAYER_DELTANET) continue;
        dn_layer *D = &f->dn[il];
        D->conv_state.buf = D->state.buf = D->conv_tape.buf = D->dn_tape.buf = f->states;
        if ((q4 ? bind(f, w, L->wqkvz, 0, &D->wqkvz, err, err_len) || bind(f, w, L->ssm_ba, 0, &D->ba, err, err_len)
                : bind(f, w, L->wqkv, 0, &D->wqkv, err, err_len) ||
                      bind(f, w, L->wqkv_gate, 0, &D->wqkv_gate, err, err_len) ||
                      bind(f, w, L->ssm_beta, 0, &D->beta, err, err_len) ||
                      bind(f, w, L->ssm_alpha, 0, &D->alpha, err, err_len)) ||
            bind(f, w, L->ssm_conv1d, 1, &D->conv1d, err, err_len) ||
            bind(f, w, L->ssm_dt_bias, 1, &D->dt_bias, err, err_len) || bind(f, w, L->ssm_a, 1, &D->a, err, err_len) ||
            bind(f, w, L->ssm_norm, 1, &D->norm, err, err_len) || bind(f, w, L->ssm_out, 0, &D->out, err, err_len)) {
            magma_fwd_free(f);
            return NULL;
        }
    }
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        const magma_layer *L = &m->layers[il];
        if (L->kind != MAGMA_LAYER_ATTENTION) continue;
        at_layer *A = &f->at[il];
        A->iq.buf = A->iscore.buf = A->ilist.buf = f->qsa;
        if (bind(f, w, L->wq, 0, &A->wq, err, err_len) || bind(f, w, L->wk, 0, &A->wk, err, err_len) ||
            bind(f, w, L->wv, 0, &A->wv, err, err_len) || bind(f, w, L->wo, 0, &A->wo, err, err_len) ||
            bind(f, w, L->q_norm, 1, &A->q_norm, err, err_len) || bind(f, w, L->k_norm, 1, &A->k_norm, err, err_len) ||
            (q4 && (bind(f, w, L->idx_q, 0, &A->idx_q, err, err_len) || bind(f, w, L->idx_k, 0, &A->idx_k, err, err_len) ||
                    bind(f, w, L->idx_q_norm, 1, &A->idx_q_norm, err, err_len) ||
                    bind(f, w, L->idx_k_norm, 1, &A->idx_k_norm, err, err_len)))) {
            magma_fwd_free(f);
            return NULL;
        }
    }
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        const magma_layer *L = &m->layers[il];
        ffn_layer *F = &f->ff[il];
        hc_layer *C = &f->hc[il];
        if (router_of(f, il) != L->router) F->router = (magma_arg){f->router16, il * f->router16_stride};
        int rc = (router_of(f, il) == L->router && bind(f, w, L->router, 0, &F->router, err, err_len)) ||
                 bind(f, w, L->shexp_gate_inp, 1, &F->shexp_gate_inp, err, err_len);
        if (q4) {
            rc = rc || bind(f, w, L->hc_attn_norm, 1, &C->attn_norm, err, err_len) ||
                 bind(f, w, L->hc_attn_down, 0, &C->attn_down, err, err_len) ||
                 bind(f, w, L->hc_attn_up, 0, &C->attn_up, err, err_len) ||
                 bind(f, w, L->hc_ffn_norm, 1, &C->ffn_norm, err, err_len) ||
                 bind(f, w, L->hc_ffn_down, 0, &C->ffn_down, err, err_len) ||
                 bind(f, w, L->hc_ffn_up, 0, &C->ffn_up, err, err_len);
            if ((int32_t)il == hp->ple_layer)
                rc = rc || bind(f, w, L->ple_key, 0, &C->ple_key, err, err_len) ||
                     bind(f, w, L->ple_value, 0, &C->ple_value, err, err_len) ||
                     bind(f, w, L->ple_norm_key, 1, &C->ple_norm_key, err, err_len) ||
                     bind(f, w, L->ple_norm_query, 1, &C->ple_norm_query, err, err_len) ||
                     bind(f, w, L->ple_norm_conv, 1, &C->ple_norm_conv, err, err_len);
        } else {
            rc = rc || bind(f, w, L->attn_norm, 1, &F->attn_norm, err, err_len) ||
                 bind(f, w, L->post_norm, 1, &F->post_norm, err, err_len);
        }
        for (int p = 0; p < MAGMA_N_PROJ && !rc; p++) rc = bind(f, w, L->shexp[p], 0, &F->shexp[p], err, err_len);
        for (int k = MAGMA_EXL3_SU; k < MAGMA_EXL3_N && L->exl3[k] && !rc; k++)
            rc = bind(f, w, L->exl3[k], 0, &F->exl3[k], err, err_len);
        if (rc) {
            magma_fwd_free(f);
            return NULL;
        }
    }
    if (x && magma_fwd_set_experts(f, x, err, err_len) != 0) {
        magma_fwd_free(f);
        return NULL;
    }
    return f;
}

int magma_fwd_hold_prompt(magma_fwd *f, char *err, size_t err_len) {
    if (f->p_held) return 0;
    // Guard: a kept step's MTP cells or a step's outputs may sit in the step's regions.
    if (f->n_pos) {
        magma_errf(err, err_len, "the prompt's scratch is held before the first position, not at %u", f->n_pos);
        return -1;
    }
    magma_buf *p = magma_buf_new(f->gpu, f->p_prompt_len);
    if (!p) {
        magma_errf(err, err_len, "cannot allocate the prompt's %llu bytes of scratch", (unsigned long long)f->p_prompt_len);
        return -1;
    }
    magma_buf_free(f->pscratch);
    f->pscratch = f->pcur = p;
    f->p = f->p_prompt;
    f->p_held = 1;
    return 0;
}

uint64_t magma_fwd_prompt_bytes(const magma_fwd *f) { return f->p_held ? 0 : f->p_prompt_len; }

int magma_fwd_set_experts(magma_fwd *f, magma_experts *x, char *err, size_t err_len) {
    if (f->x || !x) {
        magma_errf(err, err_len, "the forward's experts are %s", f->x ? "already set" : "missing");
        return -1;
    }
    // A cache that holds every expert lends no area, so the forward holds the prompt's regions;
    // any other keeps room to lend them to each prompt.
    if (magma_cache_holds_all(magma_experts_cache(x))) {
        if (magma_fwd_hold_prompt(f, err, err_len) != 0) return -1;
        f->x = x;
        return 0;
    }
    if (magma_experts_keep_area(x, f->p_prompt_len, err, err_len) != 0) return -1;
    const uint32_t ne = f->m->hp.n_expert;
    const uint32_t nl = f->m->hp.n_layer;
    f->uni = calloc(2 * (size_t)ne, sizeof(int32_t));
    f->seen = calloc(ne, sizeof *f->seen);
    f->guess = calloc((size_t)nl * magma_experts_stage_slots(x, 0), sizeof *f->guess);
    f->guess_routes = calloc((size_t)nl * magma_experts_stage_slots(x, 0), sizeof *f->guess_routes);
    f->n_guess = calloc(2 * (size_t)nl, sizeof *f->n_guess);
    f->guess_tok = f->n_guess ? f->n_guess + nl : NULL;
    f->guess_key = calloc(ne, sizeof *f->guess_key);
    if (!f->uni || !f->seen || !f->guess || !f->guess_routes || !f->n_guess || !f->guess_key) {
        free(f->uni);
        free(f->seen);
        free(f->guess);
        free(f->guess_routes);
        free(f->n_guess);
        free(f->guess_key);
        f->uni = NULL;
        f->seen = NULL;
        f->guess = NULL;
        f->guess_routes = NULL;
        f->n_guess = NULL;
        f->guess_tok = NULL;
        f->guess_key = NULL;
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    f->rest = f->uni + ne;
    f->x = x;
    // Without every expert cached, a miss would read the zeros of a slot not loaded.
    if (magma_fwd_stream(f, err, err_len) != 0) return -1;
    magma_fwd_set_ahead(f, MAGMA_FWD_AHEAD_DEFAULT);
    magma_fwd_set_ahead_wide(f, MAGMA_FWD_AHEAD_WIDE_DEFAULT);
    magma_fwd_set_pause_split(f, MAGMA_FWD_PAUSE_SPLIT_DEFAULT);
    return 0;
}

void magma_fwd_set_ahead(magma_fwd *f, uint32_t n) {
    stream *st = &f->st;
    if (!st->on) return;
    const uint32_t nu = f->m->hp.n_expert_used;
    pthread_mutex_lock(&st->lock);
    st->ahead = magma_cache_holds_all(magma_experts_cache(f->x)) ? 0 : n < nu ? n : nu;
    pthread_mutex_unlock(&st->lock);
}

void magma_fwd_set_ahead_wide(magma_fwd *f, uint32_t n) {
    stream *st = &f->st;
    if (!st->on) return;
    pthread_mutex_lock(&st->lock);
    st->ahead_wide = magma_cache_holds_all(magma_experts_cache(f->x)) ? 0
                     : n < MAGMA_CACHE_MAX_STEP                          ? n
                                                                         : MAGMA_CACHE_MAX_STEP;
    pthread_mutex_unlock(&st->lock);
}

uint32_t magma_fwd_ahead(const magma_fwd *f) { return f->st.ahead; }  // the caller's thread is the only writer
uint32_t magma_fwd_ahead_wide(const magma_fwd *f) { return f->st.ahead_wide; }  // as magma_fwd_ahead

void magma_fwd_set_pause_split(magma_fwd *f, uint32_t n) {
    stream *st = &f->st;
    if (!st->on) return;
    // Only EXL3's kernels take the list of pairs, and a cache that holds every expert has no read
    // to work beside: a split would then only add its wait and launches to each layer.
    int any = 0;
    for (uint32_t il = 0; il < f->m->hp.n_layer; il++) any |= is_exl3(f, il);
    pthread_mutex_lock(&st->lock);
    st->split = !any || magma_cache_holds_all(magma_experts_cache(f->x)) ? 0 : n == 1 ? 2 : n;
    pthread_mutex_unlock(&st->lock);
}

uint32_t magma_fwd_pause_split(const magma_fwd *f) { return f->st.split; }  // as magma_fwd_ahead

void magma_fwd_pause_split_stats(const magma_fwd *f, uint64_t *waits, uint64_t *pairs) {
    (void)atomic_load_explicit(&f->st.done, memory_order_acquire);  // pairs with the service's release
    *waits = f->st.split_waits;
    *pairs = f->st.split_pairs;
}

uint64_t magma_fwd_ahead_overran(const magma_fwd *f) {
    return atomic_load_explicit(&f->st.overran, memory_order_relaxed);
}

void magma_fwd_step_share(const magma_fwd *f, uint64_t share[MAGMA_FWD_MAX_STEP + 1], uint64_t *layers,
                          uint64_t *tokens) {
    (void)atomic_load_explicit(&f->st.done, memory_order_acquire);  // pairs with the service's release
    memcpy(share, f->st.share, sizeof f->st.share);
    *layers = f->st.share_layers;
    *tokens = f->st.share_tokens;
}

int magma_fwd_ahead_fit_check(const uint8_t header[MAGMA_AHEAD_FIT_HEADER], uint32_t n_layer, uint32_t n_expert,
                              uint32_t n_embd, uint64_t key, char *err, size_t err_len) {
    uint32_t v[4];  // version, layers, experts, n_embd: little endian, as the Macs the GPU kernels run on
    uint64_t k;
    memcpy(v, header + 8, sizeof v);
    memcpy(&k, header + 24, sizeof k);
    if (memcmp(header, "MAGMAAHD", 8) != 0 || v[0] != MAGMA_AHEAD_FIT_VERSION) {
        magma_errf(err, err_len, "no read-ahead matrices file of version %d",
                 MAGMA_AHEAD_FIT_VERSION);
        return -1;
    }
    if (v[1] != n_layer || v[2] != n_expert || v[3] != n_embd || k != key) {
        magma_errf(err, err_len, "read-ahead matrices of another model: %u layers of %u experts, n_embd %u, key %016llx, "
                 "against this model's %u, %u, %u and %016llx", v[1], v[2], v[3], (unsigned long long)k, n_layer,
                 n_expert, n_embd, (unsigned long long)key);
        return -1;
    }
    return 0;
}

// The read-ahead matrices' layout: each matrix's bytes in the file, its stride in the buffer (what
// the product reads, aligned) and their count. 0, or -1 with the reason in err for a model that has
// none.
static int ahead_fit_layout(const magma_hparams *hp, uint64_t *bytes, uint64_t *stride, uint64_t *n_mat, char *err,
                            size_t err_len) {
    const uint64_t read = magma_k_matvec_read_bytes(MAGMA_T_BF16, hp->n_embd, hp->n_expert);
    *bytes = (uint64_t)hp->n_expert * hp->n_embd * sizeof(uint16_t);
    if (hp->n_layer < 2 || !read) {
        magma_errf(err, err_len, "no read-ahead matrices for this model: %u layers, %u experts of n_embd %u", hp->n_layer,
                 hp->n_expert, hp->n_embd);
        return -1;
    }
    *stride = align_up(read > *bytes ? read : *bytes);
    *n_mat = hp->n_layer - 1;
    return 0;
}

// The routers' BF16 copies: one slot of *stride bytes per compute layer, *bytes of
// them used, when any router is copied (magma_is_copied_router); 0 and 0 when none is. The routers
// have the read-ahead matrices' shape, so their layout too.
static int router16_layout(const magma_model *m, uint64_t *bytes, uint64_t *stride, char *err, size_t err_len) {
    int any = 0;
    *bytes = *stride = 0;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) any |= magma_is_copied_router(m, m->layers[il].router);
    uint64_t n_mat;
    return any ? ahead_fit_layout(&m->hp, bytes, stride, &n_mat, err, err_len) : 0;
}

// Copies every compute layer's F32 router to BF16 into f->router16, rounded to nearest, ties to
// even; the weights leave the F32 matrices unmapped. On these models every value is exact in BF16
// (the converter widens the published BF16 weights), so the logits are the F32 matrices' bit for
// bit; a value that is not counts in f->router_rounded. On failure the caller frees f.
static int routers_bf16(magma_fwd *f, char *err, size_t err_len) {
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    uint64_t bytes, stride;
    if (router16_layout(m, &bytes, &stride, err, err_len) != 0) return -1;
    if (!stride) return 0;
    f->router16_t = calloc(hp->n_layer, sizeof *f->router16_t);
    f->router16 = f->router16_t ? magma_buf_new(f->gpu, hp->n_layer * stride) : NULL;
    if (!f->router16) {
        magma_errf(err, err_len, "out of memory for %llu MB of BF16 routers",
                 (unsigned long long)(hp->n_layer * stride >> 20));
        return -1;
    }
    f->router16_stride = stride;
    uint8_t *p = magma_buf_ptr(f->router16);
    memset(p, 0, hp->n_layer * stride);
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        const magma_tensor *r = m->layers[il].router;
        if (!magma_is_copied_router(m, r)) continue;
        char why[200];
        const int64_t rounded =
            r->ne[0] == hp->n_embd && r->ne[1] == hp->n_expert
                ? magma_f32_to_bf16(magma_tensor_data(m, r), bytes / sizeof(uint16_t), (uint16_t *)(p + il * stride),
                                    why, sizeof why)
                : (snprintf(why, sizeof why, "not %u x %u", hp->n_embd, hp->n_expert), -1);
        if (rounded < 0) {
            magma_errf(err, err_len, "%.*s: %s", (int)r->name.len, r->name.ptr, why);
            return -1;
        }
        f->router_rounded += (uint64_t)rounded;
        f->router16_t[il] = *r;
        f->router16_t[il].type = MAGMA_T_BF16;
        f->router16_t[il].size = bytes;
    }
    return 0;
}

uint64_t magma_fwd_router_rounded(const magma_fwd *f) { return f->router_rounded; }

// Layer il's router as the products read it, bound in f->ff[il].router: its BF16 copy, or the
// file's matrix for a router not copied and for the MTP layer's.
static const magma_tensor *router_of(const magma_fwd *f, uint32_t il) {
    return f->router16_t && il < f->m->hp.n_layer && f->router16_t[il].type == MAGMA_T_BF16
               ? &f->router16_t[il]
               : magma_layer_at(f->m, il)->router;
}

int magma_fwd_set_ahead_fit(magma_fwd *f, const char *path, char *err, size_t err_len) {
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    if (f->ahead_fit) return 0;
    uint64_t bytes, stride, n_mat;
    if (ahead_fit_layout(hp, &bytes, &stride, &n_mat, err, err_len) != 0) return -1;
    const uint64_t key = magma_model_key(m);
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        magma_errf(err, err_len, "%s: %s", path, strerror(errno));
        return -1;
    }
    uint8_t header[MAGMA_AHEAD_FIT_HEADER];
    char why[256];
    magma_buf *buf = NULL;
    int rc = -1;
    if (fread(header, 1, sizeof header, fp) != sizeof header) {
        magma_errf(err, err_len, "%s: shorter than a read-ahead matrices file's header", path);
    } else if (magma_fwd_ahead_fit_check(header, hp->n_layer, hp->n_expert, hp->n_embd, key, why, sizeof why) != 0) {
        magma_errf(err, err_len, "%s: %s", path, why);
    } else if (!(buf = magma_buf_new(f->gpu, n_mat * stride))) {
        magma_errf(err, err_len, "out of memory for %llu MB of read-ahead matrices",
                 (unsigned long long)(n_mat * stride >> 20));
    } else {
        uint8_t *p = magma_buf_ptr(buf);
        memset(p, 0, n_mat * stride);
        rc = 0;
        for (uint64_t il = 0; il < n_mat && rc == 0; il++) {
            const uint16_t *w = (const uint16_t *)(p + il * stride);
            if (fread(p + il * stride, 1, bytes, fp) != bytes) {
                magma_errf(err, err_len, "%s: ends inside matrix %llu of %llu", path, (unsigned long long)il,
                         (unsigned long long)n_mat);
                rc = -1;
            }
            // A value that is not finite would make every logit of its row NaN and the guess no
            // set of experts: refused here, where the file is named.
            for (uint64_t i = 0; rc == 0 && i < bytes / sizeof *w; i++)
                if ((w[i] & 0x7f80) == 0x7f80) {
                    magma_errf(err, err_len, "%s: matrix %llu holds a value that is not finite", path,
                             (unsigned long long)il);
                    rc = -1;
                }
        }
        if (rc == 0 && fgetc(fp) != EOF) {
            magma_errf(err, err_len, "%s: bytes after its %llu matrices", path, (unsigned long long)n_mat);
            rc = -1;
        }
    }
    fclose(fp);
    if (rc != 0) {
        if (buf) magma_buf_free(buf);
        return -1;
    }
    f->ahead_fit = buf;
    f->ahead_fit_stride = stride;
    return 0;
}

void magma_fwd_set_pause_spin(magma_fwd *f, double seconds) {
    stream *st = &f->st;
    if (!st->on) return;
    pthread_mutex_lock(&st->lock);
    st->spin = seconds;
    pthread_mutex_unlock(&st->lock);
}

void magma_fwd_pause_stats(const magma_fwd *f, uint64_t *slept, uint64_t *late, double *over) {
    *slept = f->st.on ? atomic_load_explicit(&f->st.slept, memory_order_relaxed) : 0;
    *late = f->st.on ? atomic_load_explicit(&f->st.late, memory_order_relaxed) : 0;
    *over = f->st.on ? (double)atomic_load_explicit(&f->st.over_ticks, memory_order_relaxed) / f->st.ticks_per_s : 0;
}

static void seq_free(fwd_seq *q) {
    if (q->mask) magma_buf_free(q->mask);
    if (q->caches) magma_buf_free(q->caches);
    kv_cells_free(&q->kv);
    if (q->states) magma_buf_free(q->states);
    memset(q, 0, sizeof *q);
}

// Sequence s's own buffers and fields made the forward's, the selected one's stored in its entry, and
// the layers' arguments bound to them. No batch reads the fields; one in flight keeps the buffers it
// was encoded with.
static void seq_swap(magma_fwd *f, uint32_t s) {
    if (s == f->cur) return;
    fwd_seq *o = &f->seqs[f->cur];
    const fwd_seq *q = &f->seqs[s];
    *o = (fwd_seq){.states = f->states, .caches = f->caches, .mask = f->mask, .kv = f->kv, .n_pos = f->n_pos,
                   .qsa_pos = f->qsa_pos, .step_n = f->step_n, .step_pos = f->step_pos, .seq = f->seq};
    memcpy(o->prev, f->prev, sizeof o->prev);
    f->states = q->states;
    f->caches = q->caches;
    f->kv = q->kv;
    f->mask = q->mask;
    f->n_pos = q->n_pos;
    f->qsa_pos = q->qsa_pos;
    f->step_n = q->step_n;
    f->step_pos = q->step_pos;
    f->seq = q->seq;
    memcpy(f->prev, q->prev, sizeof f->prev);
    const magma_model *m = f->m;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        dn_layer *D = &f->dn[il];
        D->conv_state.buf = D->state.buf = D->conv_tape.buf = D->dn_tape.buf = f->states;
    }
    kv_bind(f);
    f->cur = s;
}

// Sequence s's history of tokens and mask, wherever it lives (seq_swap).
static int32_t *seq_prev(magma_fwd *f, uint32_t s) { return s == f->cur ? f->prev : f->seqs[s].prev; }
static magma_buf *seq_mask(const magma_fwd *f, uint32_t s) { return s == f->cur ? f->mask : f->seqs[s].mask; }

int magma_fwd_set_seqs(magma_fwd *f, uint32_t n, char *err, size_t err_len) {
    if (n == 0 || n > MAGMA_FWD_MAX_SEQS) {
        magma_errf(err, err_len, "%u sequences, not 1 to %d", n, MAGMA_FWD_MAX_SEQS);
        return -1;
    }
    // Guard: a draft keeps one sequence's rows beside the forward (the MTP layer's caches and
    // mask, the drafter's captures, a step's slots), which no other sequence's tokens may change.
    if (n > 1 && (f->mtp_w || f->df || f->n_slot > 1)) {
        magma_errf(err, err_len, "%u sequences with %s: one sequence drafts", n,
                   f->mtp_w ? "the MTP draft" : f->df ? "a drafter" : "steps");
        return -1;
    }
    seq_swap(f, 0);
    for (uint32_t i = n; i < f->n_seqs; i++) seq_free(&f->seqs[i]);
    // Several sequences hold the whole context each: which one would grow is not the caller's to say.
    if (n > 1 && magma_fwd_kv_resize(f, f->n_ctx, err, err_len) != 0) return -1;
    const uint64_t caches_len = f->caches ? magma_buf_len(f->caches) : 0, mask_len = magma_buf_len(f->mask);
    for (uint32_t i = f->n_seqs; i < n; i++) {
        fwd_seq *q = &f->seqs[i];
        q->states = f->states_len ? magma_buf_new(f->gpu, f->states_len) : NULL;
        q->caches = caches_len ? magma_buf_new(f->gpu, caches_len) : NULL;
        q->mask = magma_buf_new(f->gpu, mask_len);
        const int made = (!f->states_len || q->states) && (!caches_len || q->caches) && q->mask;
        if (!made)
            magma_errf(err, err_len, "cannot allocate the buffers of sequence %u, %llu bytes", i,
                       (unsigned long long)(f->states_len + caches_len + mask_len));
        if (!made || kv_cells_new(f, &q->kv, f->kv_rows, err, err_len) != 0) {
            for (uint32_t j = f->n_seqs; j <= i; j++) seq_free(&f->seqs[j]);
            return -1;
        }
        if (q->caches) memset(magma_buf_ptr(q->caches), 0, caches_len);  // as magma_fwd_new's
    }
    const uint32_t old = f->n_seqs;
    f->n_seqs = n;
    for (uint32_t i = old; i < n; i++) {
        seq_swap(f, i);
        magma_fwd_reset(f);
    }
    seq_swap(f, 0);
    return 0;
}

uint32_t magma_fwd_seqs(const magma_fwd *f) { return f->n_seqs; }

int magma_fwd_select(magma_fwd *f, uint32_t s, char *err, size_t err_len) {
    if (s >= f->n_seqs) {
        magma_errf(err, err_len, "sequence %u of %u", s, f->n_seqs);
        return -1;
    }
    seq_swap(f, s);
    return 0;
}

uint32_t magma_fwd_selected(const magma_fwd *f) { return f->cur; }

uint64_t magma_fwd_bytes(const magma_fwd *f) {
    const magma_buf *const bufs[] = {f->states, f->caches, f->mask,  f->scratch, f->route,  f->io,       f->pscratch,
                                   f->pmask,  f->ple_w,  f->qsa,   f->mtp_w,   f->mtp_io, f->ahead_fit,
                                   f->router16};
    uint64_t total = 0;
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        if (bufs[i]) total += magma_buf_len(bufs[i]);
    const uint64_t kv = kv_bytes(f, f->kv_rows);
    total += kv;
    for (uint32_t i = 0; i < f->n_seqs; i++) {
        if (i == f->cur) continue;
        const fwd_seq *q = &f->seqs[i];
        total += (q->states ? magma_buf_len(q->states) : 0) + (q->caches ? magma_buf_len(q->caches) : 0) +
                 magma_buf_len(q->mask) + kv;
    }
    return total;
}

int magma_fwd_set_dflash(magma_fwd *f, magma_dflash *d, char *err, size_t err_len) {
    if (d && f->n_seqs > 1) {  // as magma_fwd_set_seqs's guard
        magma_errf(err, err_len, "a drafter with %u sequences: one sequence drafts", f->n_seqs);
        return -1;
    }
    f->df = d;
    return 0;
}

void magma_fwd_set_stop(magma_fwd *f, int (*stop)(void *ctx), void *ctx) {
    f->stop = stop;
    f->stop_ctx = ctx;
}

magma_arg magma_fwd_output_arg(const magma_fwd *f) {
    return f->output;
}

void magma_fwd_set_screen(magma_fwd *f, magma_headscreen *s) { f->screen = s; }

void magma_fwd_set_top(magma_fwd *f, uint32_t top) { f->top = top <= MAGMA_HEADSCREEN_MAX_TOP ? top : 0; }

// Guard: a queued forward awaiting its token holds the next position and the forward's buffers, so
// nothing else may encode, save or restore until magma_fwd_queue_feed or magma_fwd_queue_abort.
static int queue_idle(const magma_fwd *f, char *err, size_t err_len) {
    if (!f->q.pending) return 0;
    magma_errf(err, err_len, "the queued forward at position %u awaits its token (magma_fwd_queue_feed)", f->q.pos);
    return -1;
}

void magma_fwd_reset(magma_fwd *f) {
    if (f->states) memset(magma_buf_ptr(f->states), 0, f->states_len);
    _Float16 *mask = magma_buf_ptr(f->mask);
    for (uint64_t i = 0; i < f->n_kv_max; i++) mask[i] = MASK_HIDDEN;
    if (f->mtp_io) {
        _Float16 *mtp_mask = (_Float16 *)((uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_mask);
        for (uint64_t i = 0; i < f->n_kv_max; i++) mtp_mask[i] = MASK_HIDDEN;
        f->mtp_vis = 0;
    }
    f->mtp_done = 0;
    f->mtp_src = MTP_H_NONE;
    f->prompt_last = 0;
    memset(f->routed, 0, sizeof f->routed);
    memset(f->predicted, 0, sizeof f->predicted);
    for (int i = 0; i < MAGMA_PLE_MAX_NGRAM; i++) f->prev[i] = -1;
    if (f->df) magma_dflash_reset(f->df);
    f->n_pos = 0;
    f->qsa_pos = UINT32_MAX;
    f->pend = 0;
    f->step_n = 0;
    f->seq = ++f->seq_ctr;
}

uint32_t magma_fwd_position(const magma_fwd *f) { return f->n_pos; }

static int step_check(const magma_fwd *f, uint32_t n, char *err, size_t err_len) {
    if (n == 0 || n > MAGMA_FWD_MAX_STEP) {
        magma_errf(err, err_len, "steps of %u tokens, not 1 to %d", n, MAGMA_FWD_MAX_STEP);
        return -1;
    }
    // Guard: magma_fwd_step_keep rebuilds the n-gram convolution's window from the one before the
    // step and the step's rows still in it, which needs a step no longer than the window.
    const magma_hparams *hp = &f->m->hp;
    if (f->q4 && hp->ple_layer >= 0 && n > (hp->ple_conv - 1) * hp->ple_ngram) {
        magma_errf(err, err_len, "steps of %u tokens, longer than the n-gram convolution's window of %u", n,
                 (hp->ple_conv - 1) * hp->ple_ngram);
        return -1;
    }
    return 0;
}

int magma_fwd_set_step(magma_fwd *f, uint32_t n, char *err, size_t err_len) {
    if (step_check(f, n, err, err_len) != 0) return -1;
    if (n > 1 && f->n_seqs > 1) {  // as magma_fwd_set_seqs's guard
        magma_errf(err, err_len, "steps with %u sequences: one sequence drafts", f->n_seqs);
        return -1;
    }
    const uint32_t old = f->n_slot;
    const uint64_t len = layout_states(f, n);
    magma_buf *s = len ? magma_buf_new(f->gpu, len) : NULL;
    if (len && !s) {
        layout_states(f, old);
        magma_errf(err, err_len, "cannot allocate %llu bytes of states for steps of %u tokens", (unsigned long long)len, n);
        return -1;
    }
    if (f->states) magma_buf_free(f->states);
    f->states = s;
    f->states_len = len;
    f->n_slot = n;
    for (uint32_t il = 0; il < f->m->hp.n_layer; il++) {
        dn_layer *D = &f->dn[il];
        D->conv_state.buf = D->state.buf = D->conv_tape.buf = D->dn_tape.buf = s;
    }
    magma_fwd_reset(f);
    return 0;
}

uint32_t magma_fwd_max_step(const magma_fwd *f) { return f->n_slot; }

struct magma_fwd_checkpoint {
    const magma_fwd *f;
    uint64_t seq;  // the forward's at the save, 0 before any
    uint32_t n_pos;
    int32_t prev[MAGMA_PLE_MAX_NGRAM];
    uint32_t mtp_done;  // the MTP cache's cells of the sequence at the save, up to n_pos
    int mtp_has_h;      // 1 when mtp_row holds the trunk's state at n_pos - 1
    float *mtp_row;     // magma_hidden_len floats after states, NULL without the MTP draft at the checkpoint's creation
    uint8_t *raw;       // the raw indexer keys of each layer's incomplete pool (pack_raw), after mtp_row
    uint8_t states[];   // the forward's canon_len bytes (pack_states), then mtp_row, then raw
};

static int settle(magma_fwd *f, char *err, size_t err_len);

// Copies each DeltaNet layer's window and state, then the n-gram history, between states and
// packed, canon_len bytes in that order: into packed, or with to_fwd into states. Into packed only
// with no rows pending (settle).
static void pack_states(const magma_fwd *f, uint8_t *packed, int to_fwd) {
    if (!f->states) return;
    uint8_t *base = magma_buf_ptr(f->states);
    const uint64_t cb = conv_bytes(f), sb = state_bytes(f);
    for (uint32_t il = 0; il < f->m->hp.n_layer; il++) {
        if (f->m->layers[il].kind != MAGMA_LAYER_DELTANET) continue;
        uint8_t *conv = base + f->dn[il].conv_state.offset, *state = base + f->dn[il].state.offset;
        memcpy(to_fwd ? conv : packed, to_fwd ? packed : conv, cb);
        packed += cb;
        memcpy(to_fwd ? state : packed, to_fwd ? packed : state, sb);
        packed += sb;
    }
    const uint64_t pb = ple_bytes(f);
    if (pb) memcpy(to_fwd ? base + f->ple_state : packed, to_fwd ? packed : base + f->ple_state, pb);
}

// The raw indexer keys that attention layer il's incomplete pool holds before position n, in its
// ring (raw_rows), and their bytes: 0 at a pool's start and without an indexer.
static uint8_t *raw_tail(const magma_fwd *f, uint32_t il, uint32_t n, uint64_t *bytes) {
    *bytes = 0;
    if (!f->q4) return NULL;
    const magma_hparams *hp = &f->m->hp;
    const at_layer *A = &f->at[il];
    const uint64_t hrow = (uint64_t)hp->idx_head_dim * sizeof(_Float16);
    const uint32_t tail = n % hp->idx_pool;
    *bytes = tail * hrow;
    return (uint8_t *)magma_buf_ptr(A->iraw.buf) + A->iraw.offset + (n - tail) % f->raw_rows * hrow;
}

// A checkpoint's slot for one layer's raw_tail.
static uint64_t raw_slot(const magma_fwd *f) {
    return f->q4 ? (uint64_t)(f->m->hp.idx_pool - 1) * f->m->hp.idx_head_dim * sizeof(_Float16) : 0;
}

// Copies each attention layer's raw_tail before n_pos, and the MTP layer's before mtp_done, between
// the rings and raw, a raw_slot for each layer il up to n_layer: into raw, or with to_fwd into the
// rings, whose rows the positions encoded since the save may have written over.
static void pack_raw(const magma_fwd *f, uint8_t *raw, uint32_t n_pos, uint32_t mtp_done, int to_fwd) {
    const uint32_t nl = f->m->hp.n_layer;
    for (uint32_t il = 0; il <= nl; il++) {
        if (il == nl ? !f->mtp_w : f->m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        uint64_t bytes;
        uint8_t *ring = raw_tail(f, il, il == nl ? mtp_done : n_pos, &bytes), *slot = raw + il * raw_slot(f);
        if (bytes) memcpy(to_fwd ? ring : slot, to_fwd ? slot : ring, bytes);
    }
}

magma_fwd_checkpoint *magma_fwd_checkpoint_new(const magma_fwd *f) {
    const size_t row = f->mtp_w ? (size_t)magma_hidden_len(&f->m->hp) * sizeof(float) : 0;
    const size_t at = (f->canon_len + _Alignof(float) - 1) / _Alignof(float) * _Alignof(float);
    magma_fwd_checkpoint *c = calloc(1, sizeof *c + at + row + (f->m->hp.n_layer + 1) * raw_slot(f));
    if (!c) return NULL;
    c->f = f;
    if (row) c->mtp_row = (float *)(c->states + at);
    c->raw = c->states + at + row;
    return c;
}

void magma_fwd_checkpoint_free(magma_fwd_checkpoint *c) { free(c); }

// Where a step's token t's state for the MTP draft is in pscratch: qwen35moe's after the output
// norm in the head's rows, qwen4exp's hc streams in the residual rows the head mixer reads.
static uint64_t step_h(const magma_fwd *f, uint32_t t) {
    return f->q4 ? f->p.x + (uint64_t)t * f->res_len * sizeof(float)
                 : f->p.h + (uint64_t)t * f->m->hp.n_embd * sizeof(float);
}

// The trunk's state at n_pos - 1 for the MTP draft on the host (mtp_source), NULL for none.
static const float *mtp_state(const magma_fwd *f) {
    if (f->n_pos == 0) return NULL;
    switch (f->mtp_src) {
    case MTP_H_NONE:
        return NULL;
    case MTP_H_ROWS:
        return (const float *)((const uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_rows);
    case MTP_H_TOKEN:
        return magma_fwd_hidden(f);
    case MTP_H_STEP:
        return (const float *)((const uint8_t *)magma_buf_ptr(f->pcur) + step_h(f, f->n_pos - 1 - f->step_pos));
    }
    abort();  // an mtp_source this switch does not know
}

int magma_fwd_save(magma_fwd *f, magma_fwd_checkpoint *c, char *err, size_t err_len) {
    if (settle(f, err, err_len)) return -1;
    pack_states(f, c->states, 0);
    memcpy(c->prev, f->prev, sizeof f->prev);
    c->seq = f->seq;
    c->n_pos = f->n_pos;
    const float *h = c->mtp_row ? mtp_state(f) : NULL;
    c->mtp_done = c->mtp_row ? (f->mtp_done < f->n_pos ? f->mtp_done : f->n_pos) : 0;
    c->mtp_has_h = h != NULL;
    if (h) memcpy(c->mtp_row, h, (size_t)magma_hidden_len(&f->m->hp) * sizeof(float));
    pack_raw(f, c->raw, c->n_pos, c->mtp_done, 0);
    return 0;
}

int magma_fwd_restore(magma_fwd *f, magma_fwd_checkpoint *c, char *err, size_t err_len) {
    if (queue_idle(f, err, err_len)) return -1;
    if (c->f != f || c->seq == 0) {
        magma_errf(err, err_len, "the checkpoint was not saved from this forward");
        return -1;
    }
    // A reset or restore since the save may have rewritten cache rows below the saved position.
    if (c->seq != f->seq) {
        magma_errf(err, err_len, "the checkpoint at position %u predates a reset or restore", c->n_pos);
        return -1;
    }
    if (kv_room(f, c->n_pos, err, err_len) != 0) return -1;  // a cache made smaller since dropped its cells
    pack_states(f, c->states, 1);
    f->pend = 0;
    f->step_n = 0;
    if (f->mtp_w) {
        // The cells below the saved position stay as the save left them, as the trunk's rows do.
        f->mtp_done = c->mtp_row ? c->mtp_done : 0;
        f->mtp_src = c->mtp_has_h ? MTP_H_ROWS : MTP_H_NONE;
        if (c->mtp_has_h)
            memcpy((uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_rows, c->mtp_row,
                   (size_t)magma_hidden_len(&f->m->hp) * sizeof(float));
    }
    pack_raw(f, c->raw, c->n_pos, c->mtp_done, 1);
    memcpy(f->prev, c->prev, sizeof f->prev);
    _Float16 *mask = magma_buf_ptr(f->mask);
    for (uint32_t i = c->n_pos; i < f->n_pos; i++) mask[i] = MASK_HIDDEN;
    f->n_pos = c->n_pos;
    f->qsa_pos = UINT32_MAX;
    f->seq = ++f->seq_ctr;
    return 0;
}

uint64_t magma_fwd_model_key(const magma_fwd *f) { return magma_model_key(f->m); }
uint64_t magma_fwd_states_key(const magma_fwd *f) { return magma_model_states_key(f->m); }

static uint64_t head_hash(const magma_model *m, const magma_tensor *t) {
    return magma_fnv64(magma_tensor_data(m, t), t->size < MAGMA_AHEAD_FIT_KEY_BYTES ? t->size : MAGMA_AHEAD_FIT_KEY_BYTES);
}

uint64_t magma_model_states_key(const magma_model *m) {
    const uint64_t parts[3] = {magma_model_key(m), head_hash(m, m->layers[0].exps[MAGMA_PROJ_GATE]),
                               m->ple_embd ? head_hash(m, m->ple_embd) : 0};
    uint64_t key = magma_fnv64(parts, sizeof parts);
    if (magma_gguf_find(&m->gguf, MAGMA_MIX_KEY))
        for (uint32_t il = 0; il < m->hp.n_layer; il++) {
            const magma_tensor *gate = m->layers[il].exps[MAGMA_PROJ_GATE];
            const uint64_t layer[3] = {key, gate->type, head_hash(m, gate)};
            key = magma_fnv64(layer, sizeof layer);
        }
    if (m->hp.n_expert_used == m->hp.n_expert_norm) return key;
    const uint64_t fewer[3] = {key, m->hp.n_expert_used, m->hp.n_expert_norm};
    return magma_fnv64(fewer, sizeof fewer);
}

void magma_fwd_state_format(const magma_fwd *f, uint32_t *kv_f16, int *v4, int *mtp) {
    *kv_f16 = f->kv_q8 ? f->kv_f16 : 0;
    *v4 = f->kv_v4;
    *mtp = f->mtp_w != NULL;
}

int magma_fwd_state_of(const magma_fwd *f, const magma_fwd_checkpoint *c, magma_fwd_state_pos *s, char *err,
                       size_t err_len) {
    if (c->f != f || c->seq == 0 || c->seq != f->seq) {
        magma_errf(err, err_len, "the checkpoint cannot be restored on this forward any more");
        return -1;
    }
    *s = (magma_fwd_state_pos){.n_pos = c->n_pos, .mtp_done = c->mtp_done, .mtp_has_h = c->mtp_has_h};
    return 0;
}

// The pieces of a part as they are gathered, and the most bytes the part takes at any position.
typedef struct {
    struct iovec *v;
    int n;
    uint64_t room;
} part_pieces;

static void piece(part_pieces *p, void *at, uint64_t bytes, uint64_t room) {
    p->room += room;
    if (bytes) p->v[p->n++] = (struct iovec){at, (size_t)bytes};
}

// The rows [from, to) of an array of `row` bytes each that lie below n; none when to is not past from.
static void piece_rows(part_pieces *p, const magma_arg *a, uint64_t row, uint32_t from, uint32_t to, uint32_t n) {
    if (to <= from) return;
    const uint32_t have = n < to ? n : to;
    piece(p, (uint8_t *)magma_buf_ptr(a->buf) + a->offset + from * row, have > from ? (have - from) * row : 0, (to - from) * row);
}

static int hand_part(part_pieces *p, uint32_t i, magma_fwd_state_io io, void *ctx) {
    const uint64_t page = MAGMA_FWD_STATE_PAGE;
    const magma_fwd_state_part part = {.i = i, .room = (p->room + page - 1) / page * page, .v = p->v, .n = p->n};
    const int rc = io(ctx, &part);
    p->n = 0;
    p->room = 0;
    return rc;
}

// Hands io each part of state s (fwd.h's order): the checkpoint's states, tokens, MTP row and raw
// indexer keys from c, or with c NULL those of the forward that a restore writes (the states, f->prev,
// the draft's row, the rings), and the cache rows from the forward either way, which the writer only
// reads. -1 when io stops.
static int state_parts(magma_fwd *f, const magma_fwd_checkpoint *c, const magma_fwd_state_pos *s,
                       magma_fwd_state_io io, void *ctx) {
    const magma_hparams *hp = &f->m->hp;
    const uint32_t nl = hp->n_layer;
    // At most two pieces a DeltaNet layer, or one raw tail an attention layer, and three more in part
    // 0; five a layer, the draft's among them, in a part of rows.
    part_pieces p = {.v = malloc((5 * (size_t)nl + 8) * sizeof *p.v)};
    if (!p.v) return -1;
    const uint64_t cb = conv_bytes(f), sb = state_bytes(f), pb = ple_bytes(f);
    uint8_t *packed = c ? (uint8_t *)c->states : NULL;  // the checkpoint is the writer's: io only reads it
    uint8_t *base = f->states ? magma_buf_ptr(f->states) : NULL;
    for (uint32_t il = 0; il < nl; il++) {
        if (f->m->layers[il].kind != MAGMA_LAYER_DELTANET) continue;
        piece(&p, c ? packed : base + f->dn[il].conv_state.offset, cb, cb);
        piece(&p, c ? packed + cb : base + f->dn[il].state.offset, sb, sb);
        if (c) packed += cb + sb;
    }
    if (pb) piece(&p, c ? packed : base + f->ple_state, pb, pb);
    piece(&p, c ? (void *)c->prev : f->prev, sizeof f->prev, sizeof f->prev);
    if (f->mtp_w) {
        const uint64_t hw = (uint64_t)magma_hidden_len(hp) * sizeof(float);
        piece(&p, c ? (void *)c->mtp_row : (uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_rows, s->mtp_has_h ? hw : 0, hw);
    }
    for (uint32_t il = 0; f->q4 && il <= nl; il++) {
        if (il == nl ? !f->mtp_w : f->m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        uint64_t bytes;
        uint8_t *tail = raw_tail(f, il, il == nl ? s->mtp_done : s->n_pos, &bytes);
        piece(&p, c ? c->raw + il * raw_slot(f) : tail, bytes, raw_slot(f));
    }
    int rc = hand_part(&p, 0, io, ctx);
    const uint64_t row = f->kv_dim * sizeof(_Float16), rowq = magma_k_q8_bytes(f->kv_dim),
                   row_idx = f->q4 ? hp->idx_head_dim * sizeof(_Float16) : 0;
    for (uint32_t i = 1; !rc && i < magma_fwd_state_parts(s); i++) {
        const uint32_t from = (i - 1) * MAGMA_FWD_STATE_ROWS, to = from + MAGMA_FWD_STATE_ROWS;
        for (uint32_t il = 0; il <= nl; il++) {
            const int mtp = il == nl;
            if (mtp ? !f->mtp_w : f->m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
            const at_layer *A = &f->at[il];  // the trunk's caches, or the draft's in mtp_io
            const uint32_t n = mtp ? s->mtp_done : s->n_pos, to16 = A->q8 && to > f->kv_f16 ? f->kv_f16 : to;
            piece_rows(&p, &A->kcache, row, from, to16, n);
            piece_rows(&p, &A->vcache, row, from, to16, n);
            if (A->q8) {
                piece_rows(&p, &A->kq, rowq, from, to, n);
                piece_rows(&p, &A->vq, rowq, from, to, n);
            }
            if (f->q4) piece_rows(&p, &A->ipool, row_idx, from / hp->idx_pool, to / hp->idx_pool, n / hp->idx_pool);
        }
        rc = hand_part(&p, i, io, ctx);
    }
    free(p.v);
    return rc ? -1 : 0;
}

uint32_t magma_fwd_state_parts(const magma_fwd_state_pos *s) {
    return 1 + (s->n_pos + MAGMA_FWD_STATE_ROWS - 1) / MAGMA_FWD_STATE_ROWS;
}

typedef struct {
    uint64_t at, end;
} part_span;

static int count_part(void *ctx, const magma_fwd_state_part *p) {
    part_span *s = ctx;
    s->end = s->at;
    for (int k = 0; k < p->n; k++) s->end += p->v[k].iov_len;
    s->at += p->room;
    return 0;
}

uint64_t magma_fwd_state_bytes(const magma_fwd *f, const magma_fwd_state_pos *s) {
    part_span span = {0};
    // Only counts: the forward's pointers are taken, never written.
    return state_parts((magma_fwd *)f, NULL, s, count_part, &span) == 0 ? span.end : 0;
}

int magma_fwd_state_write(const magma_fwd *f, const magma_fwd_checkpoint *c, magma_fwd_state_io io, void *ctx,
                          char *err, size_t err_len) {
    magma_fwd_state_pos s;
    if (magma_fwd_state_of(f, c, &s, err, err_len) != 0) return -1;
    // The writer's io only reads the parts handed to it.
    if (state_parts((magma_fwd *)f, c, &s, io, ctx) != 0) {
        magma_errf(err, err_len, "stopped");
        return -1;
    }
    return 0;
}

int magma_fwd_state_read(magma_fwd *f, const magma_fwd_state_pos *s, magma_fwd_state_io io, void *ctx, char *err,
                         size_t err_len) {
    magma_fwd_reset(f);
    // Guard: the next token needs a position below n_ctx, and the draft's cells and row exist only
    // with the draft, the row only after a position.
    if (s->n_pos == 0 || s->n_pos >= f->n_ctx || s->mtp_done > s->n_pos || ((s->mtp_done || s->mtp_has_h) && !f->mtp_w)) {
        magma_errf(err, err_len, "a state of %u positions and %u draft cells does not fit this forward (context %u, %s)",
                   s->n_pos, s->mtp_done, f->n_ctx, f->mtp_w ? "MTP draft" : "no MTP draft");
        return -1;
    }
    if (kv_room(f, s->n_pos, err, err_len) != 0) return -1;
    if (state_parts(f, NULL, s, io, ctx) != 0) {
        magma_fwd_reset(f);
        magma_errf(err, err_len, "stopped");
        return -1;
    }
    _Float16 *mask = magma_buf_ptr(f->mask);
    for (uint32_t i = 0; i < s->n_pos; i++) mask[i] = 0;
    f->n_pos = s->n_pos;
    if (f->mtp_w) {
        f->mtp_done = s->mtp_done;
        f->mtp_src = s->mtp_has_h ? MTP_H_ROWS : MTP_H_NONE;
    }
    return 0;
}

void magma_fwd_write_route(const magma_fwd *f, uint32_t pos, uint32_t il, FILE *out) {
    const uint32_t nu = f->m->hp.n_expert_used;
    const magma_fwd_route rt = magma_fwd_routing(f, il);
    if (!rt.ids) return;
    fprintf(out, "route %u %u ids=", pos, il);
    for (uint32_t s = 0; s < nu; s++) fprintf(out, "%s%d", s ? "," : "", rt.ids[s]);
    fprintf(out, " weights=");
    for (uint32_t s = 0; s < nu; s++) fprintf(out, "%s%.6f", s ? "," : "", rt.weights[s]);
    fprintf(out, " next=");
    if (!rt.next) fprintf(out, "-");
    for (uint32_t s = 0; rt.next && s < nu; s++) fprintf(out, "%s%d", s ? "," : "", rt.next[s]);
    fprintf(out, "\n");
}

void magma_fwd_set_router_inputs(magma_fwd *f, int on) { f->router_inputs = on; }

const _Float16 *magma_fwd_router_input(const magma_fwd *f, uint32_t il) {
    if (il >= f->m->hp.n_layer) return NULL;
    return (const _Float16 *)((const uint8_t *)magma_buf_ptr(f->route) + f->router_in + il * f->router_in_stride);
}

int magma_fwd_keep_prompt_inputs(magma_fwd *f, uint32_t every, uint32_t rows, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    if (f->kept || every == 0 || rows == 0) {
        magma_errf(err, err_len, f->kept ? "the prompt's router inputs are kept already" : "no router inputs to keep");
        return -1;
    }
    const uint64_t bytes = (uint64_t)hp->n_layer * rows * hp->n_embd * sizeof(_Float16);
    const uint64_t ids = (uint64_t)hp->n_layer * rows * every * hp->n_expert_used * sizeof(int32_t);
    if (!(f->kept = magma_buf_new(f->gpu, bytes)) || !(f->kept_ids = magma_buf_new(f->gpu, ids))) {
        if (f->kept) magma_buf_free(f->kept);
        f->kept = NULL;
        magma_errf(err, err_len, "out of memory for %llu MB of router inputs", (unsigned long long)((bytes + ids) >> 20));
        return -1;
    }
    f->kept_every = every;
    f->kept_rows = rows;
    return 0;
}

const _Float16 *magma_fwd_prompt_inputs(const magma_fwd *f, uint32_t il) {
    if (!f->kept || il >= f->m->hp.n_layer) return NULL;
    return (const _Float16 *)magma_buf_ptr(f->kept) + (uint64_t)il * f->kept_rows * f->m->hp.n_embd;
}

const int32_t *magma_fwd_prompt_routes(const magma_fwd *f, uint32_t il) {
    const magma_hparams *hp = &f->m->hp;
    if (!f->kept_ids || il >= hp->n_layer) return NULL;
    return (const int32_t *)magma_buf_ptr(f->kept_ids) + (uint64_t)il * f->kept_rows * f->kept_every * hp->n_expert_used;
}

void magma_fwd_free(magma_fwd *f) {
    if (!f) return;
    if (f->kept) magma_buf_free(f->kept);
    if (f->kept_ids) magma_buf_free(f->kept_ids);
    if (f->st.on) {
        pthread_mutex_lock(&f->st.lock);
        atomic_store(&f->st.stop, 1);
        pthread_cond_signal(&f->st.cond);
        pthread_mutex_unlock(&f->st.lock);
        pthread_join(f->st.thread, NULL);
        pthread_cond_destroy(&f->st.cond);
        pthread_mutex_destroy(&f->st.lock);
        free(f->st.expect);
        free(f->st.seen);
        magma_buf_free(f->st.split_buf);
        magma_fence_free(f->st.fence);
    }
    magma_fence_free(f->q.fence);
    if (f->ahead_fit) magma_buf_free(f->ahead_fit);
    if (f->router16) magma_buf_free(f->router16);
    free(f->router16_t);
    if (f->mtp_io) magma_buf_free(f->mtp_io);
    if (f->mtp_w) magma_buf_free(f->mtp_w);
    free(f->mtp_off);
    if (f->qsa) magma_buf_free(f->qsa);
    if (f->ple_w) magma_buf_free(f->ple_w);
    if (f->pmask) magma_buf_free(f->pmask);
    if (f->pscratch) magma_buf_free(f->pscratch);
    if (f->io) magma_buf_free(f->io);
    if (f->route) magma_buf_free(f->route);
    if (f->scratch) magma_buf_free(f->scratch);
    if (f->mask) magma_buf_free(f->mask);
    if (f->caches) magma_buf_free(f->caches);
    kv_cells_free(&f->kv);
    if (f->states) magma_buf_free(f->states);
    for (uint32_t i = 0; i < f->n_seqs; i++)
        if (i != f->cur) seq_free(&f->seqs[i]);
    free(f->ple_pre);
    if (f->ple_group) {
        dispatch_group_wait(f->ple_group, DISPATCH_TIME_FOREVER);
        dispatch_release(f->ple_group);
    }
    if (f->ahead_group) {
        dispatch_group_wait(f->ahead_group, DISPATCH_TIME_FOREVER);
        dispatch_release(f->ahead_group);
    }
    free(f->ple_raw);  // after the wait: a fetch writes it and reads prep_rows
    free(f->prep_rows);
    free(f->uni);
    free(f->seen);
    free(f->guess);
    free(f->guess_routes);
    free(f->n_guess);
    free(f->guess_key);
    free(f);
}

// The fast mode's rule for the dense products: the register tile on every
// product of a type it takes, else the matrix-vector kernels, at every step size, so a row's kernel
// never depends on the step's. At 8 vectors the tile took the dense products of a Qwen4 step in
// 24.7 ms against 66.8 ms matrix-vector.
_Static_assert(MAGMA_FWD_MAX_STEP <= MAGMA_K_RT_MAX_TOK, "a step's products fit the register tile");

// The partial sums a caller that adds them takes from dense_n's product of t, [parts][n_tok][rows]:
// the register tile's split along K in the fast mode (magma_k_matmul_rt_parts), else 1.
static uint32_t dense_parts(const magma_fwd *f, const magma_tensor *t) {
    return f->fast && magma_k_matmul_rt_has(t->type)
               ? magma_k_matmul_rt_parts(t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1])
               : 1;
}

// y[i] = W x[i] over rows rows of t from w (its first launched row), for each of n_tok vectors, as
// parts partial sums (1, or dense_parts for a caller that adds them): each bit for bit its own
// 1-vector product, in the fast mode bit for bit its own product through the same kernel at any
// n_tok and in any slice of t's rows.
static int dense_n(const magma_fwd *f, magma_batch *b, const magma_tensor *t, uint32_t rows, uint32_t n_tok,
                   uint32_t parts, magma_arg w, magma_arg x, magma_arg y, char *err, size_t err_len) {
    const uint32_t k = (uint32_t)t->ne[0];
    if (f->fast && magma_k_matmul_rt_has(t->type))
        return magma_k_matmul_rt(b, t->type, k, rows, (uint32_t)t->ne[1], n_tok, parts, w, x, y, err, err_len);
    // Guard: the matrix-vector kernels leave one sum.
    if (parts != 1) {
        magma_errf(err, err_len, "%.*s: %u partial sums from the matrix-vector kernels", (int)t->name.len,
                   t->name.ptr, parts);
        return -1;
    }
    return magma_k_matvec_n(b, t->type, k, rows, n_tok, w, x, y, err, err_len);
}

// The same over every row of t (magma_model_open fixed its shape), as one sum.
static int matvec_n(const magma_fwd *f, magma_batch *b, const magma_tensor *t, magma_arg w, uint32_t n_tok, magma_arg x,
                    magma_arg y, char *err, size_t err_len) {
    return dense_n(f, b, t, (uint32_t)t->ne[1], n_tok, 1, w, x, y, err, err_len);
}
static int matvec(const magma_fwd *f, magma_batch *b, const magma_tensor *t, magma_arg w, magma_arg x, magma_arg y,
                  char *err, size_t err_len) {
    return matvec_n(f, b, t, w, 1, x, y, err, err_len);
}

// The same over rows first_row to first_row + rows - 1 of t, which the launcher checks against w's
// buffer and alignment.
static int rows_matvec_n(const magma_fwd *f, magma_batch *b, const magma_tensor *t, magma_arg w, uint64_t first_row,
                         uint32_t rows, uint32_t n_tok, magma_arg x, magma_arg y, char *err, size_t err_len) {
    w.offset += first_row * magma_tensor_row_bytes(t);
    return dense_n(f, b, t, rows, n_tok, 1, w, x, y, err, err_len);
}

// y[t] = W x[t] over every row of t for each of n_tok vectors.
static int matmul(magma_batch *b, const magma_tensor *t, magma_arg w, uint32_t n_tok, magma_arg x, magma_arg y, char *err,
                  size_t err_len) {
    return magma_k_matmul(b, t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1], n_tok, w, x, y, err, err_len);
}

static magma_arg p_arg(const magma_fwd *f, uint64_t offset) { return (magma_arg){f->pcur, offset}; }

// Product of rows first_row to first_row + rows - 1 of t, for magma_k_matmul_group.
static magma_k_mm mm_rows(const magma_tensor *t, magma_arg w, uint64_t first_row, uint32_t rows, uint32_t n_tok, magma_arg x,
                        magma_arg y) {
    w.offset += first_row * magma_tensor_row_bytes(t);
    return (magma_k_mm){t->type, (uint32_t)t->ne[0], rows, n_tok, w, x, y};
}

static magma_k_mm mm_all(const magma_tensor *t, magma_arg w, uint32_t n_tok, magma_arg x, magma_arg y) {
    return mm_rows(t, w, 0, (uint32_t)t->ne[1], n_tok, x, y);
}

// The n products at p of a batched prompt, their halves in pscratch's regions from offset `from` to
// offset `to` (fwd_p's), which hold nothing by then.
static int mm_group(const magma_fwd *f, magma_batch *b, const magma_k_mm *p, uint32_t n, uint64_t from, uint64_t to,
                    char *err, size_t err_len) {
    return magma_k_matmul_group(b, p, n, p_arg(f, from), to - from, err, err_len);
}

// The batched prompt's router product. A BF16 copy goes through the kernel that stages it as half,
// as the F32 kernel stages the file's values: the BF16 kernel stages its inputs as bfloat (8 bits
// of mantissa against half's 11), which moves routes.
static int router_matmul(const magma_fwd *f, magma_batch *b, uint32_t il, uint32_t n_tok, magma_arg x, magma_arg y,
                         char *err, size_t err_len) {
    const magma_tensor *t = router_of(f, il);
    if (t == magma_layer_at(f->m, il)->router) return matmul(b, t, f->ff[il].router, n_tok, x, y, err, err_len);
    return magma_k_matmul_bf16_as_f32(b, (uint32_t)t->ne[0], (uint32_t)t->ne[1], n_tok, f->ff[il].router, x, y, err,
                                      err_len);
}

// The products of n_tok tokens: a prompt's through matmul (mm), a decode call's through matvec_n,
// each token's row bit for bit one token's.
static int prod(const magma_fwd *f, magma_batch *b, int mm, const magma_tensor *t, magma_arg w, uint32_t n_tok,
                magma_arg x, magma_arg y, char *err, size_t err_len) {
    return mm ? matmul(b, t, w, n_tok, x, y, err, err_len) : matvec_n(f, b, t, w, n_tok, x, y, err, err_len);
}

// Where a decode call's intermediates go for its n tokens, each [n][...] with the tokens' rows back
// to back: scratch and io for one token (magma_fwd_token), the batched prompt's regions for a step
// (magma_fwd_steps) or a prompt's micro-batch (rows_batch, whose products are matmul's, mm). x is the
// residual stream, onorm, ologits, opart and obest the head's (opart_stride bytes per token, a step's
// picks ALIGN apart); h to ffn magma_fwd_layer's; qkv to core the DeltaNet mixer's; qfull to tmp
// the attention's; rlogits to sd the MoE block's, whose routes go to the layer's route slots; tok a
// step's token ids. qwen4exp: xn to hgate the hyper-connection mixer's (one token's bottleneck in
// place, bot lo and inj after its rank values), pemb to pconv the n-gram block's.
typedef struct {
    uint32_t n;
    int mm;
    magma_arg x, onorm, ologits, opart, obest;
    uint64_t opart_stride;
    magma_arg h, mix, res, h2, ffn;
    magma_arg qkv, conv, z, beta, alpha, core;
    magma_arg qfull, k, v, attn, tmp;
    magma_arg rlogits, eg, eu, ed, sg, su, sd;
    magma_arg xn, lo, bot, inj, hgate;
    magma_arg pemb, pkey, pval, pgated, pconv;
} fwd_rows;

static fwd_rows rows_one(const magma_fwd *f) {
    magma_buf *s = f->scratch, *io = f->io;
    return (fwd_rows){
        .n = 1,
        .x = {io, 0},
        .onorm = {io, f->io_normed},
        .ologits = {io, f->io_logits},
        .opart = {io, f->io_part},
        .obest = {io, f->io_best},
        .h = {s, f->node[MAGMA_FWD_ATTN_NORM]},
        .mix = {s, f->node[MAGMA_FWD_MIX]},
        .res = {s, f->node[MAGMA_FWD_ATTN_RESIDUAL]},
        .h2 = {s, f->node[MAGMA_FWD_POST_NORM]},
        .ffn = {s, f->node[MAGMA_FWD_FFN]},
        .qkv = {s, f->qkv},
        .conv = {s, f->conv},
        .z = {s, f->z},
        .beta = {s, f->beta},
        .alpha = {s, f->alpha},
        .core = {s, f->core},
        .qfull = {s, f->qfull},
        .k = {s, f->k},
        .v = {s, f->v},
        .attn = {s, f->attn},
        .tmp = {s, f->tmp},
        .rlogits = {s, f->logits},
        .eg = {s, f->eg},
        .eu = {s, f->eu},
        .ed = {s, f->ed},
        .sg = {s, f->sg},
        .su = {s, f->su},
        .sd = {s, f->sd},
        .xn = {s, f->xn},
        .lo = {s, f->lo},
        .bot = {s, f->lo},
        .inj = {s, f->lo + (uint64_t)f->m->hp.hc_rank * sizeof(float)},
        .hgate = {s, f->hgate},
        .pemb = {io, f->io_ple},
        .pkey = {s, f->pkey},
        .pval = {s, f->pval},
        .pgated = {s, f->pgated},
        .pconv = {s, f->pconv},
    };
}

// A step's: the normed input and the post-mixer norm share h, the mixer's and the MoE block's
// outputs mix, each dead before the other is written.
static fwd_rows rows_step(const magma_fwd *f, uint32_t n) {
    magma_buf *p = f->pcur;
    return (fwd_rows){
        .n = n,
        .x = {p, f->p.x},
        .onorm = {p, f->p.h},
        .ologits = {p, f->p.slog},
        .opart = {p, f->p.spart},
        .obest = {p, f->p.sbest},
        .opart_stride = align_up(magma_k_argmax_part_bytes(f->m->hp.n_vocab)),
        .h = {p, f->p.h},
        .mix = {p, f->p.mix},
        .res = {p, f->p.res},
        .h2 = {p, f->p.h},
        .ffn = {p, f->p.mix},
        .qkv = {p, f->p.qkv},
        .conv = {p, f->p.conv},
        .z = {p, f->p.z},
        .beta = {p, f->p.beta},
        .alpha = {p, f->p.alpha},
        .core = {p, f->p.core},
        .qfull = {p, f->p.qfull},
        .k = {p, f->p.k},
        .v = {p, f->p.v},
        .attn = {p, f->p.attn},
        .tmp = {f->scratch, f->tmp},
        .rlogits = {p, f->p.logits},
        .eg = {p, f->p.eg},
        .eu = {p, f->p.eu},
        .ed = {p, f->p.ed},
        .sg = {p, f->p.sg},
        .su = {p, f->p.su},
        .sd = {p, f->p.sd},
        .xn = {p, f->p.xn},
        .lo = {p, f->p.lo},
        .bot = {p, f->p.bot},
        .inj = {p, f->p.inj},
        .hgate = {p, f->p.hgate},
        .pemb = {p, f->p.pemb},
        .pkey = {p, f->p.pkey},
        .pval = {p, f->p.pval},
        .pgated = {p, f->p.hgate},  // free until the mixer after the n-gram block
        .pconv = {p, f->p.pkey},    // the key, once the gate has read it
    };
}

// A prompt's micro-batch of n tokens: a step's regions, matmul's products.
static fwd_rows rows_batch(const magma_fwd *f, uint32_t n) {
    fwd_rows r = rows_step(f, n);
    r.mm = 1;
    return r;
}

// The MTP cells' chunk of n tokens, 1 to MAGMA_MATVEC_MAX_TOK (mtp_cells): what mtp_in, hc_mix and
// cache_cells write, matvec_n's products; the rest unset, which they do not read.
static fwd_rows rows_mtp(const magma_fwd *f, uint32_t n) {
    magma_buf *p = f->pcur;
    return (fwd_rows){
        .n = n,
        .x = {p, f->p.mx},
        .h = {p, f->p.mh},
        .k = {p, f->p.mk},
        .v = {p, f->p.mv},
        .xn = {p, f->p.mxn},
        .lo = {p, f->p.mlo},
        .bot = {p, f->p.mbot},
        .inj = {p, f->p.minj},
        .hgate = {p, f->p.mhgate},
    };
}


// qwen4exp's hyper-connection mixer (ref.c's hc_mix) for r's tokens on their residuals res,
// [n][hc][n_embd]: the grouped norm into xn; the bottleneck into lo, as up to HC_PARTS partial
// sums (dense_parts), then bot and the injections into inj when down has their rows; the gate into
// hgate (a batched prompt's mixer may skip it, magma_k_matmul_hc_mixed); the mixed streams into
// out, [n][n_embd]. A batched prompt's products take their halves where the gate goes later, then
// in the n-gram block's keys. A non-NULL pending is a block's output whose
// combine (hc_combine, with the injections inj still holds) the norm takes first, in one launch.
static int hc_mix(magma_fwd *f, magma_batch *b, const fwd_rows *r, const magma_arg *pending, magma_arg norm,
                  const magma_tensor *down, magma_arg down_w, const magma_tensor *up, magma_arg up_w, magma_arg res,
                  magma_arg out, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint32_t nt = r->n, rows = (uint32_t)down->ne[1], parts = r->mm ? 1 : dense_parts(f, down);
    const float eps = (float)hp->rms_eps;
    const fwd_p *P = &f->p;
    const magma_k_mm mm_down = mm_all(down, down_w, nt, r->xn, r->lo), mm_up = mm_all(up, up_w, nt, r->bot, r->hgate);
    const int fused = magma_k_matmul_hc_mixed_fused(up->type, hp->n_embd, hp->hc, nt);
    return (pending ? magma_k_hc_combine_norm(b, hp->n_embd, hp->hc, nt, eps, *pending, r->inj, res, norm, r->xn,
                                              err, err_len)
                    : magma_k_rms_norm_rows(b, hp->n_embd, hp->hc * nt, hp->hc, eps, res, norm, r->xn, err,
                                            err_len)) ||
                   (r->mm ? mm_group(f, b, &mm_down, 1, P->hgate, P->lo, err, err_len)
                          : dense_n(f, b, down, rows, nt, parts, down_w, r->xn, r->lo, err, err_len)) ||
                   magma_k_hc_bottleneck(b, hp->hc, hp->hc_rank, rows, nt, parts, r->lo, r->bot, r->inj, err,
                                       err_len) ||
                   (r->mm && !fused
                        ? mm_group(f, b, &mm_up, 1, P->pkey, P->pval, err, err_len) ||
                              magma_k_hc_mixed(b, hp->n_embd, hp->hc, nt, r->xn, r->hgate, out, err, err_len)
                    : r->mm ? magma_k_matmul_hc_mixed(b, up->type, (uint32_t)up->ne[0], hp->n_embd, hp->hc, nt, up_w,
                                                      r->bot, r->xn, r->hgate, out, err, err_len)
                    // dense_n's register tile in fast mode, its matrix-vector kernels otherwise
                    : f->fast && magma_k_matmul_rt_has(up->type)
                        ? magma_k_matmul_rt_hc_mixed(b, up->type, (uint32_t)up->ne[0], hp->n_embd, hp->hc, nt, up_w,
                                                     r->bot, r->xn, r->hgate, out, err, err_len)
                        : magma_k_matvec_hc_mixed(b, up->type, (uint32_t)up->ne[0], hp->n_embd, hp->hc, nt, up_w,
                                                  r->bot, r->xn, r->hgate, out, err, err_len))
               ? -1
               : 0;
}

// r's blocks' outputs into their residuals res (ref.c's hc_combine), weighted by the injections of
// the last hc_mix, a layer's, whose down has their rows (the loader's shapes).
static int hc_combine(magma_fwd *f, magma_batch *b, const fwd_rows *r, magma_arg block, magma_arg res, char *err,
                      size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    return magma_k_hc_combine(b, hp->n_embd, hp->hc, r->n, block, r->inj, res, err, err_len);
}

// The n-gram rows of a decode step come from the SSD (read_ple_row): read and decoded in order
// inside ple they took 2.2 to 3.5 ms a token with the GPU idle. ple_launch reads
// and decodes a step's rows across the cores, the reads overlapping, while the host encodes the
// layers before ple_layer, whose batches already committed do not read them; ple_wait waits for
// them. The n-gram embedding they fill is read by no batch in flight meanwhile: steps end their
// batch before the next starts.
static void ple_head(void *ctx, size_t i) {
    magma_fwd *f = ctx;
    char err[sizeof f->ple_err];
    uint8_t raw[PLE_ROW_MAX];  // magma_fwd_new checks the row's bytes
    // rows below the table's count: the loader's check
    if ((read_ple_row(f->m, f->ple_src[i], raw, err, sizeof err) ||
         decode_bytes(f->m->ple_embd, raw, f->ple_dst + i * f->m->hp.ple_head_dim, err, sizeof err)) &&
        !atomic_exchange(&f->ple_failed, 1))
        memcpy(f->ple_err, err, sizeof err);
}

static void ple_heads(void *ctx) {
    magma_fwd *f = ctx;
    dispatch_apply_f(f->ple_n, DISPATCH_APPLY_AUTO, f, ple_head);
}

// The n rows at src decoded into dst on ple_group, for the step whose first token is token. A
// token's rows fill one residual's width (magma_model_open), so its row t starts at dst + t * n_embd.
static void ple_launch(magma_fwd *f, const uint32_t *src, uint32_t n, float *dst, uint32_t token) {
    f->ple_src = src;
    f->ple_n = n;
    f->ple_dst = dst;
    atomic_store(&f->ple_failed, 0);
    f->ple_token = token;
    f->ple_pending = 1;
    dispatch_group_async_f(f->ple_group, dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), f, ple_heads);
}

// The n-gram history prev after token: its oldest dropped, token the newest.
static void ngram_push(const magma_hparams *hp, int32_t *prev, uint32_t token) {
    const uint32_t n_prev = hp->ple_ngram - 1;  // at least 1 (magma_model_open)
    for (uint32_t i = 0; i + 1 < n_prev; i++) prev[i] = prev[i + 1];
    prev[n_prev - 1] = (int32_t)token;  // below n_vocab, under 2^31 (magma_fwd_new)
}

static void ple_start(magma_fwd *f, uint32_t token) {
    magma_ple_rows(&f->m->hp, token, f->prev, f->ple_rows);
    ple_launch(f, f->ple_rows, f->m->hp.ple_n_heads, (float *)((uint8_t *)magma_buf_ptr(f->io) + f->io_ple), token);
}

static int ple_wait(magma_fwd *f, char *err, size_t err_len) {
    if (!f->ple_pending) return 0;
    const double t0 = now();
    dispatch_group_wait(f->ple_group, DISPATCH_TIME_FOREVER);
    const double t = now() - t0;
    f->ple_time.n++;
    f->ple_time.t += t;
    if (t > f->ple_time.longest) f->ple_time.longest = t;
    f->ple_pending = 0;
    if (!atomic_load(&f->ple_failed)) return 0;
    magma_errf(err, err_len, "%s", f->ple_err);
    return -1;
}

// qwen4exp's n-gram block of layer il (ref.c's ple) on r's residuals res, token the first's. A
// step's table rows, one per hash head and token, are decoded on the host into pemb (ple_launch:
// here unless the step started it, for one token) and waited for here; one token then joins the
// n-gram history, more had it advanced through them (ahead_rows). A prompt's rows are in pemb
// already (ple_decode). The GPU takes the keys and values, each stream's gate, the grouped norm
// and the convolution, through the tokens in order, into res.
static int ple(magma_fwd *f, magma_batch *b, uint32_t il, const fwd_rows *r, uint32_t token, magma_arg res, char *err,
               size_t err_len) {
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    const magma_layer *L = &m->layers[il];
    const hc_layer *C = &f->hc[il];
    const uint32_t E = hp->n_embd, hc = hp->hc, nt = r->n, rows = hc * nt;
    const float eps = (float)hp->rms_eps;
    if (f->q.encoding) {
        // A queued forward's rows are the feed's, behind a pause of their own.
        if (magma_batch_await(b, f->q.fence, f->q.ple, err, err_len)) return -1;
    } else if (nt == 1 && !f->ple_pending) {
        ple_start(f, token);
    }
    if (f->ple_pending && !f->q.encoding) {
        if (ple_wait(f, err, err_len)) return -1;
        // Guard: rows started for another step would feed the block the wrong n-grams.
        if (f->ple_token != token || f->ple_n != nt * hp->ple_n_heads) {
            magma_errf(err, err_len, "%u n-gram rows decoded for the tokens from %u, the layer takes %u tokens from %u",
                       f->ple_n, f->ple_token, nt, token);
            return -1;
        }
    }
    if (nt == 1 && !f->q.encoding) ngram_push(hp, f->prev, token);
    const magma_arg taps = {f->ple_w, 0};
    if (prod(f, b, r->mm, L->ple_key, C->ple_key, nt, r->pemb, r->pkey, err, err_len) ||
        prod(f, b, r->mm, L->ple_value, C->ple_value, nt, r->pemb, r->pval, err, err_len) ||
        magma_k_rms_norm_rows(b, E, rows, hc, eps, r->pkey, C->ple_norm_key, r->pkey, err, err_len) ||
        magma_k_rms_norm_rows(b, E, rows, hc, eps, res, C->ple_norm_query, r->xn, err, err_len) ||
        magma_k_ple_gate(b, E, hc, nt, r->pkey, r->xn, r->pval, r->pgated, err, err_len) ||
        magma_k_rms_norm_rows(b, E, rows, hc, eps, r->pgated, C->ple_norm_conv, r->pconv, err, err_len))
        return -1;
    const fwd_multi *M = f->multi;
    if (!M)
        return magma_k_ple_conv(b, f->res_len, hp->ple_conv, hp->ple_ngram, nt, r->pconv, taps,
                                (magma_arg){f->states, f->ple_state}, r->pgated, res, err, err_len)
                   ? -1
                   : 0;
    // Several sequences' tokens: each one's convolution alone, on its own sequence's window.
    const uint64_t row = (uint64_t)f->res_len * sizeof(float);
    for (uint32_t t = 0; t < nt; t++) {
        const uint32_t s = M->seqs[t];
        const magma_arg state = {s == f->cur ? f->states : f->seqs[s].states, f->ple_state};
        if (magma_k_ple_conv(b, f->res_len, hp->ple_conv, hp->ple_ngram, 1, arg_at(r->pconv, t * row), taps, state,
                             arg_at(r->pgated, t * row), arg_at(res, t * row), err, err_len))
            return -1;
    }
    return 0;
}

// Records a segment's kind; closes the segment unless it is the batch's last (close 0).
static int segment(magma_fwd *f, magma_batch *b, magma_fwd_seg kind, int close, char *err, size_t err_len) {
    if (!f->profile) return 0;
    if (f->n_seg >= MAGMA_BATCH_MAX_SEGMENTS) {
        magma_errf(err, err_len, "more than %d profiled segments in a token", MAGMA_BATCH_MAX_SEGMENTS);
        return -1;
    }
    f->seg[f->n_seg++] = kind;
    return close ? magma_batch_flush(b, err, err_len) : 0;
}

// DeltaNet layer il's convolution and fused tail for n_tok tokens of one sequence, qkv to conv and
// on to core, after folding n_pend rows of the tapes; taped, a step's (dn_layer's tapes).
static int dn_launch(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t n_tok, uint32_t n_pend, int taped,
                     magma_arg qkv, magma_arg conv, magma_arg alpha, magma_arg beta, magma_arg z, magma_arg core,
                     char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const dn_layer *D = &f->dn[il];
    return magma_k_conv_tape(b, f->conv_dim, hp->ssm_d_conv, n_tok, n_pend, taped, qkv, D->conv1d, D->conv_state,
                             D->conv_tape, conv, err, err_len) ||
                   magma_k_dn_tail(b, hp->ssm_d_state, hp->ssm_n_group, hp->ssm_dt_rank, n_tok, f->conv_dim,
                                   f->value_dim, n_pend, taped, !f->q4, (float)hp->rms_eps, conv, alpha, beta,
                                   D->dt_bias, D->a, D->state, D->state, D->dn_tape, D->norm, z, core, err, err_len)
               ? -1
               : 0;
}

// Folds the rows a kept step left on the tapes into each DeltaNet layer's window and state, in a
// batch of their own, for what reads the states on the host or in a prompt. No batch may be in
// flight.
static int settle(magma_fwd *f, char *err, size_t err_len) {
    if (f->pend == 0) return 0;
    const fwd_rows r = rows_one(f);  // regions the launches name and, folding only, leave alone
    magma_batch *b = magma_batch_begin(f->gpu);
    if (!b) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    int rc = 0;
    for (uint32_t il = 0; il < f->m->hp.n_layer && !rc; il++)
        if (f->m->layers[il].kind == MAGMA_LAYER_DELTANET)
            rc = dn_launch(f, b, il, 0, f->pend, 0, r.qkv, r.conv, r.alpha, r.beta, r.z, r.core, err, err_len);
    char end_err[512];
    const int rc_end = magma_batch_end(b, end_err, sizeof end_err);
    if (rc || rc_end) {
        if (!rc) magma_errf(err, err_len, "%s", end_err);
        return -1;
    }
    f->pend = 0;
    return 0;
}

// Layer il's DeltaNet mixer for r's tokens, from in to out ([n][n_embd] both).
static int deltanet(magma_fwd *f, magma_batch *b, uint32_t il, const fwd_rows *r, magma_arg in, magma_arg out, char *err,
                    size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    if (il >= hp->n_layer || f->m->layers[il].kind != MAGMA_LAYER_DELTANET) {
        magma_errf(err, err_len, "layer %u is not a DeltaNet layer", il);
        return -1;
    }
    const magma_layer *L = &f->m->layers[il];
    const dn_layer *D = &f->dn[il];
    const uint32_t nv = hp->ssm_dt_rank, nt = r->n;
    const magma_arg qkv = r->qkv, conv = r->conv, z = r->z, beta = r->beta, alpha = r->alpha, core = r->core;
    // As ref.c's deltanet: projections (qwen4exp's merged tensors: the qkv rows then the gate's,
    // the beta rows then alpha's), convolution and silu, L2 norm of the query and key heads, the
    // delta rule, RMSNorm of each value head gated by silu(z) (qwen4exp: sigmoid(z)), output
    // projection. The convolution and the delta rule first fold the rows a kept step left (pend).
    // qwen4exp keeps the qkv and gate rows in one tensor and the beta and alpha rows in another. One
    // token's two row ranges run as one product when their outputs lie back to back (magma_fwd_new
    // takes them in that order): the product writes its rows in order, so each output gets the
    // rows it got from its own product. Several tokens keep two products: a product writes token
    // after token, which would interleave the two outputs.
    const int one_qz = f->q4 && nt == 1 && z.buf == qkv.buf &&
                       z.offset == qkv.offset + (uint64_t)f->conv_dim * sizeof(float),
              one_ba = f->q4 && nt == 1 && alpha.buf == beta.buf &&
                       alpha.offset == beta.offset + (uint64_t)nv * sizeof(float);
    // The products read in and write regions of their own: one concurrent group, as prompt_deltanet's.
    magma_batch_concurrent(b, 1);
    const int proj = f->q4 ? (one_qz ? rows_matvec_n(f, b, L->wqkvz, D->wqkvz, 0, f->conv_dim + f->value_dim, 1, in, qkv,
                                                     err, err_len)
                                     : rows_matvec_n(f, b, L->wqkvz, D->wqkvz, 0, f->conv_dim, nt, in, qkv, err, err_len) ||
                                           rows_matvec_n(f, b, L->wqkvz, D->wqkvz, f->conv_dim, f->value_dim, nt, in, z,
                                                         err, err_len)) ||
                                 (one_ba ? rows_matvec_n(f, b, L->ssm_ba, D->ba, 0, 2 * nv, 1, in, beta, err, err_len)
                                         : rows_matvec_n(f, b, L->ssm_ba, D->ba, 0, nv, nt, in, beta, err, err_len) ||
                                               rows_matvec_n(f, b, L->ssm_ba, D->ba, nv, nv, nt, in, alpha, err, err_len))
                           : matvec_n(f, b, L->wqkv, D->wqkv, nt, in, qkv, err, err_len) ||
                                 matvec_n(f, b, L->wqkv_gate, D->wqkv_gate, nt, in, z, err, err_len) ||
                                 matvec_n(f, b, L->ssm_beta, D->beta, nt, in, beta, err, err_len) ||
                                 matvec_n(f, b, L->ssm_alpha, D->alpha, nt, in, alpha, err, err_len);
    magma_batch_concurrent(b, 0);
    if (proj) return -1;
    // After the convolution, one launch a step: the L2 norm, the delta rule, the
    // RMSNorm and the gate, bit for bit the four launches prompt_deltanet keeps. With several
    // sequences' tokens (magma_fwd_seqs_step) the products run on all their rows, the convolution
    // and the delta rule each token's alone on its own sequence's states, as its one-token forward's.
    // A step's launch (several tokens of one sequence) keeps its tokens' rows on the tapes for
    // magma_fwd_step_keep.
    const fwd_multi *M = f->multi;
    const uint32_t n_run = M ? nt : 1, n_tok = M ? 1 : nt;
    const uint64_t cv = (uint64_t)f->conv_dim * sizeof(float), vd = (uint64_t)f->value_dim * sizeof(float),
                   hv = (uint64_t)nv * sizeof(float);
    int rc = 0;
    for (uint32_t t = 0; t < n_run && !rc; t++) {
        if (M) seq_swap(f, M->seqs[t]);
        rc = dn_launch(f, b, il, n_tok, f->pend, !M && nt > 1, arg_at(qkv, t * cv), arg_at(conv, t * cv),
                       arg_at(alpha, t * hv), arg_at(beta, t * hv), arg_at(z, t * vd), arg_at(core, t * vd), err,
                       err_len);
    }
    if (M) seq_swap(f, M->sel);
    return rc || matvec_n(f, b, L->ssm_out, D->out, nt, core, out, err, err_len) ? -1 : 0;
}

int magma_fwd_deltanet(magma_fwd *f, magma_batch *b, uint32_t il, magma_arg in, magma_arg out, char *err, size_t err_len) {
    // Guard: the forward's launches fold the rows a kept step left and drop them after; one layer's
    // alone would fold them again at the next.
    if (f->pend) {
        magma_errf(err, err_len, "a kept step's %u tokens pend: a token's forward folds them", f->pend);
        return -1;
    }
    const fwd_rows r = rows_one(f);
    return deltanet(f, b, il, &r, in, out, err, err_len);
}

static int index_keys(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, uint32_t n_tok, int mm, magma_arg in,
                      magma_arg ik, magma_arg imean, char *err, size_t err_len);
static void ahead_rows(magma_fwd *f, const uint32_t *tokens, uint32_t n_tok);

// Position pos's row in layer A's ring of raw indexer keys (raw_rows).
static magma_arg raw_row(const magma_fwd *f, const at_layer *A, uint32_t pos) {
    return arg_at(A->iraw, (uint64_t)(pos % f->raw_rows) * f->m->hp.idx_head_dim * sizeof(_Float16));
}

// The indexer's launches on a decode call's tokens, in stages: a stage's launches read only what the
// stages before wrote and write regions no other launch of the layer's first groups touches, so a
// stage may share a concurrent group with the Q, K and V path (attention). The keys' and queries'
// products; the raw keys into the ring and the query heads' norm and rotary; the completed pools'
// means, then their norm and rotary; the scores; the lists.
enum { IDX_PRODUCTS, IDX_NORMS, IDX_MEANS, IDX_POOLS, IDX_SCORES, IDX_LISTS, IDX_STAGES };

static int index_keys_stage(magma_fwd *f, magma_batch *b, int stage, uint32_t il, uint32_t pos, uint32_t n_tok, int mm,
                            magma_arg in, magma_arg ik, magma_arg imean, char *err, size_t err_len);

// The indexer of nt tokens at pos onward on attention layer il, as ref.c's qsa; next is the first
// stage not launched. A lone token's query heads, scores and list are the layer's own (at_layer).
typedef struct {
    uint32_t il, pos, nt;
    int next, scored;  // scored: the last token sees more than n_top whole pools
    magma_arg in, ik, imean, iq, iscore, list;
} idx_run;

static idx_run index_run(const magma_fwd *f, uint32_t il, uint32_t pos, uint32_t nt, magma_arg in) {
    const magma_hparams *hp = &f->m->hp;
    const at_layer *A = &f->at[il];
    idx_run x = {.il = il, .pos = pos, .nt = nt, .in = in, .next = f->q4 ? IDX_PRODUCTS : IDX_STAGES};
    if (!f->q4) return x;
    x.scored = (pos + nt) / hp->idx_pool > hp->idx_top_k / hp->idx_pool && !f->dense;
    x.ik = nt > 1 ? p_arg(f, f->p.ik) : (magma_arg){f->scratch, f->ik};
    x.imean = nt > 1 ? p_arg(f, f->p.imean) : (magma_arg){f->scratch, f->imean};
    x.iq = nt > 1 ? p_arg(f, f->p.iq) : A->iq;
    x.iscore = nt > 1 ? p_arg(f, f->p.iscore) : A->iscore;
    x.list = nt > 1 ? (magma_arg){f->qsa, f->qidx} : A->ilist;
    return x;
}

// Launches x's next stage that has work, if any is left.
static int index_next(magma_fwd *f, magma_batch *b, idx_run *x, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint32_t n = hp->idx_head_dim, pool = hp->idx_pool;
    if ((x->next == IDX_MEANS || x->next == IDX_POOLS) && (x->pos + x->nt) / pool == x->pos / pool) x->next = IDX_SCORES;
    if (x->next >= IDX_SCORES && !x->scored) x->next = IDX_STAGES;
    if (x->next == IDX_STAGES) return 0;
    const int stage = x->next++;
    const at_layer *A = &f->at[x->il];
    if (stage <= IDX_POOLS &&
        index_keys_stage(f, b, stage, x->il, x->pos, x->nt, 0, x->in, x->ik, x->imean, err, err_len))
        return -1;
    if (!x->scored) return 0;
    if (stage == IDX_PRODUCTS)
        return matvec_n(f, b, magma_layer_at(f->m, x->il)->idx_q, A->idx_q, x->nt, x->in, x->iq, err, err_len);
    if (stage == IDX_NORMS)
        return magma_k_head_norm_rope(b, n, hp->idx_n_head, x->nt, n, n, hp->rope_dims, x->pos, (float)hp->rope_freq_base,
                                      (float)hp->rms_eps, 0, x->iq, A->idx_q_norm, x->iq, err, err_len);
    if (stage == IDX_SCORES)
        return magma_k_qsa_score(b, n, hp->idx_n_head, pool, x->pos, x->nt, 1.0f / sqrtf((float)n), x->iq, A->ipool,
                                 x->iscore, err, err_len);
    if (stage == IDX_LISTS)
        return magma_k_qsa_list(b, hp->idx_top_k / pool, pool, x->pos, x->nt, f->n_sel, x->iscore, x->list, err, err_len);
    return 0;
}

// What is left of x, a stage after the other.
static int index_rest(magma_fwd *f, magma_batch *b, idx_run *x, char *err, size_t err_len) {
    while (x->next < IDX_STAGES)
        if (index_next(f, b, x, err, err_len)) return -1;
    return 0;
}

// The keys and values of nt tokens at pos onward into layer A's caches, from the projections' outputs
// k and v ([nt][kv_dim] floats), in two stages, each of launches that do not read one another's
// outputs, so a batched prompt may run a stage's concurrently: kv_norm, the key heads' norm and
// rotary, then kv_store. With the f16 cache kv_norm writes the keys' halves and the values', and
// kv_store nothing. With the 8-bit cache kv_norm leaves the keys in k and kv_store writes both as
// q8_0 blocks, and as halves too for the positions below kv_f16, which the dense reads reach.
static int kv_norm(magma_fwd *f, magma_batch *b, const at_layer *A, uint32_t pos, uint32_t nt, magma_arg k, magma_arg v,
                   char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint32_t hd = hp->head_dim, nkv = hp->n_head_kv, n_rot = hp->rope_dims;
    const float eps = (float)hp->rms_eps, base = (float)hp->rope_freq_base;
    if (A->q8)
        return magma_k_head_norm_rope(b, hd, nkv, nt, hd, hd, n_rot, pos, base, eps, 0, k, A->k_norm, k, err, err_len);
    const uint64_t row = (uint64_t)pos * f->kv_dim * sizeof(_Float16);
    return magma_k_head_norm_rope(b, hd, nkv, nt, hd, hd, n_rot, pos, base, eps, 1, k, A->k_norm, arg_at(A->kcache, row),
                                  err, err_len) ||
                   magma_k_to_f16(b, nt * f->kv_dim, v, arg_at(A->vcache, row), err, err_len)
               ? -1
               : 0;
}

static int kv_store(magma_fwd *f, magma_batch *b, const at_layer *A, uint32_t pos, uint32_t nt, magma_arg k, magma_arg v,
                    char *err, size_t err_len) {
    if (!A->q8) return 0;
    const uint32_t n16 = pos >= f->kv_f16 ? 0 : nt < f->kv_f16 - pos ? nt : f->kv_f16 - pos;
    const uint64_t row = (uint64_t)pos * f->kv_dim * sizeof(_Float16), rowq = pos * magma_k_q8_bytes(f->kv_dim);
    return (n16 && (magma_k_to_f16(b, n16 * f->kv_dim, k, arg_at(A->kcache, row), err, err_len) ||
                    magma_k_to_f16(b, n16 * f->kv_dim, v, arg_at(A->vcache, row), err, err_len))) ||
                   magma_k_kv_to_q8_0(b, nt * f->kv_dim / MAGMA_Q8_BLOCK, k, v, arg_at(A->kq, rowq), arg_at(A->vq, rowq),
                                      f->kv_v4, err, err_len)
               ? -1
               : 0;
}

// Refuses a dense read of n_kv positions that the 8-bit cache's halves do not hold: only the
// sparse rows read past them.
static int dense_rows_held(const magma_fwd *f, const at_layer *A, uint32_t n_kv, char *err, size_t err_len) {
    if (!A->q8 || n_kv <= f->kv_f16) return 0;
    magma_errf(err, err_len, "a dense read of %u positions, the 8-bit KV cache keeps %u as halves", n_kv, f->kv_f16);
    return -1;
}

// The cells of r's tokens at pos onward on attention layer il, their inputs in, as attention() writes
// them: the keys and values, qwen4exp's indexer keys and the pools they complete too, through ik and
// imean; the rest of the layer not computed. Each token's cells bit for bit a lone token's.
static int cache_cells(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, const fwd_rows *r, magma_arg in,
                       magma_arg ik, magma_arg imean, char *err, size_t err_len) {
    const magma_layer *L = magma_layer_at(f->m, il);
    const at_layer *A = &f->at[il];
    const uint32_t nt = r->n;
    return (f->q4 && index_keys(f, b, il, pos, nt, 0, in, ik, imean, err, err_len)) ||
                   matvec_n(f, b, L->wk, A->wk, nt, in, r->k, err, err_len) ||
                   matvec_n(f, b, L->wv, A->wv, nt, in, r->v, err, err_len) ||
                   kv_norm(f, b, A, pos, nt, r->k, r->v, err, err_len) ||
                   kv_store(f, b, A, pos, nt, r->k, r->v, err, err_len)
               ? -1
               : 0;
}

// What nt tokens at pos onward see on attention layer il, its indexer run x: the dense ones through
// their mask rows in *amask, the others (*sparse set, all but the first *n_dense) through x's index
// lists of at most n_sel cells, once launched.
static void att_mask(magma_fwd *f, const idx_run *x, magma_arg *amask, int *sparse, uint32_t *n_dense) {
    // The MTP layer (magma_fwd_mtp): one token, its own caches and its own mask, which magma_fwd_mtp
    // wrote; past n_top pools (qwen4exp) the list of its own indexer, which leaves qsa_pos to the
    // trunk's layers.
    const int mtp = x->il == f->m->hp.n_layer;
    // The mask is shared by the layers and written now, not when the batch runs: positions must be
    // encoded in order, each before any batch reading it runs. A step reads its dense rows in
    // pmask, which magma_fwd_steps wrote.
    *amask = (magma_arg){f->pmask, 0};
    if (mtp) {
        *amask = (magma_arg){f->mtp_io, f->mtp_mask};
    } else if (x->nt == 1) {
        // A queued forward's position is shown by its feed: the forward before may still read the mask.
        if (!f->q.encoding) ((_Float16 *)magma_buf_ptr(f->mask))[x->pos] = 0;
        *amask = (magma_arg){f->mask, 0};
    }
    // A sparse step's tokens before the first sparse position attend densely as each alone does.
    *sparse = x->scored;
    *n_dense = x->scored && x->nt > 1 ? step_dense(f, x->pos, x->nt) : 0;
    if (f->q4 && !mtp) f->qsa_pos = x->scored && x->nt == 1 ? x->pos : UINT32_MAX;
}

// After the projections into qfull, k and v ([nt][...] each) and x's launched stages, the rest of
// x's beside the launches here that share nothing with them: the query heads' RMSNorm and rotary,
// the key and value into the cache (kv_norm, kv_store), flash attention into attn with att_mask's
// outputs (on a sparse row reading only its visible cells, from the q8_0 blocks with the 8-bit
// cache). Each query alone takes the same split of the cache over its own blocks as in a step
// (magma_k_flash_attn_steps); a dense call passes qfull for the unread index lists.
// The reduction multiplies attn by the sigmoid of qfull's gate values, each query head's hd after
// its hd query values.
static int att_core(magma_fwd *f, magma_batch *b, idx_run *x, uint32_t n_kv, magma_arg qfull,
                    magma_arg k, magma_arg v, magma_arg amask, int sparse, uint32_t n_dense, magma_arg tmp,
                    magma_arg attn, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint32_t il = x->il, pos = x->pos, nt = x->nt;
    const at_layer *A = &f->at[il];
    const magma_arg qidx = x->list;
    const uint32_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, n_rot = hp->rope_dims;
    const float eps = (float)hp->rms_eps, base = (float)hp->rope_freq_base, scale = 1.0f / sqrtf((float)hd);
    // The query heads' norm and kv_norm write regions of their own, and kv_store's launches read
    // only kv_norm's results: two concurrent groups, each with the indexer's next stage.
    magma_batch_concurrent(b, 1);
    const int normed = magma_k_head_norm_rope(b, hd, nh, nt, 2 * hd, 2 * hd, n_rot, pos, base, eps, 0, qfull, A->q_norm,
                                              qfull, err, err_len) ||
                       kv_norm(f, b, A, pos, nt, k, v, err, err_len) ||
                       (x->next == IDX_NORMS && index_next(f, b, x, err, err_len));
    magma_batch_concurrent(b, 0);
    if (normed) return -1;
    magma_batch_concurrent(b, 1);
    const int stored = kv_store(f, b, A, pos, nt, k, v, err, err_len) || index_next(f, b, x, err, err_len);
    magma_batch_concurrent(b, 0);
    return stored || index_rest(f, b, x, err, err_len) || segment(f, b, MAGMA_SEG_ATTENTION, 1, err, err_len) ||
                   (sparse && A->q8
                        ? magma_k_flash_attn_steps_q8(b, hd, nh, nkv, 2 * hd, nt, pos, n_kv, f->n_sel, n_dense, scale,
                                                      qfull, A->kcache, A->vcache, A->kq, A->vq, amask, qidx, tmp, attn, 1,
                                                      err, err_len)
                        : dense_rows_held(f, A, n_kv, err, err_len) ||
                              magma_k_flash_attn_steps(b, hd, nh, nkv, 2 * hd, nt, pos, n_kv, sparse ? f->n_sel : 0,
                                                       n_dense, scale, qfull, A->kcache, A->vcache, amask,
                                                       sparse ? qidx : qfull, tmp, attn, 1, err, err_len)) ||
                   segment(f, b, MAGMA_SEG_FLASH, 1, err, err_len)
               ? -1
               : 0;
}

// Layer il's attention mixer for r's tokens at pos onward, from in to out ([n][n_embd] both). With
// several sequences' tokens (magma_fwd_seqs_step) the Q, K, V and output products run on all their
// rows, the rest each token's alone at its own position on its own sequence's caches and mask, as
// its one-token forward's; pos is then unused.
static int attention(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, const fwd_rows *r, magma_arg in, magma_arg out,
                     char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint32_t nt = r->n;
    const magma_layer *L = magma_layer_at(f->m, il);
    const fwd_multi *M = f->multi;
    const int mtp = il == hp->n_layer;
    if (!L || L->kind != MAGMA_LAYER_ATTENTION || (mtp && (!f->mtp_w || nt > 1 || M))) {
        magma_errf(err, err_len, "layer %u is not an attention layer%s", il, mtp ? " of a set MTP draft, one token" : "");
        return -1;
    }
    for (uint32_t t = 0; t < (M ? nt : 1); t++) {
        const uint32_t p = M ? M->pos[t] : pos, n = M ? 1 : nt;
        if (p >= f->n_ctx || n > f->n_ctx - p) {
            magma_errf(err, err_len, "positions %u to %u, outside the context of %u tokens", p, p + n - 1, f->n_ctx);
            return -1;
        }
        // The MTP draft's own cache has the whole context's rows, and its cell may be the first past the trunk's.
        if (!mtp && kv_room(f, (uint64_t)p + n, err, err_len) != 0) return -1;
    }
    const at_layer *A = &f->at[il];
    const uint32_t hd = hp->head_dim, nh = hp->n_head;
    const magma_arg qfull = r->qfull, k = r->k, v = r->v, attn = r->attn;
    const uint32_t n_kv = (pos + nt - 1 + KV_BLOCK) / KV_BLOCK * KV_BLOCK;  // the blocks up to the last token
    magma_arg amask = {f->pmask, 0};
    int sparse = 0;
    uint32_t n_dense = 0;
    idx_run x = index_run(f, il, pos, nt, in);
    if (!M) att_mask(f, &x, &amask, &sparse, &n_dense);
    // A profiled batch times the indexer as a segment of its own: before the rest, not beside it.
    if (!M && f->q4 && f->profile &&
        (index_rest(f, b, &x, err, err_len) || segment(f, b, MAGMA_SEG_INDEXER, 1, err, err_len)))
        return -1;
    // As ref.c's attention: projections (per head of qfull, hd query values then hd gate values),
    // att_core with the sigmoid gate in its reduction, the output projection. The Q, K and V
    // products, and the indexer's, read in and write regions of their own: one concurrent group.
    magma_batch_concurrent(b, 1);
    const int qkv = (!M && x.next == IDX_PRODUCTS && index_next(f, b, &x, err, err_len)) ||
                    matvec_n(f, b, L->wq, A->wq, nt, in, qfull, err, err_len) ||
                    matvec_n(f, b, L->wk, A->wk, nt, in, k, err, err_len) ||
                    matvec_n(f, b, L->wv, A->wv, nt, in, v, err, err_len);
    magma_batch_concurrent(b, 0);
    if (qkv) return -1;
    if (!M) {
        if (att_core(f, b, &x, n_kv, qfull, k, v, amask, sparse, n_dense, r->tmp, attn, err, err_len))
            return -1;
    } else {
        const uint64_t in_row = (uint64_t)hp->n_embd * sizeof(float), q_row = 2ull * hd * nh * sizeof(float),
                       kv_row = (uint64_t)f->kv_dim * sizeof(float), a_row = (uint64_t)hd * nh * sizeof(float);
        int rc = 0;
        for (uint32_t t = 0; t < nt && !rc; t++) {
            const uint32_t p = M->pos[t], nk = (p + KV_BLOCK) / KV_BLOCK * KV_BLOCK;
            seq_swap(f, M->seqs[t]);
            idx_run xt = index_run(f, il, p, 1, arg_at(in, t * in_row));
            att_mask(f, &xt, &amask, &sparse, &n_dense);
            rc = index_rest(f, b, &xt, err, err_len) ||
                 (f->q4 && segment(f, b, MAGMA_SEG_INDEXER, 1, err, err_len)) ||
                 att_core(f, b, &xt, nk, arg_at(qfull, t * q_row), arg_at(k, t * kv_row), arg_at(v, t * kv_row),
                          amask, sparse, n_dense, r->tmp, arg_at(attn, t * a_row), err, err_len);
        }
        seq_swap(f, M->sel);
        if (rc) return -1;
    }
    return matvec_n(f, b, L->wo, A->wo, nt, attn, out, err, err_len) ? -1 : 0;
}

int magma_fwd_attention(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, magma_arg in, magma_arg out, char *err,
                      size_t err_len) {
    const fwd_rows r = rows_one(f);
    return attention(f, b, il, pos, &r, in, out, err, err_len);
}

// Layer il's slots in the route buffer: k = 0 ids, 1 weights, 2 predicted ids, 3 their weights.
// The gathered product of projection proj for the slots of ids: gate and up read x once, down
// one row of x per slot.
// Where layer il's routed experts are read: the expert cache's pools and slot table, or for the
// MTP layer (il == n_layer) its own copies, every expert in the slot of its index.
typedef struct {
    magma_arg pool[MAGMA_N_PROJ], table;
    uint32_t n_slot;
} expert_src;

static expert_src experts_of(const magma_fwd *f, uint32_t il) {
    expert_src s;
    const int mtp = il == f->m->hp.n_layer;
    for (int p = 0; p < MAGMA_N_PROJ; p++) s.pool[p] = mtp ? f->mtp_pool[p] : magma_experts_pool(f->x, il, p);
    s.table = mtp ? (magma_arg){f->mtp_io, f->mtp_table} : magma_experts_table(f->x, il);
    s.n_slot = mtp ? f->m->hp.n_expert : magma_experts_slots(f->x, il);
    return s;
}

// Whether layer il's routed experts are EXL3's codes, and what their launchers read (kernels.h), the
// experts in s's slots. Their input turned goes in eu, the separate up product's output, which these
// never write: [n_tok][n_embd] in the room of [n_tok][n_used][n_ff].
static int is_exl3(const magma_fwd *f, uint32_t il) { return magma_layer_at(f->m, il)->exl3[MAGMA_EXL3_SU] != NULL; }

static magma_k_exl3 exl3_of(const magma_fwd *f, uint32_t il, const expert_src *s) {
    const magma_hparams *hp = &f->m->hp;
    const magma_arg *scale = f->ff[il].exl3;
    magma_arg three[MAGMA_B3_POOLS] = {{0}};
    if (f->x) magma_experts_b3(f->x, il, three);
    return (magma_k_exl3){
        .three = {three[0], three[1], three[2], three[3]},
        .bits = magma_exl3_bits(magma_layer_at(f->m, il)->exps[MAGMA_PROJ_GATE]->type),
        .n_embd = hp->n_embd,
        .n_ff = hp->n_ff_exp,
        .n_expert = hp->n_expert,
        .n_used = hp->n_expert_used,
        .n_slot = s->n_slot,
        .expert_bytes = magma_layer_at(f->m, il)->expert_bytes[MAGMA_PROJ_GATE],
        .gate = s->pool[MAGMA_PROJ_GATE],
        .up = s->pool[MAGMA_PROJ_UP],
        .down = s->pool[MAGMA_PROJ_DOWN],
        .slots = s->table,
        .su = scale[MAGMA_EXL3_SU],
        .sv_gate = scale[MAGMA_EXL3_SV_GATE],
        .sv_up = scale[MAGMA_EXL3_SV_UP],
        .su_down = scale[MAGMA_EXL3_SU_DOWN],
        .sv_down = scale[MAGMA_EXL3_SV_DOWN],
    };
}

// Whether a step's products of layer il's gates and ups, or of its downs, decode an expert once for the
// tokens that share it.
static int gate_up_by_runs(const magma_fwd *f, uint32_t il) {
    const magma_layer *L = magma_layer_at(f->m, il);
    const magma_tensor *g = L->exps[MAGMA_PROJ_GATE], *u = L->exps[MAGMA_PROJ_UP];
    const uint32_t k = (uint32_t)g->ne[0], rows = (uint32_t)g->ne[1];
    return g->type == u->type && u->ne[0] == k && u->ne[1] == rows && magma_k_moe_runs_has(g->type, k, rows) &&
           magma_k_matvec_id_swiglu_has(g->type, u->type, k, rows);
}

static int down_by_runs(const magma_fwd *f, uint32_t il) {
    const magma_tensor *d = magma_layer_at(f->m, il)->exps[MAGMA_PROJ_DOWN];
    return magma_k_moe_runs_has(d->type, (uint32_t)d->ne[0], (uint32_t)d->ne[1]);
}

// Layer il's products of one projection; with runs (magma_k_moe_runs) by runs where the down has them.
static int experts(magma_batch *b, const magma_fwd *f, uint32_t il, int proj, uint32_t n_tok, magma_arg x, magma_arg ids,
                   const magma_arg *runs, magma_arg y, char *err, size_t err_len) {
    const magma_layer *L = magma_layer_at(f->m, il);
    const magma_tensor *t = L->exps[proj];
    const expert_src s = experts_of(f, il);
    if (runs && proj == MAGMA_PROJ_DOWN && down_by_runs(f, il))
        return magma_k_matvec_id_runs(b, t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1], s.n_slot, L->expert_bytes[proj],
                                      f->m->hp.n_expert_used, n_tok, s.pool[proj], NULL, x, ids, *runs, s.table,
                                      f->m->hp.n_expert, y, err, err_len);
    return magma_k_matvec_id(b, t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1], s.n_slot, L->expert_bytes[proj],
                           f->m->hp.n_expert_used, n_tok, proj != MAGMA_PROJ_DOWN, s.pool[proj], x, ids, s.table,
                           f->m->hp.n_expert, y, err, err_len);
}

// The experts' gate into yg and up into yu, in one launch when the two tensors share type and
// shape, as experts() twice otherwise.
static int experts_gate_up(magma_batch *b, const magma_fwd *f, uint32_t il, uint32_t n_tok, magma_arg x, magma_arg ids,
                           magma_arg yg, magma_arg yu, char *err, size_t err_len) {
    const magma_layer *L = magma_layer_at(f->m, il);
    const magma_tensor *g = L->exps[MAGMA_PROJ_GATE], *u = L->exps[MAGMA_PROJ_UP];
    if (g->type != u->type || g->ne[0] != u->ne[0] || g->ne[1] != u->ne[1] ||
        L->expert_bytes[MAGMA_PROJ_GATE] != L->expert_bytes[MAGMA_PROJ_UP])
        return experts(b, f, il, MAGMA_PROJ_GATE, n_tok, x, ids, NULL, yg, err, err_len) ||
               experts(b, f, il, MAGMA_PROJ_UP, n_tok, x, ids, NULL, yu, err, err_len);
    const expert_src s = experts_of(f, il);
    return magma_k_matvec_id_pair(b, g->type, (uint32_t)g->ne[0], (uint32_t)g->ne[1], s.n_slot,
                                L->expert_bytes[MAGMA_PROJ_GATE], f->m->hp.n_expert_used, n_tok, s.pool[MAGMA_PROJ_GATE],
                                s.pool[MAGMA_PROJ_UP], x, ids, s.table, f->m->hp.n_expert, yg, yu, err, err_len);
}

// silu(gate) * up of the experts into yg: one launch where the two types have the fused kernel, the
// pair and magma_k_swiglu otherwise, bit for bit the same; yu is then left as it was. With runs by runs
// where the layer has them.
static int experts_swiglu(magma_batch *b, const magma_fwd *f, uint32_t il, uint32_t n_tok, magma_arg x, magma_arg ids,
                          const magma_arg *runs, magma_arg yg, magma_arg yu, char *err, size_t err_len) {
    const magma_layer *L = magma_layer_at(f->m, il);
    const magma_tensor *g = L->exps[MAGMA_PROJ_GATE], *u = L->exps[MAGMA_PROJ_UP];
    const uint32_t nu = f->m->hp.n_expert_used;
    if (runs && gate_up_by_runs(f, il)) {
        const expert_src s = experts_of(f, il);
        return magma_k_matvec_id_runs(b, g->type, (uint32_t)g->ne[0], (uint32_t)g->ne[1], s.n_slot,
                                      L->expert_bytes[MAGMA_PROJ_GATE], nu, n_tok, s.pool[MAGMA_PROJ_GATE],
                                      &s.pool[MAGMA_PROJ_UP], x, ids, *runs, s.table, f->m->hp.n_expert, yg, err, err_len);
    }
    if (g->ne[0] == u->ne[0] && g->ne[1] == u->ne[1] &&
        magma_k_matvec_id_swiglu_has(g->type, u->type, (uint32_t)g->ne[0], (uint32_t)g->ne[1])) {
        const expert_src s = experts_of(f, il);
        return magma_k_matvec_id_swiglu(b, g->type, u->type, (uint32_t)g->ne[0], (uint32_t)g->ne[1], s.n_slot,
                                      L->expert_bytes[MAGMA_PROJ_GATE], L->expert_bytes[MAGMA_PROJ_UP], nu, n_tok,
                                      s.pool[MAGMA_PROJ_GATE], s.pool[MAGMA_PROJ_UP], x, ids, s.table,
                                      f->m->hp.n_expert, yg, err, err_len);
    }
    return experts_gate_up(b, f, il, n_tok, x, ids, yg, yu, err, err_len) ||
                   magma_k_swiglu(b, n_tok * nu * f->m->hp.n_ff_exp, yg, yu, yg, err, err_len)
               ? -1
               : 0;
}

// Layer L's shared expert for n_tok vectors of x: gate and up into sg and su, SwiGLU, down into sd.
// The fast mode runs the first three in one register-tile launch when gate and up share type and
// shape, su unused.
static int shared_expert(const magma_fwd *f, magma_batch *b, const magma_layer *L, const ffn_layer *F, uint32_t n_ff,
                         uint32_t n_tok, magma_arg x, magma_arg sg, magma_arg su, magma_arg sd, char *err,
                         size_t err_len) {
    const magma_tensor *g = L->shexp[MAGMA_PROJ_GATE], *u = L->shexp[MAGMA_PROJ_UP];
    const uint32_t k = (uint32_t)g->ne[0], rows = (uint32_t)g->ne[1];
    const int alike = g->type == u->type && g->ne[0] == u->ne[0] && g->ne[1] == u->ne[1];
    int gate_up;
    if (alike && f->fast && magma_k_matmul_rt_has(g->type))
        gate_up = magma_k_matmul_rt_swiglu(b, g->type, k, rows, n_tok, F->shexp[MAGMA_PROJ_GATE],
                                           F->shexp[MAGMA_PROJ_UP], x, sg, err, err_len);
    // dense_n's matrix-vector kernels otherwise, so their fused form at one row
    else if (alike && n_tok == 1 && magma_k_matvec_swiglu_has(g->type, k, rows))
        gate_up = magma_k_matvec_swiglu(b, g->type, k, rows, F->shexp[MAGMA_PROJ_GATE], F->shexp[MAGMA_PROJ_UP], x, sg,
                                        err, err_len);
    else {
        // Gate and up read x and write regions of their own: one concurrent group.
        magma_batch_concurrent(b, 1);
        gate_up = matvec_n(f, b, g, F->shexp[MAGMA_PROJ_GATE], n_tok, x, sg, err, err_len) ||
                  matvec_n(f, b, u, F->shexp[MAGMA_PROJ_UP], n_tok, x, su, err, err_len);
        magma_batch_concurrent(b, 0);
        gate_up = gate_up || magma_k_swiglu(b, n_tok * n_ff, sg, su, sg, err, err_len);
    }
    return gate_up ||
                   matvec_n(f, b, L->shexp[MAGMA_PROJ_DOWN], F->shexp[MAGMA_PROJ_DOWN], n_tok, sg, sd, err, err_len)
               ? -1
               : 0;
}

// Layer il's MoE block for r's tokens, from in to out ([n][n_embd] both).
static int moe(magma_fwd *f, magma_batch *b, uint32_t il, const fwd_rows *r, magma_arg in, magma_arg out, char *err,
               size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint32_t nt = r->n;
    // The MTP layer's experts are its own copies: no cache to wait for, so no pause either.
    const int mtp = il == hp->n_layer;
    if (!mtp && !f->x) {
        magma_errf(err, err_len, "no experts yet (magma_fwd_set_experts)");
        return -1;
    }
    if (il > hp->n_layer || (mtp && !f->mtp_w)) {
        magma_errf(err, err_len, "layer %u of %u%s", il, hp->n_layer, mtp ? ", the MTP draft not set" : "");
        return -1;
    }
    const magma_layer *L = magma_layer_at(f->m, il);
    const ffn_layer *F = &f->ff[il];
    const uint32_t nu = hp->n_expert_used;
    const magma_arg logits = r->rlogits, eg = r->eg, eu = r->eu, ed = r->ed, sg = r->sg, su = r->su, sd = r->sd,
                  ids = route_slot(f, il, 0), weights = route_slot(f, il, 1);
    // As ref.c's moe: the router's softmax top-8 over their sum, the chosen experts' gate and up,
    // SwiGLU, their down rows; the shared expert the same way; then the weighted sum with the
    // shared expert scaled by the sigmoid of its gate.
    if (!mtp && f->st.on && !f->st.in_token) {
        magma_errf(err, err_len, "streaming encodes whole forwards only (magma_fwd_token, magma_fwd_steps)");
        return -1;
    }
    // The read-ahead guess: the next layer's router on this layer's MoE input as it
    // is: on a conversation about code with Ornith it names 5.6 of the 8 experts of a generated
    // token, about half the misses at a 6 or 7.7 GB cache. With fitted matrices
    // (magma_fwd_set_ahead_fit) this layer's takes the router's place, at the same cost. A step of
    // more tokens guesses for each of them, and the service reads their union.
    const int guess = f->st.token_ahead > 0 && il + 1 < hp->n_layer;  // stream_arm's choice
    const magma_arg fit = {f->ahead_fit, il * f->ahead_fit_stride}, glogits = {f->scratch, f->glogits};
    const uint32_t pause = !mtp && f->st.on ? f->st.next + FENCE_STRIDE * il + 1 : 0;  // the fence's value, 0 for none
    const int exl3 = is_exl3(f, il);
    const expert_src src = experts_of(f, il);
    const magma_k_exl3 X = exl3 ? exl3_of(f, il, &src) : (magma_k_exl3){0};
    const magma_arg runs = {f->scratch, f->runs};
    // A split pause (stream): the first launches read the service's masked table, so they start at
    // its first release, while the misses are read; those wait for the second and run from its list.
    const int split = pause && exl3 && nt > 1 && f->st.token_split;
    magma_k_exl3 held = X;
    if (split) held.slots = (magma_arg){f->st.split_buf, 0};
    const magma_arg late = {f->st.split_buf, f->st.split_list};
    // The experts by runs: EXL3's at any mode, their rows bit for bit one token's; IQ2_XS's in the fast
    // mode only, whose rows then depend in the rounding on how many of the step's tokens share an expert.
    const int by_runs = nt > 1 && (exl3 || (f->fast && (gate_up_by_runs(f, il) || down_by_runs(f, il))));
    // The guess's product reads the router's input and writes logits of its own, and so does the turn
    // EXL3's experts read it through: one concurrent group with the router's, then both routes in one
    // launch.
    magma_batch_concurrent(b, guess || exl3);
    const int router =
        matvec_n(f, b, router_of(f, il), F->router, nt, in, logits, err, err_len) ||
        (exl3 && magma_k_exl3_in(b, &X, nt, 0, in, eu, err, err_len)) ||
        (guess &&
         (f->ahead_fit
              ? magma_k_matvec_n(b, MAGMA_T_BF16, hp->n_embd, hp->n_expert, nt, fit, in, glogits, err, err_len)
              : matvec_n(f, b, router_of(f, il + 1), f->ff[il + 1].router, nt, in, glogits, err, err_len)));
    magma_batch_concurrent(b, 0);
    if (router ||
        (guess ? magma_k_route_pair(b, hp->n_expert, nu, hp->n_expert_norm, nt, logits, ids, weights, glogits,
                                    route_slot(f, il, 4), route_slot(f, il, 5), nt, err, err_len)
               : magma_k_route(b, hp->n_expert, nu, hp->n_expert_norm, nt, logits, ids, weights, err, err_len)) ||
        // A pause runs the shared expert, which reads no expert slot, while the service fills them;
        // without one it keeps its place after the routed experts.
        (pause && magma_batch_publish(b, f->st.fence, pause, err, err_len)) ||
        (by_runs && magma_k_moe_runs(b, exl3 ? MAGMA_T_EXL3 : MAGMA_T_IQ2_XS, hp->n_embd, hp->n_ff_exp, hp->n_expert, nu,
                                     nt, ids, runs, err, err_len)))
        return -1;
    // The grouping reads the ids alone: the shared expert's first launch does not wait for it.
    if (pause && by_runs) magma_batch_beside(b);
    if ((pause && (shared_expert(f, b, L, F, hp->n_ff_shexp, nt, in, sg, su, sd, err, err_len) ||
                   magma_batch_await(b, f->st.fence, pause, err, err_len))) ||
        (exl3 ? magma_k_exl3_step(b, &held, nt, eu, ids, runs, eg, ed, err, err_len) ||
                    (split && (magma_batch_await(b, f->st.fence, pause + 1, err, err_len) ||
                               magma_k_exl3_late(b, &X, nt, eu, late, eg, ed, err, err_len)))
              : experts_swiglu(b, f, il, nt, in, ids, by_runs ? &runs : NULL, eg, eu, err, err_len) ||
                    experts(b, f, il, MAGMA_PROJ_DOWN, nt, eg, ids, by_runs ? &runs : NULL, ed, err, err_len)) ||
        (!pause && shared_expert(f, b, L, F, hp->n_ff_shexp, nt, in, sg, su, sd, err, err_len)) ||
        magma_k_moe_combine(b, hp->n_embd, nu, nt, ed, weights, sd, F->shexp_gate_inp, in, out, err, err_len))
        return -1;
    f->routed[il] = nt == 1;  // magma_fwd_routing reports one token's
    return 0;
}

int magma_fwd_moe(magma_fwd *f, magma_batch *b, uint32_t il, magma_arg in, magma_arg out, char *err, size_t err_len) {
    const fwd_rows r = rows_one(f);
    return moe(f, b, il, &r, in, out, err, err_len);
}

void magma_fwd_set_profile(magma_fwd *f, int on) { f->profile = on; }

void magma_fwd_prompt_times(magma_fwd *f, magma_fwd_prompt_time *t) {
    *t = f->pt;
    memset(&f->pt, 0, sizeof f->pt);
}

magma_fwd_ple_time magma_fwd_ple_waits(const magma_fwd *f) { return f->ple_time; }

void magma_fwd_set_split(magma_fwd *f, uint32_t layers) { f->split = layers; }

const magma_fwd_seg *magma_fwd_segments(const magma_fwd *f, uint32_t *n) {
    *n = f->n_seg;
    return f->seg;
}

// The token mixer of layer il, DeltaNet or attention, from in to out for r's tokens; its profiled
// segment's kind into *kind.
static int mixer(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, const fwd_rows *r, magma_arg in, magma_arg out,
                 magma_fwd_seg *kind, char *err, size_t err_len) {
    switch (f->m->layers[il].kind) {
    case MAGMA_LAYER_DELTANET:
        *kind = MAGMA_SEG_DELTANET;
        return deltanet(f, b, il, r, in, out, err, err_len);
    case MAGMA_LAYER_ATTENTION:
        *kind = MAGMA_SEG_ATTENTION;
        return attention(f, b, il, pos, r, in, out, err, err_len);
    }
    magma_errf(err, err_len, "layer %u: unknown kind %d", il, (int)f->m->layers[il].kind);
    return -1;
}

// Whether qwen4exp's layer il takes the previous layer's last combine into its first mixer's norm,
// in a whole forward: not layer 0, nor the n-gram block's layer, which reads the combined streams
// first.
static int q4_takes_combine(const magma_fwd *f, uint32_t il) {
    return il > 0 && (int32_t)il != f->m->hp.ple_layer;
}

// Layer il for r's tokens at pos onward on their residual streams x; token is the first's. With
// chain (a whole forward, encode) qwen4exp's layer leaves its last combine to the next layer's first
// norm when q4_takes_combine, and takes the previous layer's: x is whole after the layer only
// without chain.
static int layer(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, uint32_t token, const fwd_rows *r, magma_arg x,
                 int predict, int chain, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    if (il >= hp->n_layer) {
        magma_errf(err, err_len, "layer %u of %u", il, hp->n_layer);
        return -1;
    }
    const ffn_layer *F = &f->ff[il];
    const uint32_t n = hp->n_embd, nt = r->n;
    const float eps = (float)hp->rms_eps;
    magma_buf *s = f->scratch;
    const magma_arg h = r->h, mix = r->mix, res = r->res, h2 = r->h2, ffn = r->ffn;
    const magma_arg h2_f16 = {f->route, f->router_in + il * f->router_in_stride};
    magma_fwd_seg kind = MAGMA_SEG_N;
    f->predicted[il] = 0;
    // A step's router inputs and predictions are not kept: magma_fwd_steps refuses both.
    if (nt > 1 && (f->router_inputs || predict)) {
        magma_errf(err, err_len, "a step of %u tokens: without router inputs or predictions only", nt);
        return -1;
    }
    if (f->q4) {
        // As step_qwen4's layer: the n-gram block on its layer, then the token mixer and the MoE
        // block each between a mixer and a combine, x the hc streams. The next-layer predictor is
        // qwen35moe's alone, its router reading the residual stream (magma_ref_predict): predict is
        // ignored. A step's h2 and h share their region, as its ffn and mix do.
        if (token >= hp->n_vocab) {
            magma_errf(err, err_len, "token %u of a vocabulary of %u", token, hp->n_vocab);
            return -1;
        }
        const magma_layer *L = &f->m->layers[il];
        const hc_layer *C = &f->hc[il];
        // A combine goes into the norm of the mixer after it, one kernel in place of two, bit for bit
        // (kcheck's hc_combine_norm), as prompt_layer_q4's: the mixer block's always, the MoE
        // block's with chain. The previous layer's MoE output waits in ffn, which nothing writes
        // before this layer's first mixer reads it.
        const int takes = chain && q4_takes_combine(f, il),
                  leaves = chain && il + 1 < hp->n_layer && q4_takes_combine(f, il + 1);
        if (((int32_t)il == hp->ple_layer && ple(f, b, il, r, token, x, err, err_len)) ||
            hc_mix(f, b, r, takes ? &ffn : NULL, C->attn_norm, L->hc_attn_down, C->attn_down, L->hc_attn_up,
                   C->attn_up, x, h, err, err_len) ||
            (f->df && magma_dflash_capture(f->df, b, il, h, pos, nt, nt == 1, 0, NULL, err, err_len)) ||
            mixer(f, b, il, pos, r, h, mix, &kind, err, err_len) || segment(f, b, kind, 1, err, err_len) ||
            hc_mix(f, b, r, &mix, C->ffn_norm, L->hc_ffn_down, C->ffn_down, L->hc_ffn_up, C->ffn_up, x, h2, err,
                   err_len) ||
            (f->router_inputs && magma_k_to_f16(b, n, h2, h2_f16, err, err_len)) ||
            moe(f, b, il, r, h2, ffn, err, err_len) || (!leaves && hc_combine(f, b, r, ffn, x, err, err_len)))
            return -1;
        return segment(f, b, MAGMA_SEG_MOE, 1, err, err_len);
    }
    // As magma_ref_step's layer: the mixer on attn_norm of the stream, added to it; the MoE block on
    // post_attention_norm of the sum, added to that.
    if (magma_k_rms_norm(b, n, nt, eps, x, F->attn_norm, h, err, err_len) ||
        mixer(f, b, il, pos, r, h, mix, &kind, err, err_len) || magma_k_add(b, nt * n, x, mix, res, err, err_len) ||
        segment(f, b, kind, 1, err, err_len) || magma_k_rms_norm(b, n, nt, eps, res, F->post_norm, h2, err, err_len))
        return -1;
    if ((f->router_inputs && magma_k_to_f16(b, n, h2, h2_f16, err, err_len)) ||
        moe(f, b, il, r, h2, ffn, err, err_len) || magma_k_add(b, nt * n, res, ffn, x, err, err_len))
        return -1;
    if (predict && il + 1 < hp->n_layer) {
        // The next-layer predictor: the next layer's router on this layer's output, normed with the
        // next layer's post_attention_norm as its router input is; only the next mixer's output,
        // still to be added, is missing.
        const ffn_layer *N = &f->ff[il + 1];
        const magma_arg pn = {s, f->pred_norm}, logits = {s, f->logits};
        if (magma_k_rms_norm(b, n, 1, eps, x, N->post_norm, pn, err, err_len) ||
            matvec(f, b, router_of(f, il + 1), N->router, pn, logits, err, err_len) ||
            magma_k_route(b, hp->n_expert, hp->n_expert_used, hp->n_expert_norm, 1, logits, route_slot(f, il, 2),
                        route_slot(f, il, 3), err, err_len))
            return -1;
        f->predicted[il] = 1;
    }
    return segment(f, b, MAGMA_SEG_MOE, 1, err, err_len);
}

int magma_fwd_layer(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, uint32_t token, magma_arg x, int predict,
                  char *err, size_t err_len) {
    const fwd_rows r = rows_one(f);
    return layer(f, b, il, pos, token, &r, x, predict, 0, err, err_len);
}

static int screened(const magma_fwd *f) { return f->screen && f->top; }

// The head's logits of nt normed inputs and each one's greedy pick, ALIGN bytes apart at best; part
// the argmax's scratch, stride bytes a token.
static int head_logits(const magma_fwd *f, magma_batch *b, uint32_t nt, magma_arg normed, magma_arg logits, magma_arg part,
                       uint64_t stride, magma_arg best, char *err, size_t err_len) {
    const uint32_t n_vocab = f->m->hp.n_vocab;
    if (screened(f))
        return magma_headscreen_encode(f->screen, b, nt, f->top, magma_headscreen_eps(f->top), normed, logits, best, ALIGN,
                                       err, err_len);
    if (matvec_n(f, b, f->m->output, f->output, nt, normed, logits, err, err_len)) return -1;
    for (uint32_t t = 0; t < nt; t++)
        if (magma_k_argmax(b, n_vocab, arg_at(logits, (uint64_t)t * n_vocab * sizeof(float)), arg_at(part, t * stride),
                         arg_at(best, t * ALIGN), err, err_len))
            return -1;
    return 0;
}

void magma_fwd_head_settle(magma_fwd *f, uint32_t n_tok) {
    if (!screened(f)) return;
    const fwd_rows r = n_tok > 1 ? rows_step(f, n_tok) : rows_one(f);
    magma_headscreen_settle(f->screen, n_tok, arg_host(r.onorm), arg_host(r.ologits), arg_host(r.obest), ALIGN);
}

void magma_fwd_head_whole(magma_fwd *f, int row) {
    if (!screened(f)) return;
    const fwd_rows r = row < 0 ? rows_one(f) : rows_step(f, (uint32_t)row + 1);
    const uint32_t t = row < 0 ? 0 : (uint32_t)row;
    const magma_hparams *hp = &f->m->hp;
    magma_headscreen_whole(f->screen, (const float *)arg_host(r.onorm) + (uint64_t)t * hp->n_embd,
                           (float *)arg_host(r.ologits) + (uint64_t)t * hp->n_vocab);
}

// As magma_ref_step for r's tokens at pos onward: the embedding rows, the layers, the output norm and
// head; then each token's greedy pick.
static int encode(magma_fwd *f, magma_batch *b, const uint32_t *tokens, uint32_t pos, const fwd_rows *r, int predict,
                  char *err, size_t err_len) {
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t nt = r->n, streams = f->res_len / hp->n_embd;
    const magma_arg x = r->x, normed = r->onorm, logits = r->ologits;
    f->n_seg = 0;
    // A queued forward (magma_fwd_queue) starts at a pause: the feed writes the token's row, then
    // releases it.
    const int queued = f->q.encoding;
    if (queued && magma_batch_await(b, f->q.fence, f->q.start, err, err_len)) return -1;
    // The host decodes the tokens' embedding rows into x, each into its token's every stream, and no
    // batch in flight reads x or pemb: a step's batch ends before the next call. The n-gram rows
    // start first, read while the host encodes the layers before theirs.
    if (nt > 1) {
        // A step's n-gram rows go into pemb, the history advanced through its tokens. A failure
        // leaves them in flight: the caller waits for them.
        ahead_rows(f, tokens, nt);
        if (hp->ple_layer >= 0) ple_launch(f, f->prep_rows, nt * hp->ple_n_heads, arg_host(r->pemb), tokens[0]);
        if (embed_rows(f, tokens, nt, streams, arg_host(x), err, err_len)) return -1;
    } else if (!queued) {  // a queued forward's rows are the feed's
        if (hp->ple_layer >= 0) ple_start(f, tokens[0]);
        if (embed(f, tokens[0], streams, arg_host(x), err, err_len)) return -1;
    }
    // Segments of 1, 2, 4 layers, doubling up to f->split: the GPU starts after the first layer and
    // the host encodes each next segment while the GPU runs the one before, half as long. No flush
    // after the last layer: the head is committed by the batch's end (magma_fwd_token). A queued
    // forward is wholly encoded before the GPU reaches it, so its layers go in one segment and its
    // head alone in the last, committed after the pick check reads the logits the head overwrites
    // (magma_fwd_queue); each gap between segments idles the GPU about 0.043 ms.
    uint32_t len = 1, next = queued ? hp->n_layer : 1;
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        if (layer(f, b, il, pos, tokens[0], r, x, predict, 1, err, err_len)) return -1;
        if (f->profile || !f->split || il + 1 != next || (il + 1 == hp->n_layer && !queued)) continue;
        if (magma_batch_flush(b, err, err_len)) return -1;
        len = len * 2 < f->split ? len * 2 : f->split;
        next += len;
    }
    const int head = f->q4 ? hc_mix(f, b, r, NULL, f->output_hc_norm, m->output_hc_down, f->output_hc_down, m->output_hc_up,
                                    f->output_hc_up, x, normed, err, err_len)
                           : magma_k_rms_norm(b, hp->n_embd, nt, (float)hp->rms_eps, x, f->output_norm, normed, err,
                                            err_len);
    if (head || head_logits(f, b, nt, normed, logits, r->opart, r->opart_stride, r->obest, err, err_len)) return -1;
    // With the queue on, the head's last dispatch tells the host its logits and pick are written
    // (magma_fwd_queue_wait).
    if (f->q.mark && magma_batch_publish(b, f->q.fence, f->q.mark, err, err_len)) return -1;
    return segment(f, b, MAGMA_SEG_HEAD, 0, err, err_len);
}

// Hands a forward of n_tok tokens to the streaming service, if on, before it is encoded: the
// service then waits for each of its layers' pauses, reading ahead as wide as the forward's tokens
// say (ahead or ahead_wide).
// held: a queued forward, whose GPU work waits for its feed (stream_open).
static void stream_arm(magma_fwd *f, uint32_t n_tok, int held) {
    if (!f->st.on) return;
    // The last forward's batch has ended, so no pause is in flight: a counter near its top starts
    // over, after about 35 million tokens of 40 layers.
    if (f->st.next > MAGMA_FENCE_MAX - FENCE_STRIDE * f->m->hp.n_layer) {
        magma_fence_reset(f->st.fence);
        f->st.next = 0;
    }
    pthread_mutex_lock(&f->st.lock);
    f->st.token_ahead = n_tok > 1 ? f->st.ahead_wide : f->st.ahead;
    f->st.token_split = f->st.split > 0 && n_tok >= f->st.split;
    f->st.ring[f->st.armed % STREAM_RING] = (stream_fwd){f->st.next, n_tok, f->st.token_ahead, f->st.token_split};
    f->st.armed++;
    if (!held) {
        f->st.opened = f->st.armed;
        pthread_cond_signal(&f->st.cond);
    }
    pthread_mutex_unlock(&f->st.lock);
    f->st.in_token = 1;
}

// The queued forward's GPU work may start: the service waits for its pauses from now on. Called before
// every release of its start, a failure's too, or its pauses would wait for a service asleep.
static void stream_open(magma_fwd *f) {
    if (!f->st.on) return;
    pthread_mutex_lock(&f->st.lock);
    f->st.opened = f->st.armed;
    pthread_cond_signal(&f->st.cond);
    pthread_mutex_unlock(&f->st.lock);
}

// After the armed forward is encoded, rc its result.
static void stream_end(magma_fwd *f, int rc) {
    if (!f->st.on) return;
    f->st.in_token = 0;
    f->st.token_ahead = 0;  // the service reads this forward's from ring
    f->st.token_split = 0;
    f->st.next += FENCE_STRIDE * f->m->hp.n_layer;
    f->st.broken |= rc != 0;
}

int magma_fwd_token(magma_fwd *f, magma_batch *b, uint32_t token, uint32_t pos, int predict, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    if (queue_idle(f, err, err_len)) return -1;
    if (token >= hp->n_vocab) {
        magma_errf(err, err_len, "token %u of a vocabulary of %u", token, hp->n_vocab);
        return -1;
    }
    // Restores hide the positions encoded since the save; out of order, some would stay visible.
    if (pos != f->n_pos) {
        magma_errf(err, err_len, "position %u, the next is %u: positions go in order from 0, a reset or a restore", pos,
                 f->n_pos);
        return -1;
    }
    if (magma_fwd_stream_status(f, err, err_len) != 0) return -1;
    queue *q = &f->q;
    if (q->on) {
        // No forward is in flight (magma_fwd_queue_pending says none waits, and the caller ended the
        // batches): a counter near its top starts over.
        if (q->next > MAGMA_FENCE_MAX - 2 * QUEUE_VALUES) {
            magma_fence_reset(q->fence);
            q->next = 0;
        }
        q->mark = q->next + 5;
        q->next += QUEUE_VALUES;
    }
    stream_arm(f, 1, 0);
    const fwd_rows r = rows_one(f);
    const int rc = encode(f, b, &token, pos, &r, predict, err, err_len);
    const uint32_t mark = q->mark;
    q->mark = 0;
    char ple_err[sizeof f->ple_err];
    if (rc) ple_wait(f, ple_err, sizeof ple_err);  // a failure before ple leaves the rows in flight
    stream_end(f, rc);
    if (rc) return -1;
    q->head = mark;
    f->n_pos = pos + 1;
    f->pend = 0;  // the token's launches folded them
    f->step_n = 0;
    f->mtp_src = MTP_H_TOKEN;
    return 0;
}

int magma_fwd_set_queue(magma_fwd *f, int on, char *err, size_t err_len) {
    queue *q = &f->q;
    if (q->pending) return queue_idle(f, err, err_len);
    if (on && !q->fence) {
        q->fence = magma_fence_new(f->gpu);
        if (!q->fence) {
            magma_errf(err, err_len, "the queue: no fence");
            return -1;
        }
        q->next = 0;
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        q->ticks_per_s = 1e9 * tb.denom / tb.numer;
        q->head_margin = QUEUE_HEAD_MARGIN;
    }
    q->on = on;
    q->head = 0;
    return 0;
}

void magma_fwd_queue_stats(const magma_fwd *f, uint64_t *waits, uint64_t *slept, uint64_t *late, double *spun,
                          double *over) {
    *waits = f->q.waits;
    *slept = f->q.slept;
    *late = f->q.late;
    *spun = f->q.spun;
    *over = f->q.over;
}

int magma_fwd_can_queue(const magma_fwd *f) {
    const queue *q = &f->q;
    const stream *st = &f->st;
    // One token's plain forward only: a drafter's captures, the MTP layer's inputs, router inputs and
    // a profile's segments all read the forward as it is encoded. The fences' counters must not need
    // a reset, which only a forward with nothing in flight may do, and the service's ring must hold
    // the queued forward beside the ones it still serves.
    return q->on && !q->pending && !f->df && !f->mtp_w && !f->router_inputs && !f->profile &&
           q->next <= MAGMA_FENCE_MAX - 2 * QUEUE_VALUES &&
           (!st->on || (st->next <= MAGMA_FENCE_MAX - 2 * FENCE_STRIDE * f->m->hp.n_layer &&
                        st->armed - atomic_load(&st->done) < STREAM_RING - 1));
}

int magma_fwd_queue(magma_fwd *f, magma_batch *b, uint32_t pos, char *err, size_t err_len) {
    queue *q = &f->q;
    if (!magma_fwd_can_queue(f)) {
        magma_errf(err, err_len, "no forward may be queued now (magma_fwd_can_queue)");
        return -1;
    }
    if (pos != f->n_pos) {
        magma_errf(err, err_len, "position %u, the next is %u: positions go in order from 0, a reset or a restore", pos,
                 f->n_pos);
        return -1;
    }
    q->start = q->next + 1;
    q->ple = q->next + 3;
    q->mark = q->next + 5;
    q->next += QUEUE_VALUES;
    q->encoding = 1;
    stream_arm(f, 1, 1);
    const fwd_rows r = rows_one(f);
    const uint32_t token = 0;  // unread: the parts that read the token wait for the feed
    const int rc = encode(f, b, &token, pos, &r, 0, err, err_len);
    q->encoding = 0;
    const uint32_t mark = q->mark;
    q->mark = 0;
    stream_end(f, rc);
    if (rc) {
        // The committed segments must not spin for ever: released, they run on whatever io holds.
        stream_open(f);
        magma_fence_release(q->fence, q->ple + 1);
        return -1;
    }
    q->pending = 1;
    q->pos = pos;
    q->queued_head = mark;
    f->n_pos = pos + 1;
    f->pend = 0;  // the token's launches fold them
    f->step_n = 0;
    f->mtp_src = MTP_H_TOKEN;
    return 0;
}

int magma_fwd_queue_pending(const magma_fwd *f) { return f->q.pending; }

int magma_fwd_queue_feed(magma_fwd *f, uint32_t token, char *err, size_t err_len) {
    queue *q = &f->q;
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    if (!q->pending) {
        magma_errf(err, err_len, "no queued forward awaits a token");
        return -1;
    }
    int rc = 0;
    if (token >= hp->n_vocab) {
        magma_errf(err, err_len, "token %u of a vocabulary of %u", token, hp->n_vocab);
        rc = -1;
    }
    // The forward before has published its head, so the service has released its last pause and
    // counts it served at once: its check runs before this one's routes overwrite the slots.
    stream *st = &f->st;
    if (!rc && st->on) {
        const uint64_t k = st->armed - 1;
        while (atomic_load_explicit(&st->done, memory_order_acquire) < k && !atomic_load(&st->failed)) {
        }
        rc = stream_check(f, k, err, err_len);
    }
    if (!rc) {
        ((_Float16 *)magma_buf_ptr(f->mask))[q->pos] = 0;
        // As encode's: the n-gram rows start first, the token's row starts every stream.
        if (hp->ple_layer >= 0) ple_start(f, token);
        rc = embed(f, token, f->res_len / hp->n_embd, magma_buf_ptr(f->io), err, err_len);
    }
    // Released even after a failure: the GPU must not spin for ever, and the caller then resets.
    stream_open(f);
    magma_fence_release(q->fence, q->start + 1);
    if (f->q4 && hp->ple_layer >= 0) {
        char ple_err[sizeof f->ple_err];
        const int prc = ple_wait(f, rc ? ple_err : err, rc ? sizeof ple_err : err_len);
        if (!rc && prc) rc = -1;
        if (!rc) ngram_push(hp, f->prev, token);
    }
    magma_fence_release(q->fence, q->ple + 1);
    q->pending = 0;
    q->head = q->queued_head;
    return rc;
}

void magma_fwd_queue_abort(magma_fwd *f) {
    queue *q = &f->q;
    if (!q->pending) return;
    stream_open(f);
    magma_fence_release(q->fence, q->ple + 1);
    q->pending = 0;
    q->head = q->queued_head;
}

int magma_fwd_queue_wait(magma_fwd *f, magma_batch *b, char *err, size_t err_len) {
    queue *q = &f->q;
    if (!q->head) {
        magma_errf(err, err_len, "no forward's head to wait for: the queue is off or nothing was encoded");
        return -1;
    }
    // Blocking through every segment but the head's hides the wake-up behind the last layers; the
    // spin then sees the head's publish about 20 us after it, where the command buffer's end takes
    // 0.15 ms more to wake a waiting thread. A sleep first
    // covers the head's time but the margin, the time learnt as pause_wait learns a pause's: the
    // shortest seen at once, a longer by a quarter of the difference.
    magma_batch_wait(b, 1);
    q->waits++;
    const double from = now();
    int slept = 0;
    double over = 0;
    const double left = q->head_expect - q->head_margin;
    if (left >= PAUSE_SLEEP_MIN && magma_fence_reached(q->fence) < q->head) {
        const uint64_t due = mach_absolute_time() + (uint64_t)(left * q->ticks_per_s);
        mach_wait_until(due);
        const uint64_t woke = mach_absolute_time();
        over = woke > due ? (double)(woke - due) / q->ticks_per_s : 0;
        q->over += over;
        slept = 1;
        q->slept++;
    }
    // Without a sleep a head ended before the wait shows nothing. After one, a timer late by the
    // margin or more widens it; otherwise the head ran shorter than expected, and the next wait
    // spins all the way to measure it again. head_expect > 0 after a sleep, as left needs it.
    const int ended = magma_fence_reached(q->fence) >= q->head;
    if (ended && slept) q->late++;
    if (ended && slept && over >= q->head_margin)
        q->head_margin = fmin(1.5 * over, q->head_expect);
    else {
        q->head_margin = fmax(QUEUE_HEAD_MARGIN_MIN, 0.99 * q->head_margin);
        if (ended && slept) q->head_expect = 0;
    }
    if (ended) return 0;
    const double spin_from = now();
    for (uint32_t n = 0; magma_fence_reached(q->fence) < q->head; n++)
        if (n % 4096 == 4095 && magma_batch_settled(b) && magma_fence_reached(q->fence) < q->head) {
            magma_errf(err, err_len, "the forward's batch ended without its head's publish: it failed");
            return -1;
        }
    const double t = now();
    q->spun += t - spin_from;
    const double seen = t - from;
    q->head_expect = q->head_expect <= 0 || seen < q->head_expect ? seen : q->head_expect + 0.25 * (seen - q->head_expect);
    return 0;
}

int magma_fwd_steps(magma_fwd *f, magma_batch *b, const uint32_t *tokens, uint32_t n, uint32_t pos, char *err,
                  size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    if (queue_idle(f, err, err_len)) return -1;
    if (n < 2 || n > f->n_slot) {
        magma_errf(err, err_len, "a step of %u tokens, not 2 to %u (magma_fwd_set_step)", n, f->n_slot);
        return -1;
    }
    if (pos != f->n_pos) {
        magma_errf(err, err_len, "position %u, the next is %u: positions go in order from 0, a reset or a restore", pos,
                 f->n_pos);
        return -1;
    }
    if (pos >= f->n_ctx || n > f->n_ctx - pos) {
        magma_errf(err, err_len, "positions %u to %u, outside the context of %u tokens", pos, pos + n - 1, f->n_ctx);
        return -1;
    }
    if (kv_room(f, (uint64_t)pos + n, err, err_len) != 0) return -1;
    for (uint32_t t = 0; t < n; t++)
        if (tokens[t] >= hp->n_vocab) {
            magma_errf(err, err_len, "token %u of a vocabulary of %u", tokens[t], hp->n_vocab);
            return -1;
        }
    if (magma_fwd_stream_status(f, err, err_len) != 0) return -1;
    // The shared mask shows the step's positions to the tokens after it; row t of pmask, n_kv
    // halves as the flash attention reads them, shows dense token t its own and the earlier ones.
    const uint32_t n_kv = (pos + n - 1 + KV_BLOCK) / KV_BLOCK * KV_BLOCK, n_dense = step_dense(f, pos, n);
    _Float16 *mask = magma_buf_ptr(f->mask), *rows = magma_buf_ptr(f->pmask);
    for (uint32_t t = 0; t < n; t++) mask[pos + t] = 0;
    for (uint32_t t = 0; t < n_dense; t++) {
        _Float16 *row = rows + (uint64_t)t * n_kv;
        memcpy(row, mask, n_kv * sizeof *row);
        for (uint32_t c = pos + t + 1; c < pos + n; c++) row[c] = MASK_HIDDEN;
    }
    int32_t *ids = (int32_t *)((uint8_t *)magma_buf_ptr(f->pcur) + f->p.ids);
    for (uint32_t t = 0; t < n; t++) ids[t] = (int32_t)tokens[t];
    if (f->q4) {  // what magma_fwd_step_keep rebuilds from; no batch in flight writes states
        memcpy(f->step_prev, f->prev, sizeof f->prev);
        memcpy(f->step_tok, tokens, n * sizeof *tokens);
        if (f->ple_pre)
            memcpy(f->ple_pre, (const uint8_t *)magma_buf_ptr(f->states) + f->ple_state, ple_bytes(f));
    }
    const fwd_rows r = rows_step(f, n);
    stream_arm(f, n, 0);
    const int rc = encode(f, b, tokens, pos, &r, 0, err, err_len);
    char ple_err[sizeof f->ple_err];
    if (rc) ple_wait(f, ple_err, sizeof ple_err);  // a failure before ple leaves the rows in flight
    stream_end(f, rc);
    if (rc) {
        for (uint32_t t = 0; t < n; t++) mask[pos + t] = MASK_HIDDEN;  // the position stays pos
        if (f->q4) memcpy(f->prev, f->step_prev, sizeof f->prev);
        return -1;
    }
    f->n_pos = pos + n;
    f->pend = n;  // the step's rows, wholly kept until magma_fwd_step_keep
    f->step_pos = pos;
    f->step_n = n;
    f->mtp_src = MTP_H_STEP;
    return 0;
}

_Static_assert(MAGMA_FWD_MAX_SEQS <= MAGMA_FWD_MAX_STEP, "a step's regions hold a token of every sequence");
_Static_assert(MAGMA_FWD_MAX_SEQS <= 32, "magma_fwd_seqs_step's set of sequences is a 32-bit mask");

int magma_fwd_seqs_step(magma_fwd *f, magma_batch *b, const uint32_t *seqs, const uint32_t *tokens, uint32_t n,
                        char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    if (queue_idle(f, err, err_len)) return -1;
    if (n < 2 || n > f->n_seqs) {
        magma_errf(err, err_len, "a step of %u sequences, not 2 to %u (magma_fwd_set_seqs)", n, f->n_seqs);
        return -1;
    }
    // Guard: these keep one sequence's rows (magma_fwd_set_seqs's guard), or one token's.
    if (f->df || f->mtp_w || f->router_inputs || f->profile) {
        magma_errf(err, err_len, "a step of several sequences without a draft, router inputs or a profile only");
        return -1;
    }
    fwd_multi M = {.n = n, .sel = f->cur, .seqs = seqs, .tokens = tokens};
    uint32_t seen = 0;
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t s = seqs[t];
        if (s >= f->n_seqs || (seen >> s & 1)) {
            magma_errf(err, err_len, "sequence %u %s", s, s >= f->n_seqs ? "of fewer" : "twice in a step");
            return -1;
        }
        seen |= 1u << s;
        if (tokens[t] >= hp->n_vocab) {
            magma_errf(err, err_len, "token %u of a vocabulary of %u", tokens[t], hp->n_vocab);
            return -1;
        }
        M.pos[t] = s == f->cur ? f->n_pos : f->seqs[s].n_pos;
        if (M.pos[t] >= f->n_ctx) {
            magma_errf(err, err_len, "sequence %u at position %u, outside the context of %u tokens", s, M.pos[t], f->n_ctx);
            return -1;
        }
        if (kv_room(f, (uint64_t)M.pos[t] + 1, err, err_len) != 0) return -1;
    }
    if (magma_fwd_stream_status(f, err, err_len) != 0) return -1;
    int32_t prev[MAGMA_FWD_MAX_SEQS][MAGMA_PLE_MAX_NGRAM];  // the histories before, for a failure
    for (uint32_t t = 0; t < n; t++) memcpy(prev[t], seq_prev(f, seqs[t]), sizeof prev[t]);
    int32_t *ids = (int32_t *)((uint8_t *)magma_buf_ptr(f->pcur) + f->p.ids);
    for (uint32_t t = 0; t < n; t++) ids[t] = (int32_t)tokens[t];
    const fwd_rows r = rows_step(f, n);
    stream_arm(f, n, 0);
    f->multi = &M;
    const int rc = encode(f, b, tokens, M.pos[0], &r, 0, err, err_len);
    f->multi = NULL;
    seq_swap(f, M.sel);  // a failure inside a mixer may leave another selected
    char ple_err[sizeof f->ple_err];
    if (rc) ple_wait(f, ple_err, sizeof ple_err);  // a failure before ple leaves the rows in flight
    stream_end(f, rc);
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t s = seqs[t];
        if (rc) {  // each position stays its sequence's
            ((_Float16 *)magma_buf_ptr(seq_mask(f, s)))[M.pos[t]] = MASK_HIDDEN;
            memcpy(seq_prev(f, s), prev[t], sizeof prev[t]);
            continue;
        }
        fwd_seq *q = &f->seqs[s];
        uint32_t *n_pos = s == f->cur ? &f->n_pos : &q->n_pos, *step_n = s == f->cur ? &f->step_n : &q->step_n;
        *n_pos = M.pos[t] + 1;
        *step_n = 0;
    }
    if (rc) return -1;
    f->mtp_src = MTP_H_NONE;
    return 0;
}

const float *magma_fwd_step_logits(const magma_fwd *f, uint32_t t) {
    return (const float *)((const uint8_t *)magma_buf_ptr(f->pcur) + f->p.slog) + (uint64_t)t * f->m->hp.n_vocab;
}

uint32_t magma_fwd_step_best(const magma_fwd *f, uint32_t t) {
    return *(const uint32_t *)((const uint8_t *)magma_buf_ptr(f->pcur) + f->p.sbest + (uint64_t)t * ALIGN);
}

int magma_fwd_step_keep(magma_fwd *f, uint32_t k, char *err, size_t err_len) {
    if (queue_idle(f, err, err_len)) return -1;
    if (f->step_n == 0 || k == 0 || k > f->step_n) {
        magma_errf(err, err_len, "keeping %u tokens of a step of %u", k, f->step_n);
        return -1;
    }
    if (f->df) magma_dflash_keep(f->df, k);
    _Float16 *mask = magma_buf_ptr(f->mask);
    for (uint32_t i = f->step_pos + k; i < f->step_pos + f->step_n; i++) mask[i] = MASK_HIDDEN;
    if (f->q4 && k < f->step_n) {
        // The n-gram history as the first k tokens leave it. The convolution's window, W rows of
        // res_len floats oldest first, went from pre to pre[n..W-1] then the step's rows x[0..n-1]
        // (magma_fwd_set_step keeps n <= W); the kept tokens leave pre[k..W-1] then x[0..k-1], which
        // sit at W - n onward. The step's batch has ended: states is the host's to write.
        const magma_hparams *hp = &f->m->hp;
        const uint32_t n_prev = hp->ple_ngram - 1;
        memcpy(f->prev, f->step_prev, sizeof f->prev);
        for (uint32_t t = 0; t < k; t++) {
            for (uint32_t i = 0; i + 1 < n_prev; i++) f->prev[i] = f->prev[i + 1];
            f->prev[n_prev - 1] = (int32_t)f->step_tok[t];
        }
        if (f->ple_pre) {
            const uint64_t row = (uint64_t)f->res_len * sizeof(float), w = ple_bytes(f) / row;
            uint8_t *win = (uint8_t *)magma_buf_ptr(f->states) + f->ple_state;
            memmove(win + (w - k) * row, win + (w - f->step_n) * row, k * row);
            memcpy(win, f->ple_pre + k * row, (w - k) * row);
        }
    }
    f->pend = k;  // the next launch folds the first k rows of the tapes
    f->n_pos = f->step_pos + k;
    f->step_n = 0;
    return 0;
}

// As magma_fwd_deltanet for n_tok tokens in order, in and out [n_tok][n_embd]: the products over the
// batch, the convolution and the delta rule through its tokens one after the other.
static int prompt_deltanet(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t n_tok, magma_arg in, magma_arg out, char *err,
                           size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const magma_layer *L = &f->m->layers[il];
    const dn_layer *D = &f->dn[il];
    const uint32_t hd = hp->ssm_d_state, nk = hp->ssm_n_group, nv = hp->ssm_dt_rank;
    const float eps = (float)hp->rms_eps;
    const uint64_t key_bytes = (uint64_t)f->key_dim * sizeof(float);
    const magma_arg qkv = p_arg(f, f->p.qkv), conv = p_arg(f, f->p.conv), z = p_arg(f, f->p.z),
                  beta = p_arg(f, f->p.beta), alpha = p_arg(f, f->p.alpha), core = p_arg(f, f->p.core);
    // Token t's query, key and value heads lie in its convolution row, conv_dim values apart.
    const magma_arg q = conv, k = p_arg(f, f->p.conv + key_bytes), v = p_arg(f, f->p.conv + 2 * key_bytes);
    // The four products read in and write regions of their own; their halves go where the
    // convolution's rows do later, the output product's where its input was.
    const fwd_p *P = &f->p;
    const magma_k_mm proj[] = {
        f->q4 ? mm_rows(L->wqkvz, D->wqkvz, 0, f->conv_dim, n_tok, in, qkv) : mm_all(L->wqkv, D->wqkv, n_tok, in, qkv),
        f->q4 ? mm_rows(L->wqkvz, D->wqkvz, f->conv_dim, f->value_dim, n_tok, in, z)
              : mm_all(L->wqkv_gate, D->wqkv_gate, n_tok, in, z),
        f->q4 ? mm_rows(L->ssm_ba, D->ba, 0, nv, n_tok, in, beta) : mm_all(L->ssm_beta, D->beta, n_tok, in, beta),
        f->q4 ? mm_rows(L->ssm_ba, D->ba, nv, nv, n_tok, in, alpha) : mm_all(L->ssm_alpha, D->alpha, n_tok, in, alpha),
    };
    const magma_k_mm last = mm_all(L->ssm_out, D->out, n_tok, core, out);
    return mm_group(f, b, proj, 4, P->conv, P->z, err, err_len) ||
                   magma_k_conv_l2(b, f->conv_dim, hd, 2 * nk, hp->ssm_d_conv, n_tok, eps, qkv, D->conv1d,
                                   D->conv_state, D->conv_state, conv, err, err_len) ||
                   magma_k_gated_delta_net_prompt(b, hd, nk, nv, n_tok, f->conv_dim, q, k, v, alpha, beta, D->dt_bias,
                                                D->a, D->state, D->state, core, err, err_len) ||
                   magma_k_rms_norm_gate(b, hd, nv * n_tok, eps, !f->q4, core, D->norm, z, core, err, err_len) ||
                   mm_group(f, b, &last, 1, P->qkv, P->conv, err, err_len)
               ? -1
               : 0;
}

// qwen4exp's indexer for the n_tok tokens at pos (magma_fwd_attention's, over the batch): their raw
// keys into the f16 cache; the pools they complete, all at once, each at its first position; once
// the last token sees more than n_top whole pools, *sparse set, every token's query heads, normed
// and rotated, into iq, for index_select to score and list a chunk of them at a time.
// The index lists of the n_tok tokens at pos (at most MAGMA_FWD_ATTN_ROWS), their query heads from
// row `row` of iq: each token's heads score the pools it sees, and its list in qidx keeps the best
// and the tail, a row seeing n_top or fewer pools every cell up to its own; at most n_sel cells.
// qwen4exp's indexer keys of the n_tok tokens at pos onward on attention layer il, from in: the
// stages IDX_PRODUCTS to IDX_POOLS, the raw keys into the f16 ring through ik, and each pool they
// complete through imean (mean, RMSNorm, rotary at the pool's first position, f16), the launches on
// the ring split where it wraps; IDX_MEANS and IDX_POOLS launch nothing when no pool completes.
// mm: matmul's products.
static int index_keys_stage(magma_fwd *f, magma_batch *b, int stage, uint32_t il, uint32_t pos, uint32_t n_tok, int mm,
                            magma_arg in, magma_arg ik, magma_arg imean, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const magma_layer *L = magma_layer_at(f->m, il);
    const at_layer *A = &f->at[il];
    const uint32_t n = hp->idx_head_dim, pool = hp->idx_pool, p0 = pos / pool, np = (pos + n_tok) / pool - p0;
    const uint64_t hrow = (uint64_t)n * sizeof(_Float16), frow = (uint64_t)n * sizeof(float);
    if (stage == IDX_PRODUCTS) return prod(f, b, mm, L->idx_k, A->idx_k, n_tok, in, ik, err, err_len);
    if (stage == IDX_NORMS) {
        const uint32_t to_end = f->raw_rows - pos % f->raw_rows, t1 = n_tok < to_end ? n_tok : to_end;
        return magma_k_to_f16(b, t1 * n, ik, raw_row(f, A, pos), err, err_len) ||
                       (t1 < n_tok && magma_k_to_f16(b, (n_tok - t1) * n, arg_at(ik, t1 * frow), A->iraw, err, err_len))
                   ? -1
                   : 0;
    }
    if (!np) return 0;
    if (stage == IDX_MEANS) {
        const uint32_t pools_end = (f->raw_rows - p0 * pool % f->raw_rows) / pool, m1 = np < pools_end ? np : pools_end;
        return magma_k_mean_rows_f16(b, n, pool, m1, raw_row(f, A, p0 * pool), imean, err, err_len) ||
                       (m1 < np &&
                        magma_k_mean_rows_f16(b, n, pool, np - m1, A->iraw, arg_at(imean, m1 * frow), err, err_len))
                   ? -1
                   : 0;
    }
    return magma_k_head_norm_rope_step(b, n, 1, np, n, n, hp->rope_dims, p0 * pool, pool, (float)hp->rope_freq_base,
                                       (float)hp->rms_eps, 1, imean, A->idx_k_norm, arg_at(A->ipool, p0 * hrow), err,
                                       err_len);
}

static int index_keys(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, uint32_t n_tok, int mm, magma_arg in,
                      magma_arg ik, magma_arg imean, char *err, size_t err_len) {
    for (int stage = IDX_PRODUCTS; stage <= IDX_POOLS; stage++)
        if (index_keys_stage(f, b, stage, il, pos, n_tok, mm, in, ik, imean, err, err_len)) return -1;
    return 0;
}

static int prompt_indexer(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, uint32_t n_tok, uint32_t from, int mm,
                          magma_arg in, int *sparse, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const magma_layer *L = &f->m->layers[il];
    const at_layer *A = &f->at[il];
    const uint32_t n = hp->idx_head_dim, pool = hp->idx_pool, n_top = hp->idx_top_k / hp->idx_pool;
    const uint32_t n_rot = hp->rope_dims, p1 = (pos + n_tok) / pool;
    const float eps = (float)hp->rms_eps, base = (float)hp->rope_freq_base;
    const magma_arg iq = p_arg(f, f->p.iq);
    if (index_keys(f, b, il, pos, n_tok, mm, in, p_arg(f, f->p.ik), p_arg(f, f->p.imean), err, err_len)) return -1;
    if (from == n_tok || p1 <= n_top || f->dense) return 0;
    *sparse = 1;
    const magma_arg in_q = arg_at(in, (uint64_t)from * hp->n_embd * sizeof(float));
    return prod(f, b, mm, L->idx_q, A->idx_q, n_tok - from, in_q, iq, err, err_len) ||
                   magma_k_head_norm_rope(b, n, hp->idx_n_head, n_tok - from, n, n, n_rot, pos + from, base, eps, 0, iq,
                                        A->idx_q_norm, iq, err, err_len)
               ? -1
               : 0;
}

static int index_select(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t row, uint32_t pos, uint32_t n_tok,
                        char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint32_t n = hp->idx_head_dim, pool = hp->idx_pool, n_top = hp->idx_top_k / hp->idx_pool;
    if (n_tok > MAGMA_FWD_ATTN_ROWS) {
        magma_errf(err, err_len, "the index lists of %u tokens, a chunk holds %d", n_tok, MAGMA_FWD_ATTN_ROWS);
        return -1;
    }
    const magma_arg iq = p_arg(f, f->p.iq + (uint64_t)row * hp->idx_n_head * n * sizeof(float)),
                  iscore = p_arg(f, f->p.iscore), qidx = {f->qsa, f->qidx};
    return magma_k_qsa_score(b, n, hp->idx_n_head, pool, pos, n_tok, 1.0f / sqrtf((float)n), iq, f->at[il].ipool,
                             iscore, err, err_len) ||
                   magma_k_qsa_list(b, n_top, pool, pos, n_tok, f->n_sel, iscore, qidx, err, err_len)
               ? -1
               : 0;
}

// As magma_fwd_attention for the n_tok tokens at positions pos to pos + n_tok - 1, each attending
// to the cache up to its own position, the batch's last over n_kv cells; qwen4exp's indexer first,
// which may make the reads sparse. The keys and values of every token go to the cache first; then
// the queries in balanced chunks of at most MAGMA_FWD_ATTN_ROWS, each over the blocks up to its
// last token, its causal masks into pmask (on the GPU) or its index lists into qidx and its flash
// attention after them, so pmask, the scores and the index lists hold a chunk's rows. Only the
// tokens from row from on have queries and rows of out; with from n_tok the layer writes its cache
// alone.
static int prompt_attention(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, uint32_t n_tok, uint32_t from,
                            uint32_t n_kv, magma_arg in, magma_arg out, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const magma_layer *L = &f->m->layers[il];
    const at_layer *A = &f->at[il];
    const uint32_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, n_rot = hp->rope_dims;
    const float eps = (float)hp->rms_eps, base = (float)hp->rope_freq_base;
    int sparse = 0;
    if (f->q4 && (prompt_indexer(f, b, il, pos, n_tok, from, 1, in, &sparse, err, err_len) ||
                  segment(f, b, MAGMA_SEG_INDEXER, 1, err, err_len)))
        return -1;
    const float scale = 1.0f / sqrtf((float)hd);
    const uint32_t nq = n_tok - from, pos_q = pos + from;
    const uint64_t skip = (uint64_t)from * hp->n_embd * sizeof(float);
    const magma_arg qfull = p_arg(f, f->p.qfull), gate = p_arg(f, f->p.qfull + (uint64_t)hd * sizeof(float)),
                  k = p_arg(f, f->p.k), v = p_arg(f, f->p.v), attn = p_arg(f, f->p.attn),
                  tmp = {f->scratch, f->tmp}, mask = {f->pmask, 0}, qidx = {f->qsa, f->qidx};
    // Two concurrent groups: the Q, K and V products of in, each into its own region; then the
    // query's norm and rotary in place, the key's into the cache and the value's into the cache
    // (kv_norm). With the 8-bit cache a third, the cache's writes from the normed keys (kv_store).
    const magma_k_mm qkv[] = {mm_all(L->wk, A->wk, n_tok, in, k), mm_all(L->wv, A->wv, n_tok, in, v),
                            mm_all(L->wq, A->wq, nq, arg_at(in, skip), qfull)};
    if (mm_group(f, b, qkv, nq ? 3 : 2, f->p.aspare, f->p_prompt_len, err, err_len)) return -1;
    magma_batch_concurrent(b, 1);
    int rc = (nq && magma_k_head_norm_rope(b, hd, nh, nq, 2 * hd, 2 * hd, n_rot, pos_q, base, eps, 0, qfull, A->q_norm, qfull,
                                       err, err_len)) ||
         kv_norm(f, b, A, pos, n_tok, k, v, err, err_len);
    magma_batch_concurrent(b, 0);
    if (!rc && A->q8) {
        magma_batch_concurrent(b, 1);
        rc = kv_store(f, b, A, pos, n_tok, k, v, err, err_len);
        magma_batch_concurrent(b, 0);
    }
    if (rc || segment(f, b, MAGMA_SEG_ATTENTION, 1, err, err_len)) return -1;
    if (!nq) return 0;
    const uint32_t n_chunk = (nq + MAGMA_FWD_ATTN_ROWS - 1) / MAGMA_FWD_ATTN_ROWS;
    // Two or more sparse queries take the gate in the attention's write of attn:
    // the chunks balanced, each then has two or more too.
    const int gated = sparse && nq > 1 && nh == nkv * MAGMA_FA_GQA_G;
    for (uint32_t c = 0, row = 0; c < n_chunk; c++) {
        const uint32_t rows = (nq - row) / (n_chunk - c), at = pos_q + row,
                       blocks = (at + rows - 1 + KV_BLOCK_BATCH) / KV_BLOCK_BATCH * KV_BLOCK_BATCH,
                       kv = blocks < n_kv ? blocks : n_kv;
        // The batch is sparse from its last position, but a chunk whose blocks hold fewer cells
        // than a selection would select every visible one: its rows are dense (a prompt from a
        // position past 0 puts such chunks in a sparse batch).
        const int sp = sparse && kv >= f->n_sel;
        const magma_arg q_c = {qfull.buf, qfull.offset + (uint64_t)row * nh * 2 * hd * sizeof(float)},
                      attn_c = {attn.buf, attn.offset + (uint64_t)row * nh * hd * sizeof(float)};
        const magma_arg none = {NULL, 0};  // sparse queries read their index lists alone, no mask
        rc = !sp ? magma_k_causal_mask(b, at, rows, kv, mask, err, err_len) || dense_rows_held(f, A, kv, err, err_len) ||
                           magma_k_flash_attn(b, hd, nh, nkv, 2 * hd, rows, kv, scale, q_c, A->kcache, A->vcache, mask,
                                              tmp, attn_c, err, err_len)
                     : index_select(f, b, il, row, at, rows, err, err_len) ||
                           segment(f, b, MAGMA_SEG_INDEXER, 1, err, err_len) ||
                           (A->q8 ? magma_k_flash_attn_sparse_q8(b, hd, nh, nkv, 2 * hd, rows, kv, f->n_sel, scale, q_c,
                                                                 A->kq, A->vq, none, qidx, tmp, attn_c, gated, err,
                                                                 err_len)
                                  : magma_k_flash_attn_sparse(b, hd, nh, nkv, 2 * hd, rows, kv, f->n_sel, scale, q_c,
                                                              A->kcache, A->vcache, none, qidx, tmp, attn_c, gated,
                                                              err, err_len));
        // The sparse chunks' write applies the gate; a dense chunk among them takes it here.
        if (!rc && gated && !sp) {
            const magma_arg gate_c = {gate.buf, gate.offset + (uint64_t)row * nh * 2 * hd * sizeof(float)};
            rc = magma_k_sigmoid_mul(b, hd, rows * nh, 2 * hd, attn_c, gate_c, attn_c, err, err_len);
        }
        if (rc || segment(f, b, MAGMA_SEG_FLASH, 1, err, err_len)) return -1;
        row += rows;
    }
    const magma_k_mm last = mm_all(L->wo, A->wo, nq, attn, arg_at(out, skip));  // the queries have been read
    return (!gated && magma_k_sigmoid_mul(b, hd, nq * nh, 2 * hd, attn, gate, attn, err, err_len)) ||
                   mm_group(f, b, &last, 1, f->p.qfull, f->p.k, err, err_len)
               ? -1
               : 0;
}

// The gathered product of projection proj over a batch: each token's 8 experts from the expert
// cache, gate and up reading the token's x once, down one row of x per token and slot.
static int prompt_experts(magma_batch *b, const magma_fwd *f, uint32_t il, int proj, uint32_t n_tok, magma_arg x,
                          magma_arg table, uint32_t n_slot, magma_arg y, char *err, size_t err_len) {
    const magma_layer *L = &f->m->layers[il];
    const magma_tensor *t = L->exps[proj];
    return magma_k_matmul_id(b, t->type, (uint32_t)t->ne[0], (uint32_t)t->ne[1], n_slot, L->expert_bytes[proj], n_tok,
                           f->m->hp.n_expert_used, f->m->hp.n_expert, proj != MAGMA_PROJ_DOWN,
                           magma_experts_pool(f->x, il, proj), x, table, p_arg(f, f->p.mm_id), y, err, err_len);
}

// Whether layer il's routed gate and up run as one launch (magma_k_matmul_id_swiglu): one shape and
// a pair of types with a fused kernel, a down type that reads the f16 product it writes into eg
// (magma_k_matmul_id_h), and room in eu for the f16 copy of the input that kernel reads. eu is the
// separate up product's output, which the fused path never writes, so the copy takes no memory of
// its own.
static int prompt_fused(const magma_fwd *f, uint32_t il) {
    const magma_hparams *hp = &f->m->hp;
    const magma_layer *L = &f->m->layers[il];
    const magma_tensor *tg = L->exps[MAGMA_PROJ_GATE], *tu = L->exps[MAGMA_PROJ_UP];
    return tu->ne[0] == tg->ne[0] && tu->ne[1] == tg->ne[1] &&
           (uint64_t)hp->n_embd * sizeof(uint16_t) <= (uint64_t)hp->n_expert_used * hp->n_ff_exp * sizeof(float) &&
           magma_k_matmul_id_swiglu_has(tg->type, tu->type, (uint32_t)tg->ne[0], (uint32_t)tg->ne[1]) &&
           magma_k_matmul_id_h_has(L->exps[MAGMA_PROJ_DOWN]->type);
}

// The routed experts' gate, up and down products of the n_tok tokens routed by eids into y,
// [n_tok][nu][n_embd], each expert read through table, a slot table over n_slot slots of the pools;
// the rows of an expert the table leaves at -1 stay unwritten, in eg and eu as in y. EXL3's experts
// and, where prompt_fused, gate and up read in's f16 copy in xr (moe_in_f16), made once for the
// passes over the same tokens. eids NULL: the grouping by expert is still the pass before's.
static int prompt_routed(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t n_tok, magma_arg in, magma_arg xr,
                         const magma_arg *eids, magma_arg table, uint32_t n_slot, magma_arg y, char *err,
                         size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const magma_arg eg = p_arg(f, f->p.eg), eu = p_arg(f, f->p.eu);
    // One grouping of the entries by expert serves the three products; gate and up read in and the
    // grouping and write regions of their own, so they form a concurrent group.
    if (eids &&
        magma_k_matmul_id_map(b, n_tok, hp->n_expert_used, hp->n_expert, *eids, p_arg(f, f->p.mm_id), err, err_len))
        return -1;
    if (is_exl3(f, il)) {
        expert_src s = experts_of(f, il);
        s.table = table, s.n_slot = n_slot;
        const magma_k_exl3 X = exl3_of(f, il, &s);
        return magma_k_exl3_prompt(b, &X, n_tok, xr, p_arg(f, f->p.mm_id), eg, y, err, err_len);
    }
    // Gate and up with a fused kernel: their products and swiglu in one launch, eg's bytes rounded to
    // f16, which the down product reads; y keeps its bits.
    const magma_layer *L = &f->m->layers[il];
    const magma_tensor *tg = L->exps[MAGMA_PROJ_GATE], *tu = L->exps[MAGMA_PROJ_UP], *td = L->exps[MAGMA_PROJ_DOWN];
    if (prompt_fused(f, il))
        return magma_k_matmul_id_swiglu(b, tg->type, tu->type, (uint32_t)tg->ne[0], (uint32_t)tg->ne[1], n_slot,
                                        L->expert_bytes[MAGMA_PROJ_GATE], L->expert_bytes[MAGMA_PROJ_UP], n_tok,
                                        hp->n_expert_used, hp->n_expert,
                                        magma_experts_pool(f->x, il, MAGMA_PROJ_GATE),
                                        magma_experts_pool(f->x, il, MAGMA_PROJ_UP), xr, table, p_arg(f, f->p.mm_id),
                                        eg, err, err_len) ||
                       magma_k_matmul_id_h(b, td->type, (uint32_t)td->ne[0], (uint32_t)td->ne[1], n_slot,
                                           L->expert_bytes[MAGMA_PROJ_DOWN], n_tok, hp->n_expert_used, hp->n_expert, 0,
                                           magma_experts_pool(f->x, il, MAGMA_PROJ_DOWN), eg, table,
                                           p_arg(f, f->p.mm_id), y, err, err_len)
                   ? -1
                   : 0;
    magma_batch_concurrent(b, 1);
    const int rc = prompt_experts(b, f, il, MAGMA_PROJ_GATE, n_tok, in, table, n_slot, eg, err, err_len) ||
                   prompt_experts(b, f, il, MAGMA_PROJ_UP, n_tok, in, table, n_slot, eu, err, err_len);
    magma_batch_concurrent(b, 0);
    return rc || magma_k_swiglu(b, n_tok * hp->n_expert_used * hp->n_ff_exp, eg, eu, eg, err, err_len) ||
                   prompt_experts(b, f, il, MAGMA_PROJ_DOWN, n_tok, eg, table, n_slot, y, err, err_len)
               ? -1
               : 0;
}

// Ends a prompt's batch, adding its GPU span to the prompt times and, while profiling, each
// segment's GPU time to its kind. Every segment but the last was closed with its kind recorded;
// the last, still open, is an empty one or, after segment's close 0, the last kind recorded.
static int prompt_end(magma_fwd *f, magma_batch *b, char *err, size_t err_len) {
    double t0[MAGMA_BATCH_MAX_SEGMENTS], t1[MAGMA_BATCH_MAX_SEGMENTS];
    uint32_t n = 0;
    magma_batch_clock clock;
    const uint32_t n_seg = f->profile ? f->n_seg : 0;
    f->n_seg = 0;
    const double w0 = now();
    if (magma_batch_end_timed(b, t0, t1, &n, &clock, err, err_len)) return -1;
    f->pt.wait += now() - w0;
    f->pt.queued += clock.start - clock.kernel;
    if (clock.woke > clock.end) f->pt.woke += clock.woke - clock.end;
    if (f->profile && (n < n_seg || n > n_seg + 1)) {
        magma_errf(err, err_len, "a profiled batch of %u segments with %u kinds recorded", n, n_seg);
        return -1;
    }
    for (uint32_t i = 0; i < n_seg; i++) f->pt.gpu[f->seg[i]] += t1[i] - t0[i];
    if (n == 0) return 0;
    f->pt.span += t1[n - 1] - t0[0];
    for (uint32_t i = 1; i < n; i++)
        if (t0[i] > t1[i - 1]) f->pt.gaps += t0[i] - t1[i - 1];
    if (f->pt_end > 0 && clock.start > f->pt_end) {
        f->pt.between += clock.start - f->pt_end;
        if (f->pt_start) f->pt.starts += clock.start - f->pt_end;
    }
    f->pt_end = clock.end;
    f->pt_start = 0;
    f->pt.batches++;
    return 0;
}

// Closes the open batch segment, as the MoE block's when profiling.
static int prompt_flush(magma_fwd *f, magma_batch *b, char *err, size_t err_len) {
    return f->profile ? segment(f, b, MAGMA_SEG_MOE, 1, err, err_len) : magma_batch_flush(b, err, err_len);
}

// The forward keeps one staging set for the GPU while the host writes the other.
_Static_assert(MAGMA_EXPERTS_STAGE_SETS == 2, "a batched prompt alternates between two staging sets");

#define STAGE_BOTH 3u  // f->stage_busy with both sets read

// The experts one staging round of layer il may read: a set's worth while the products encoded last
// read the other set, both sets' when they read none or both.
static uint32_t stage_room(const magma_fwd *f, uint32_t il) {
    const uint32_t n_stage = magma_experts_set_slots(f->x, il);
    return f->stage_busy == 0 || f->stage_busy == STAGE_BOTH
               ? MAGMA_EXPERTS_STAGE_SETS * n_stage
               : n_stage;
}

// Reads k experts of layer il, stage_room at most, into the staging slots the products encoded
// last do not read, once the segments before the last committed one have ended: the slots'
// earlier readers are among those, and the last segment, which the GPU may still run, reads the
// other set or none. When it reads both sets the read waits for it too, with the GPU idle. Past a
// set's worth the experts take both sets through the first one's table (magma_experts_stage). The
// first set written to *set.
static int prompt_stage(magma_fwd *f, magma_batch *b, uint32_t il, const int32_t *ids, uint32_t k, int ahead,
                        uint32_t *set, char *err, size_t err_len) {
    *set = f->stage_busy == 1 ? 1 : 0;
    const double w0 = now();
    magma_batch_wait(b, f->stage_busy >> *set & 1 ? 0 : 1);
    const double r0 = now();
    f->pt.wait += r0 - w0;
    if (magma_experts_stage(f->x, il, *set, ids, k, ahead, err, err_len)) return -1;
    const double r = now() - r0;
    f->pt.read += r;
    if (ahead) f->pt.read_ahead += r;
    return 0;
}

// Ends the batch inside a MoE block, waiting for the GPU, and opens the next one, so the CPU may
// read what the batch wrote and refill the slots it read. With a guess for layer il (f->n_guess),
// the batch's last segment is committed first and the guessed experts worth reading for a batch of
// n_tok tokens (magma_fwd_guess_take) are read into a staging set while the GPU runs it, the set to
// *guess_set; none when that segment reads both sets, which leaves no set to write under it. On a
// failure *b is NULL.
static int prompt_sync(magma_fwd *f, magma_batch **b, uint32_t il, uint32_t n_tok, uint32_t *guess_set, char *err,
                       size_t err_len) {
    // The guess keeps a set's most slots (prompt_guess); a set holds fewer until the cache lends.
    const uint32_t n_stage = magma_experts_set_slots(f->x, il);
    const size_t at = (size_t)il * magma_experts_stage_slots(f->x, il);
    const uint32_t n_guess = f->n_guess[il] < n_stage ? f->n_guess[il] : n_stage;
    const uint32_t k = f->stage_busy == STAGE_BOTH ? 0 : magma_fwd_guess_take(f->guess_routes + at, n_guess, n_stage,
                                                                              n_tok, f->guess_tok[il]);
    int rc = segment(f, *b, MAGMA_SEG_MOE, 0, err, err_len);
    if (!rc && k > 0)
        rc = magma_batch_commit(*b, err, err_len) ||
             prompt_stage(f, *b, il, f->guess + at, k, 1, guess_set, err, err_len);
    char end_err[512];
    const int rc_end = prompt_end(f, *b, end_err, sizeof end_err);  // ended even after a failure, which frees it
    f->stage_busy = 0;
    if (!rc && rc_end) magma_errf(err, err_len, "%s", end_err);
    *b = rc || rc_end ? NULL : magma_batch_begin(f->gpu);
    if (!rc && !rc_end && !*b) magma_errf(err, err_len, "out of memory");
    return *b ? 0 : -1;
}

uint32_t magma_fwd_guess_take(const uint32_t *routes, uint32_t n, uint32_t n_set, uint32_t n_tok,
                              uint32_t n_tok_before) {
    uint32_t k = 0;
    if (n < n_set) return 0;
    while (k < n && n_tok_before > 0 && (uint64_t)routes[k] * n_tok >= n_tok_before) k++;
    return k;
}

// Layer il's guess for the next micro-batch: the n_rest experts of f->rest, which it staged in
// this one of n_tok tokens, the ones most of the batch's routes went to first, ties to the lower
// id, and as many as a staging set holds with the slots the cache may lend it.
static int guess_key_desc(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? 1 : x > y ? -1 : 0;
}

static void prompt_guess(magma_fwd *f, uint32_t il, uint32_t n_rest, uint32_t n_tok) {
    const uint32_t n_stage = magma_experts_stage_slots(f->x, il);
    int32_t *g = f->guess + (size_t)il * n_stage;
    uint32_t *routes = f->guess_routes + (size_t)il * n_stage;
    f->n_guess[il] = n_rest < n_stage ? n_rest : n_stage;
    f->guess_tok[il] = n_tok;
    for (uint32_t i = 0; i < n_rest; i++)
        f->guess_key[i] = (uint64_t)f->seen[f->rest[i]] << 32 | (UINT32_MAX - (uint32_t)f->rest[i]);
    qsort(f->guess_key, n_rest, sizeof *f->guess_key, guess_key_desc);
    for (uint32_t i = 0; i < f->n_guess[il]; i++) {
        g[i] = (int32_t)(UINT32_MAX - (uint32_t)f->guess_key[i]);
        routes[i] = (uint32_t)(f->guess_key[i] >> 32);
    }
}

// A prompt's micro-batch, unit k of its group: its n_tok tokens at pos, the cache
// blocks its last token's attention reads (n_kv), its rows (unit_make), its routes and its MoE
// block's products, the routed experts' (ed) and the shared one's (sd). from: the first of its rows
// whose output at the model's last layer is read, n_tok for none (unit_from).
typedef struct {
    uint32_t pos, n_tok, n_kv, from;
    fwd_rows r;
    magma_arg eids, ew, ed, sd;
} prompt_unit;

// Unit k's region at offset u_off of its block in the area, the first unit's at p_off in the
// prompt's regions.
static magma_arg unit_at(const magma_fwd *f, uint32_t k, uint64_t p_off, uint64_t u_off) {
    return k == 0 ? p_arg(f, p_off)
                  : (magma_arg){f->area, f->unit_base + f->group * (f->eids_len + f->ew_len) +
                                           (uint64_t)(k - 1) * f->unit_len + u_off};
}

// Unit k of the group, its n_tok tokens at pos: a micro-batch's rows (rows_batch), what it carries
// from layer to layer and its routes in its block.
static prompt_unit unit_make(const magma_fwd *f, uint32_t k, uint32_t pos, uint32_t n_tok) {
    const uint32_t last = pos + n_tok - 1;
    prompt_unit u = {.pos = pos,
                     .n_tok = n_tok,
                     // Row t sees positions 0 to pos + t; the blocks up to the last token's are read.
                     .n_kv = (last + KV_BLOCK_BATCH) / KV_BLOCK_BATCH * KV_BLOCK_BATCH,
                     .r = rows_batch(f, n_tok),
                     .eids = p_arg(f, f->p.eids),
                     .ew = p_arg(f, f->p.ew),
                     .ed = p_arg(f, f->p.ed),
                     .sd = unit_at(f, k, f->p.sd, f->u.sd)};
    if (f->group > 1) {  // the later units' mixers would overwrite the first one's routes in its regions
        u.eids = (magma_arg){f->area, f->unit_base + k * f->eids_len};
        u.ew = (magma_arg){f->area, f->unit_base + f->group * f->eids_len + k * f->ew_len};
    }
    if (k == 0) return u;
    u.ed = (magma_arg){f->area, f->unit_base - (uint64_t)(f->group - k) * f->ed_len};
    u.r.x = unit_at(f, k, 0, f->u.x);
    u.r.h = u.r.onorm = u.r.h2 = unit_at(f, k, 0, f->u.h);
    u.r.mix = u.r.ffn = unit_at(f, k, 0, f->u.mix);
    u.r.pemb = unit_at(f, k, 0, f->u.pemb);
    u.r.inj = unit_at(f, k, 0, f->u.inj);
    return u;
}

// The first row of a micro-batch of n_tok tokens whose output at the model's last layer is read,
// n_tok for none. The head reads the prompt's last token alone (end: this micro-batch holds it), and
// the decode needs of the others only the layer's cache; the rows are those of the attention's last
// chunk (prompt_attention), so the token's chunk and its launches stay the ones of the whole
// micro-batch, and the layer's experts are scored on that many tokens' routes (prompt_admit). Every
// row for the MTP draft, whose cells read them, and for kept router inputs.
static uint32_t unit_from(const magma_fwd *f, uint32_t n_tok, int end) {
    if (f->mtp_w || f->kept) return 0;
    const uint32_t n_chunk = (n_tok + MAGMA_FWD_ATTN_ROWS - 1) / MAGMA_FWD_ATTN_ROWS;
    return end ? n_tok - (n_tok + n_chunk - 1) / n_chunk : n_tok;
}

// Unit u's rows from row from on: what it carries between blocks from there, the scratch and the
// routes from their start.
static prompt_unit unit_tail(const magma_fwd *f, const prompt_unit *u, uint32_t from) {
    const magma_hparams *hp = &f->m->hp;
    const uint64_t row = (uint64_t)from * hp->n_embd * sizeof(float);
    prompt_unit t = *u;
    t.pos += from;
    t.n_tok = t.r.n = u->n_tok - from;
    t.from = 0;
    t.r.x = arg_at(u->r.x, (uint64_t)from * f->res_len * sizeof(float));
    t.r.h = t.r.onorm = t.r.h2 = arg_at(u->r.h, row);
    t.r.mix = t.r.ffn = arg_at(u->r.mix, row);
    if (f->q4) t.r.inj = arg_at(u->r.inj, (uint64_t)from * hp->hc * sizeof(float));
    return t;
}

// Whether a prompt of n_units micro-batches runs them in groups: qwen4exp's, with no MTP draft,
// whose cells follow a micro-batch's own rows (mtp_prompt), and a drafter capturing past the n-gram
// layer only, a later unit's captures summed in its pemb, dead by then.
static int group_fits(const magma_fwd *f, uint32_t n_units) {
    const int32_t ple_layer = f->m->hp.ple_layer;
    return f->q4 && f->unit_len && n_units > 1 && !f->mtp_w &&
           (!f->df || ple_layer < 0 || magma_dflash_first_layer(f->df) > (uint32_t)ple_layer);
}

static const int32_t *unit_ids(const prompt_unit *u) {
    return (const int32_t *)((const uint8_t *)magma_buf_ptr(u->eids.buf) + u->eids.offset);
}

// A MoE layer's experts for its group's micro-batches (prompt_admit): the slot table of the cached
// ones and those the guess holds in staging set guess (MAGMA_EXPERTS_STAGE_SETS for none), over
// n_slot slots; the n_miss still to read, first in f->rest.
typedef struct {
    magma_arg table;
    uint32_t n_slot, n_miss, guess;
} layer_experts;

// With staging slots, once the routes are encoded: they come back to the CPU, which admits the
// union of the experts the n_units micro-batches at u route to at layer il (magma_experts_admit) and
// leaves those it found no slot for in f->rest: first E's n_miss still to read, then the ones the
// layer's guess, read while the GPU ran the routes, already holds in a staging set. E's table and
// n_slot serve the cached experts and those: the set's table when it holds any, else the cache's
// own. f->seen keeps each expert's routes; those of a last layer that routed only the prompt's last
// rows (unit_from) are scaled to the group's tokens, the count the other layers' stand for.
static int prompt_admit(magma_fwd *f, magma_batch **b, uint32_t il, const prompt_unit *u, uint32_t n_units,
                        layer_experts *E, char *err, size_t err_len) {
    const uint32_t ne = f->m->hp.n_expert, nu = f->m->hp.n_expert_used;
    uint32_t guess_set = MAGMA_EXPERTS_STAGE_SETS, n_rest = 0, n_tok = 0;
    for (uint32_t k = 0; k < n_units; k++) n_tok += u[k].n_tok;
    if (prompt_sync(f, b, il, n_tok, &guess_set, err, err_len)) return -1;
    memset(f->seen, 0, ne * sizeof *f->seen);
    for (uint32_t k = 0; k < n_units; k++) {
        const int32_t *ids = unit_ids(&u[k]);
        for (uint32_t i = 0; i < u[k].n_tok * nu; i++) {
            if (ids[i] < 0 || (uint32_t)ids[i] >= ne) {
                magma_errf(err, err_len, "layer %u: a route to expert %d of %u", il, ids[i], ne);
                return -1;
            }
            f->seen[ids[i]]++;
        }
    }
    uint32_t n_uni = 0;
    for (uint32_t e = 0; e < ne; e++)
        if (f->seen[e]) f->uni[n_uni++] = (int32_t)e;
    const double r0 = now();
    const int n_admit = magma_experts_admit(f->x, il, f->uni, n_uni, f->rest, &n_rest, err, err_len);
    if (n_admit < 0) return -1;
    const double r = now() - r0;
    f->pt.read += r;
    f->pt.admit += r;
    f->pt.admitted += (uint32_t)n_admit;
    prompt_guess(f, il, n_rest, n_tok);
    E->n_miss = magma_experts_stage_join(f->x, il, guess_set, f->rest, n_rest);
    // With every slot lent to the staging the cached pass still serves the experts held at 3 bits.
    magma_arg three[MAGMA_B3_POOLS];
    if (!E->n_slot && magma_experts_b3(f->x, il, three)) E->n_slot = magma_experts_pool_slots(f->x, il);
    if (n_tok < f->take)
        for (uint32_t i = 0; i < n_uni; i++)
            f->seen[f->uni[i]] = (uint32_t)((uint64_t)f->seen[f->uni[i]] * f->take / n_tok);
    // Every layer of the last group takes, its routes scoring it even with no miss to take a slot.
    if (f->take && magma_experts_take(f->x, il, f->seen, f->rest, E->n_miss, err, err_len) < 0) return -1;
    if (E->n_miss < n_rest) {
        f->stage_busy = 1u << guess_set;
        E->guess = guess_set;
        E->table = magma_experts_stage_table(f->x, guess_set);
        E->n_slot = magma_experts_pool_slots(f->x, il);
    }
    return 0;
}

// Layer il's experts for the n_units micro-batches at u, admitted when the cache lacks some
// (prompt_admit); past one micro-batch the misses are read once for all (prompt_group_rounds).
static int prompt_experts_of(magma_fwd *f, magma_batch **b, uint32_t il, const prompt_unit *u, uint32_t n_units,
                             layer_experts *E, char *err, size_t err_len) {
    *E = (layer_experts){.table = magma_experts_table(f->x, il),
                         .n_slot = magma_experts_slots(f->x, il),
                         .guess = MAGMA_EXPERTS_STAGE_SETS};
    if (f->uni && prompt_admit(f, b, il, u, n_units, E, err, err_len)) return -1;
    if (n_units == 1) return 0;
    f->pt.group_layers++;
    if (E->n_miss > magma_experts_set_slots(f->x, il)) f->pt.group_rounds++;
    return 0;
}

// The n_rest experts of rest, a staging round at a time (stage_room): a set's worth, the two sets
// in turn, from a layer whose guess serves some of its experts out of one set; both sets' worth in
// a layer with no such guess, whose first round finds neither set read. Each round writes only its
// own experts' rows of eg, eu and ed (magma_k_matmul_id leaves the others unwritten), so after the
// last one every row of ed holds its expert's product. A round's reads run while the GPU computes
// what was encoded before it, committed at the round's start: the cached experts' products for
// the first round, the round before for the others, but after a round over both sets, which the
// next one waits for (prompt_stage). The products are those of u's tokens, into its ed.
static int prompt_stage_rounds(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *u, magma_arg in,
                               const int32_t *rest, uint32_t n_rest, char *err, size_t err_len) {
    const uint32_t n_stage = magma_experts_set_slots(f->x, il);
    for (uint32_t done = 0; done < n_rest;) {
        const uint32_t room = stage_room(f, il), k = n_rest - done < room ? n_rest - done : room;
        uint32_t set;
        if (done > 0) f->stage_short = 1;
        if (prompt_flush(f, b, err, err_len) || prompt_stage(f, b, il, rest + done, k, 0, &set, err, err_len)) return -1;
        f->stage_busy = k > n_stage ? STAGE_BOTH : 1u << set;
        done += k;
        if (prompt_routed(f, b, il, u->n_tok, in, p_arg(f, f->p.eu), &u->eids, magma_experts_stage_table(f->x, set),
                          magma_experts_pool_slots(f->x, il), u->ed, err, err_len))
            return -1;
    }
    return 0;
}

// The f16 copy of a micro-batch's MoE input in that the fused expert kernel reads (prompt_routed),
// into xr; turned for EXL3's experts. One micro-batch's xr is eu, which the unfused products overwrite.
static int moe_in_f16(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t n_tok, magma_arg in, magma_arg xr, char *err,
                      size_t err_len) {
    if (is_exl3(f, il)) {
        expert_src s = experts_of(f, il);
        s.n_slot = magma_experts_pool_slots(f->x, il);  // all of a layer's slots may be lent to its staging
        const magma_k_exl3 X = exl3_of(f, il, &s);
        return magma_k_exl3_in(b, &X, n_tok, 1, in, xr, err, err_len);
    }
    return prompt_fused(f, il) &&
                   magma_k_to_f16(b, n_tok * f->m->hp.n_embd, in, xr, err, err_len)
               ? -1
               : 0;
}

// A group's routed experts as one batch of rows: its n_tok tokens, their f16 inputs in xr and their
// products in y.
typedef struct {
    uint32_t n_tok;
    magma_arg xr, y;
} group_rows;

// Whether the n_units micro-batches at u take layer il's routed experts as one batch, *w its rows:
// their routes and their products lie end to end, every one but the last a whole micro-batch, and
// the kernels read an f16 input, half the room of an f32 one, and write an f16 gate and up product.
// So eg and eu hold the group's gate and up products and the first micro-batch's mix and res, which
// nothing reads between a MoE block's mixer and its combine, the group's inputs. An expert is then
// decoded once for the group's rows of a tile instead of once a micro-batch.
static int prompt_whole(const magma_fwd *f, uint32_t il, const prompt_unit *u, uint32_t n_units, group_rows *w) {
    _Static_assert(MAGMA_FWD_GROUP * sizeof(_Float16) <= 2 * sizeof(float), "two f32 regions hold a group's f16 rows");
    const uint64_t nu = f->m->hp.n_expert_used, ids = MAGMA_FWD_UBATCH * nu * sizeof(int32_t),
                   eds = MAGMA_FWD_UBATCH * nu * f->m->hp.n_embd * sizeof(float);
    if (n_units < 2 || !(is_exl3(f, il) || prompt_fused(f, il))) return 0;
    *w = (group_rows){.xr = p_arg(f, f->p.mix), .y = u[0].ed};
    for (uint32_t k = 0; k < n_units; k++) {
        if ((k + 1 < n_units && u[k].n_tok != MAGMA_FWD_UBATCH) || u[k].eids.buf != u[0].eids.buf ||
            u[k].eids.offset != u[0].eids.offset + k * ids || u[k].ed.buf != u[0].ed.buf ||
            u[k].ed.offset != u[0].ed.offset + k * eds)
            return 0;
        w->n_tok += u[k].n_tok;
    }
    return 1;
}

// Layer il's n_rest experts of rest for the n_units micro-batches at u, each micro-batch's input
// its rows' h (Splash 4e1b206's order): a set's worth a round, the two sets in turn,
// every micro-batch's products of a round's set, into its own ed, before the next round, so each
// expert is read once for the group and each round's reads run while the GPU computes the round
// before's products, or for the first the group's cached passes (prompt_stage's wait). A row of
// ed is written by the one pass that holds its expert, as one micro-batch's rounds write it, so
// the products keep their bits. w: the group's rows as one batch, grouped by expert (moe_group_cached),
// NULL for a micro-batch at a time.
static int prompt_group_rounds(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *u, uint32_t n_units,
                               const group_rows *w, const int32_t *rest, uint32_t n_rest, char *err, size_t err_len) {
    const magma_arg eu = p_arg(f, f->p.eu);
    const uint32_t n_stage = magma_experts_set_slots(f->x, il);
    // Guard: with no lent slots no round would advance.
    if (n_stage == 0) {
        magma_errf(err, err_len, "layer %u: %u experts to stage with no staging slots", il, n_rest);
        return -1;
    }
    for (uint32_t done = 0; done < n_rest;) {
        const uint32_t k = n_rest - done < n_stage ? n_rest - done : n_stage;
        uint32_t set;
        if (done > 0) f->stage_short = 1;
        if (prompt_flush(f, b, err, err_len) || prompt_stage(f, b, il, rest + done, k, 0, &set, err, err_len)) return -1;
        f->stage_busy = 1u << set;
        done += k;
        const magma_arg table = magma_experts_stage_table(f->x, set);
        const uint32_t n_slot = magma_experts_pool_slots(f->x, il);
        if (w) {
            if (prompt_routed(f, b, il, w->n_tok, u[0].r.h, w->xr, NULL, table, n_slot, w->y, err, err_len)) return -1;
            continue;
        }
        for (uint32_t j = 0; j < n_units; j++)
            if (moe_in_f16(f, b, il, u[j].n_tok, u[j].r.h, eu, err, err_len) ||
                prompt_routed(f, b, il, u[j].n_tok, u[j].r.h, eu, &u[j].eids, table, n_slot, u[j].ed, err, err_len))
                return -1;
    }
    return 0;
}

// The shared expert's gate and up products of in, into sg and su: one concurrent group.
static int shared_gate_up(magma_batch *b, const magma_layer *L, const ffn_layer *F, uint32_t n_tok, magma_arg in,
                          magma_arg sg, magma_arg su, char *err, size_t err_len) {
    magma_batch_concurrent(b, 1);
    const int rc = matmul(b, L->shexp[MAGMA_PROJ_GATE], F->shexp[MAGMA_PROJ_GATE], n_tok, in, sg, err, err_len) ||
                   matmul(b, L->shexp[MAGMA_PROJ_UP], F->shexp[MAGMA_PROJ_UP], n_tok, in, su, err, err_len);
    magma_batch_concurrent(b, 0);
    return rc;
}

// The rows of u's MoE input in that magma_fwd_keep_prompt_inputs asks for, into f->kept.
static int prompt_keep(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *u, magma_arg in, char *err,
                       size_t err_len) {
    const uint32_t n = f->m->hp.n_embd, at = u->pos - f->kept_from, every = f->kept_every;
    for (uint32_t t = (every - at % every) % every; t < u->n_tok; t += every) {
        const uint64_t row = (uint64_t)il * f->kept_rows + (at + t) / every;
        if (magma_k_to_f16(b, n, arg_at(in, (uint64_t)t * n * sizeof(float)),
                           (magma_arg){f->kept, row * n * sizeof(_Float16)}, err, err_len))
            return -1;
    }
    return 0;
}

// u's routes at layer il into f->kept_ids.
static int prompt_keep_routes(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *u, char *err,
                              size_t err_len) {
    const uint32_t nu = f->m->hp.n_expert_used;
    const uint64_t at = (uint64_t)il * f->kept_rows * f->kept_every + (u->pos - f->kept_from);
    return magma_k_copy_rows(b, nu, u->n_tok, u->eids, nu, (magma_arg){f->kept_ids, at * nu * sizeof(int32_t)}, nu, err,
                             err_len);
}

// The MoE block's routes of u's tokens, from its normed input in into u's eids and ew.
static int prompt_route(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *u, magma_arg in, char *err,
                        size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const magma_arg logits = p_arg(f, f->p.logits);
    return (f->kept && prompt_keep(f, b, il, u, in, err, err_len)) ||
                   router_matmul(f, b, il, u->n_tok, in, logits, err, err_len) ||
                   magma_k_route(b, hp->n_expert, hp->n_expert_used, hp->n_expert_norm, u->n_tok, logits, u->eids, u->ew,
                               err, err_len) ||
                   (f->kept_ids && prompt_keep_routes(f, b, il, u, err, err_len))
               ? -1
               : 0;
}

// The shared expert's product of micro-batch v's MoE input in, into its sd.
static int moe_shared(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *v, magma_arg in, char *err,
                      size_t err_len) {
    const magma_layer *L = &f->m->layers[il];
    const ffn_layer *F = &f->ff[il];
    const magma_arg sg = p_arg(f, f->p.sg), su = p_arg(f, f->p.su);
    return shared_gate_up(b, L, F, v->n_tok, in, sg, su, err, err_len) ||
                   magma_k_swiglu(b, v->n_tok * f->m->hp.n_ff_shexp, sg, su, sg, err, err_len) ||
                   matmul(b, L->shexp[MAGMA_PROJ_DOWN], F->shexp[MAGMA_PROJ_DOWN], v->n_tok, sg, v->sd, err, err_len)
               ? -1
               : 0;
}

// Micro-batch v's MoE block at layer il up to the experts still to read, whose experts E holds
// (prompt_experts_of), in [n_tok][n_embd]: the cached experts' products, with the ones the layer's
// guess holds in a staging set, through one slot table, into v's ed, then the shared expert's into
// its sd.
static int moe_cached(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *v, magma_arg in,
                      const layer_experts *E, char *err, size_t err_len) {
    const magma_arg eu = p_arg(f, f->p.eu);
    // A class that lent all its slots to the staging sets caches no expert, so with no guessed one
    // in a set n_slot stays 0: the staging rounds write every row and the cached pass has none.
    return moe_in_f16(f, b, il, v->n_tok, in, eu, err, err_len) ||
                   (E->n_slot && prompt_routed(f, b, il, v->n_tok, in, eu, &v->eids, E->table, E->n_slot, v->ed, err,
                                               err_len)) ||
                   moe_shared(f, b, il, v, in, err, err_len)
               ? -1
               : 0;
}

// moe_cached for the n_units micro-batches at u as one batch w (prompt_whole), their grouping by
// expert left for the staging rounds.
static int moe_group_cached(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *u, uint32_t n_units,
                            const group_rows *w, const layer_experts *E, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint64_t row = (uint64_t)MAGMA_FWD_UBATCH * hp->n_embd * sizeof(_Float16);
    for (uint32_t k = 0; k < n_units; k++)
        if (moe_in_f16(f, b, il, u[k].n_tok, u[k].r.h, arg_at(w->xr, k * row), err, err_len)) return -1;
    if (magma_k_matmul_id_map(b, w->n_tok, hp->n_expert_used, hp->n_expert, u[0].eids, p_arg(f, f->p.mm_id), err,
                              err_len) ||
        (E->n_slot && prompt_routed(f, b, il, w->n_tok, u[0].r.h, w->xr, NULL, E->table, E->n_slot, w->y, err, err_len)))
        return -1;
    for (uint32_t k = 0; k < n_units; k++)
        if (moe_shared(f, b, il, &u[k], u[k].r.h, err, err_len)) return -1;
    return 0;
}

// Micro-batch v's MoE output out from its products (moe_cached and the staging rounds) and its
// input in.
static int moe_combine(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *v, magma_arg in, magma_arg out,
                       char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    return magma_k_moe_combine(b, hp->n_embd, hp->n_expert_used, v->n_tok, v->ed, v->ew, v->sd,
                               f->ff[il].shexp_gate_inp, in, out, err, err_len)
               ? -1
               : 0;
}

// As magma_fwd_moe for micro-batch u alone, whose layer il experts E holds (prompt_experts_of), in
// and out [n_tok][n_embd]: its cached pass, the experts still to read in rounds of its own, then
// the combine.
static int prompt_moe(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *u, magma_arg in, magma_arg out,
                      const layer_experts *E, char *err, size_t err_len) {
    return moe_cached(f, b, il, u, in, E, err, err_len) ||
                   (E->n_miss && prompt_stage_rounds(f, b, il, u, in, f->rest, E->n_miss, err, err_len)) ||
                   moe_combine(f, b, il, u, in, out, err, err_len)
               ? -1
               : 0;
}

// As magma_fwd_layer's qwen4exp layer for each of the n_units micro-batches at u, their hc streams in
// their x (unit_make): the n-gram block on its layer, their n-gram embeddings in pemb (ple_decode),
// then the mixer and the MoE block each between a hyper-connection mixer and a combine, whose
// injections in inj sit out of the regions the block between uses. The micro-batches take the mixer
// block and their routes in order, a DeltaNet layer's states passing from one to the next and an
// attention layer's later ones reading the cache the earlier ones wrote; the layer's experts are
// then admitted once for all (prompt_experts_of) and each one's MoE block follows. *b_io may be
// ended and replaced (prompt_sync). A combine is left to the norm of the mixer after it (hc_mix's
// pending): the mixer block's to the MoE block's mixer, the MoE block's to the next layer's first
// mixer when q4_takes_combine; the streams in x are whole only when a layer's last combine is its
// own. At the model's last layer a unit's rows before its from stop at the layer's states.
static int prompt_layer_q4(magma_fwd *f, magma_batch **b_io, uint32_t il, const prompt_unit *u, uint32_t n_units,
                           char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const magma_layer *L = &f->m->layers[il];
    const hc_layer *C = &f->hc[il];
    const int leaves = il + 1 < hp->n_layer && q4_takes_combine(f, il + 1);
    magma_fwd_seg kind;
    switch (L->kind) {
    case MAGMA_LAYER_DELTANET:
        kind = MAGMA_SEG_DELTANET;
        break;
    case MAGMA_LAYER_ATTENTION:
        kind = MAGMA_SEG_ATTENTION;
        break;
    default:
        magma_errf(err, err_len, "layer %u: unknown kind %d", il, (int)L->kind);
        return -1;
    }
    prompt_unit tail[MAGMA_FWD_GROUP];  // the units past the mixer
    uint32_t n_tail = 0;
    for (uint32_t k = 0; k < n_units; k++) {
        const prompt_unit *v = &u[k];
        const fwd_rows *r = &v->r;
        const uint32_t from = il + 1 == hp->n_layer ? v->from : 0;
        magma_batch *b = *b_io;
        if (((int32_t)il == hp->ple_layer && ple(f, b, il, r, 0, r->x, err, err_len)) ||
            hc_mix(f, b, r, q4_takes_combine(f, il) ? &r->mix : NULL, C->attn_norm, L->hc_attn_down, C->attn_down,
                   L->hc_attn_up, C->attn_up, r->x, r->h, err, err_len) ||
            (f->df &&
             magma_dflash_capture(f->df, b, il, r->h, v->pos, v->n_tok, 1, k, k ? &r->pemb : NULL, err, err_len)) ||
            (kind == MAGMA_SEG_DELTANET
                 ? prompt_deltanet(f, b, il, v->n_tok, r->h, r->mix, err, err_len)
                 : prompt_attention(f, b, il, v->pos, v->n_tok, from, v->n_kv, r->h, r->mix, err, err_len)) ||
            segment(f, b, kind, 1, err, err_len))
            return -1;
        if (from == v->n_tok) continue;
        const prompt_unit *t = &tail[n_tail];
        tail[n_tail++] = unit_tail(f, v, from);
        if (hc_mix(f, b, &t->r, &t->r.mix, C->ffn_norm, L->hc_ffn_down, C->ffn_down, L->hc_ffn_up, C->ffn_up, t->r.x,
                   t->r.h, err, err_len) ||
            prompt_route(f, b, il, t, t->r.h, err, err_len))
            return -1;
    }
    if (n_tail == 0) return 0;
    u = tail;
    n_units = n_tail;
    layer_experts E;
    if (prompt_experts_of(f, b_io, il, u, n_units, &E, err, err_len)) return -1;
    if (n_units == 1)
        return prompt_moe(f, *b_io, il, u, u->r.h, u->r.mix, &E, err, err_len) ||
                       (!leaves && hc_combine(f, *b_io, &u->r, u->r.mix, u->r.x, err, err_len)) ||
                       segment(f, *b_io, MAGMA_SEG_MOE, 1, err, err_len)
                   ? -1
                   : 0;
    // A group's cached passes, then the experts still to read once for all, then the combines.
    group_rows w;
    const int whole = prompt_whole(f, il, u, n_units, &w);
    if (whole) {
        if (moe_group_cached(f, *b_io, il, u, n_units, &w, &E, err, err_len)) return -1;
    } else {
        for (uint32_t k = 0; k < n_units; k++)
            if (moe_cached(f, *b_io, il, &u[k], u[k].r.h, &E, err, err_len)) return -1;
    }
    if (E.n_miss &&
        prompt_group_rounds(f, *b_io, il, u, n_units, whole ? &w : NULL, f->rest, E.n_miss, err, err_len))
        return -1;
    for (uint32_t k = 0; k < n_units; k++) {
        const fwd_rows *r = &u[k].r;
        if (moe_combine(f, *b_io, il, &u[k], r->h, r->mix, err, err_len) ||
            (!leaves && hc_combine(f, *b_io, r, r->mix, r->x, err, err_len)) ||
            segment(f, *b_io, MAGMA_SEG_MOE, 1, err, err_len))
            return -1;
    }
    return 0;
}

// As magma_fwd_layer for the n_units micro-batches at u, without the predictor: qwen4exp's
// (prompt_layer_q4), or one micro-batch on the stream in pscratch's x. *b may be ended and replaced
// (prompt_sync).
static int prompt_layer(magma_fwd *f, magma_batch **b_io, uint32_t il, const prompt_unit *u, uint32_t n_units,
                        char *err, size_t err_len) {
    if (f->q4) return prompt_layer_q4(f, b_io, il, u, n_units, err, err_len);
    // Guard: the other models' layers carry one micro-batch's rows, pscratch's (group_fits).
    if (n_units != 1) {
        magma_errf(err, err_len, "layer %u: %u micro-batches in a group of a model without groups", il, n_units);
        return -1;
    }
    magma_batch *b = *b_io;
    const magma_hparams *hp = &f->m->hp;
    const ffn_layer *F = &f->ff[il];
    const uint32_t n = hp->n_embd, n_tok = u->n_tok, from = il + 1 == hp->n_layer ? u->from : 0;
    const float eps = (float)hp->rms_eps;
    const magma_arg x = p_arg(f, f->p.x), h = p_arg(f, f->p.h), mix = p_arg(f, f->p.mix), res = p_arg(f, f->p.res);
    if (magma_k_rms_norm(b, n, n_tok, eps, x, F->attn_norm, h, err, err_len)) return -1;
    int rc;
    magma_fwd_seg kind;
    switch (f->m->layers[il].kind) {
    case MAGMA_LAYER_DELTANET:
        rc = prompt_deltanet(f, b, il, n_tok, h, mix, err, err_len);
        kind = MAGMA_SEG_DELTANET;
        break;
    case MAGMA_LAYER_ATTENTION:
        rc = prompt_attention(f, b, il, u->pos, n_tok, from, u->n_kv, h, mix, err, err_len);
        kind = MAGMA_SEG_ATTENTION;
        break;
    default:
        magma_errf(err, err_len, "layer %u: unknown kind %d", il, (int)f->m->layers[il].kind);
        return -1;
    }
    if (rc) return -1;
    if (from == n_tok) return segment(f, b, kind, 1, err, err_len);
    // The rows the rest of the layer computes; the MoE block reads its normed input from h and
    // writes into mix, both free by then.
    const prompt_unit t = unit_tail(f, u, from);
    const magma_arg res_t = arg_at(res, (uint64_t)from * n * sizeof(float));
    layer_experts E;
    return magma_k_add(b, t.n_tok * n, t.r.x, t.r.mix, res_t, err, err_len) || segment(f, b, kind, 1, err, err_len) ||
                   magma_k_rms_norm(b, n, t.n_tok, eps, res_t, F->post_norm, t.r.h, err, err_len) ||
                   prompt_route(f, b, il, &t, t.r.h, err, err_len) ||
                   prompt_experts_of(f, b_io, il, &t, 1, &E, err, err_len) ||
                   prompt_moe(f, *b_io, il, &t, t.r.h, t.r.mix, &E, err, err_len) ||
                   magma_k_add(*b_io, t.n_tok * n, res_t, t.r.mix, t.r.x, err, err_len) ||
                   segment(f, *b_io, MAGMA_SEG_MOE, 1, err, err_len)
               ? -1
               : 0;
}

// A prompt's host rows: the embedding rows, decoded from the mapping into a group's units as it
// starts (embed_rows), and qwen4exp's n-gram rows, from ple_raw (fetch_ple) into the units' pemb at
// the n-gram layer (prompt_host_rows), whose wait the GPU's layers before it cover; a step reads its
// n-gram rows on its own (encode). They come from the SSD unless the file cache holds the token row
// (another process, or a longer prompt, evicts it), and fetched in order took 0.52 s per 512 tokens
// with the GPU idle, so magma_fwd_prompt fetches them on threads (ahead_touch).
static void ple_decode_token(void *ctx, size_t t) {
    host_job *J = ctx;
    const magma_model *m = J->f->m;
    const uint32_t nh = m->hp.ple_n_heads, hd = m->hp.ple_head_dim;
    const uint64_t len = magma_tensor_row_bytes(m->ple_embd);
    char err[sizeof J->err];
    for (uint32_t h = 0; h < nh; h++)
        if (decode_bytes(m->ple_embd, J->f->ple_raw + ((J->first + t) * (size_t)nh + h) * len,
                         J->dst + t * m->hp.n_embd + (size_t)h * hd, err, sizeof err))
            return host_failed(J, err);
}

// The n-gram rows of n_tok tokens, ple_raw's from token first's on, into pemb, n_embd floats a token.
static int ple_decode(const magma_fwd *f, uint32_t n_tok, uint32_t first, float *pemb, char *err, size_t err_len) {
    host_job J = {.f = f, .first = first, .dst = pemb};
    return host_rows(&J, n_tok, ple_decode_token, err, err_len);
}

// The n-gram history advances token by token as ple's, so the rows' indices come first, in order,
// into prep_rows.
static void ahead_rows(magma_fwd *f, const uint32_t *tokens, uint32_t n_tok) {
    const magma_hparams *hp = &f->m->hp;
    if (hp->ple_layer < 0) return;
    const uint32_t nh = hp->ple_n_heads;
    for (uint32_t t = 0; t < n_tok; t++) {
        // Several sequences' tokens (magma_fwd_seqs_step): each one's history its own sequence's.
        int32_t *prev = f->multi ? seq_prev(f, f->multi->seqs[t]) : f->prev;
        magma_ple_rows(hp, tokens[t], prev, f->prep_rows + (size_t)t * nh);
        ngram_push(hp, prev, tokens[t]);
    }
}

// One read of each page under a token row: it faults the page in, so that the row's decoding does
// not wait for the SSD.
static void touch_row(const magma_model *m, const magma_tensor *t, uint64_t row) {
    const uint64_t len = magma_tensor_row_bytes(t);
    const uintptr_t a = (uintptr_t)(magma_tensor_data(m, t) + row * len), page = vm_page_size;
    for (uintptr_t p = a; p < a + len; p = (p | (page - 1)) + 1) (void)*(const volatile uint8_t *)p;
}

// Token t's n-gram rows ready for ple_decode, read into ple_raw in prep_rows's order; the first
// failure into ahead_err.
static void fetch_ple(magma_fwd *f, uint32_t t) {
    const magma_model *m = f->m;
    const uint32_t nh = m->hp.ple_n_heads;
    const uint64_t len = magma_tensor_row_bytes(m->ple_embd);
    char err[sizeof f->ahead_err];
    for (uint32_t h = 0; h < nh; h++)  // rows below the table's count: the loader's check
        if (read_ple_row(m, f->prep_rows[t * nh + h], f->ple_raw + ((size_t)t * nh + h) * len, err, sizeof err)) {
            if (!atomic_exchange(&f->ahead_failed, 1)) memcpy(f->ahead_err, err, sizeof err);
            return;
        }
}

// A token's n-gram rows are direct reads that each wait on the SSD (read_ple_row), so a fetch keeps
// more of them in flight than the cores run (dispatch_apply's width): FETCH_THREADS threads at the
// fetch's QoS and the one it runs on take its rows in turn: the token rows' pages faulted in first,
// as the group's start decodes them, then the n-gram rows, which its n-gram layer waits for.
#define FETCH_THREADS 64

static void *fetch_worker(void *ctx) {
    magma_fwd *f = ctx;
    const uint32_t n = f->fetch_n, n_item = f->m->hp.ple_layer >= 0 ? 2 * n : n;
    for (uint32_t i; (i = atomic_fetch_add(&f->fetch_next, 1)) < n_item;)
        if (i < n)
            touch_row(f->m, f->m->tok_embd, f->fetch_tokens[i]);
        else
            fetch_ple(f, i - n);
    return NULL;
}

static void fetch_tokens(void *ctx) {
    magma_fwd *f = ctx;
    atomic_store(&f->fetch_next, 0);
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_set_qos_class_np(&a, f->fetch_qos, 0);
    pthread_t th[FETCH_THREADS];
    uint32_t n_th = 0;
    while (n_th < FETCH_THREADS && n_th < f->fetch_n && pthread_create(&th[n_th], &a, fetch_worker, f) == 0) n_th++;
    pthread_attr_destroy(&a);
    fetch_worker(f);  // this thread's share, the whole fetch when no thread started
    for (uint32_t i = 0; i < n_th; i++) pthread_join(th[i], NULL);
}

// The n_tok tokens at tokens set for fetch_tokens, their n-gram rows' indices now.
static void fetch_set(magma_fwd *f, const uint32_t *tokens, uint32_t n_tok) {
    ahead_rows(f, tokens, n_tok);
    f->fetch_tokens = tokens;
    f->fetch_n = n_tok;
    atomic_store(&f->ahead_failed, 0);
}

// The rows of the n_tok tokens at tokens fetched on ahead_group at QoS qos (fetch_tokens), fetched
// in order a token's faults and reads would wait one after another; the caller waits for it
// (fetch_wait, magma_fwd_prompt) before prep_rows or ple_raw changes or tokens goes away. A fetch
// the GPU may wait for takes QOS_CLASS_USER_INITIATED; one under a group's GPU work utility, whose
// I/O yields to the expert reads'.
static void ahead_touch(magma_fwd *f, const uint32_t *tokens, uint32_t n_tok, qos_class_t qos) {
    fetch_set(f, tokens, n_tok);
    f->fetch_qos = qos;
    dispatch_group_async_f(f->ahead_group, dispatch_get_global_queue(qos, 0), f, fetch_tokens);
}

// The fetch on ahead_group ended, or its failure.
static int fetch_wait(magma_fwd *f, char *err, size_t err_len) {
    dispatch_group_wait(f->ahead_group, DISPATCH_TIME_FOREVER);
    if (!atomic_load(&f->ahead_failed)) return 0;
    magma_errf(err, err_len, "%s", f->ahead_err);
    return -1;
}

// The host rows' turn before layer il of a group of n_units micro-batches at u: qwen4exp's n-gram
// layer, whose rows go into the units' pemb before it is encoded (prompt_layer_q4's ple), layer 0
// without one. The open command buffer committed, so the GPU runs the layers before while the host
// waits for the group's fetch (ahead_touch), the n-gram rows decoded (ple_decode); then the next
// group's fetch, n_next tokens at next, begun under the rest of this group's GPU work, ple_raw and
// prep_rows free again. No command buffer reads pemb before the n-gram layer, so the writes need not
// wait for the GPU.
static int prompt_host_rows(magma_fwd *f, magma_batch *b, uint32_t il, const prompt_unit *u, uint32_t n_units,
                            const uint32_t *next, uint32_t n_next, char *err, size_t err_len) {
    // Profiling closes each segment as it ends (segment), and before layer 0 nothing is encoded.
    if (!f->profile && il > 0 && magma_batch_flush(b, err, err_len)) return -1;
    const double w0 = now();
    if (fetch_wait(f, err, err_len)) return -1;
    f->pt.ahead += now() - w0;
    if (f->m->hp.ple_layer >= 0)
        for (uint32_t k = 0; k < n_units; k++)
            if (ple_decode(f, u[k].n_tok, u[k].pos - u->pos, arg_host(u[k].r.pemb), err, err_len)) return -1;
    if (n_next) ahead_touch(f, next, n_next, QOS_CLASS_UTILITY);
    return 0;
}

// A group of n_units micro-batches at u, tokens theirs from the first, their embedding rows in the
// units' x (prompt_run): every layer, and with head the last token's output norm, logits and greedy
// pick into io. The fetch of the next group's n_next tokens at next begins in prompt_host_rows. The
// ids and the masks are written now, so the batch must end before another is encoded. With staging
// slots *b_io is ended and replaced at each MoE layer (prompt_sync), NULL after a failed one.
static int mtp_prompt(magma_fwd *f, magma_batch *b, uint32_t n_tok, uint32_t pos, char *err, size_t err_len);

static int encode_prompt(magma_fwd *f, magma_batch **b_io, const uint32_t *tokens, const prompt_unit *u,
                         uint32_t n_units, const uint32_t *next, uint32_t n_next, int head, char *err,
                         size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const prompt_unit *end = &u[n_units - 1];
    const uint32_t pos = u->pos, n_tok = end->pos + end->n_tok - pos;
    int32_t *ids = (int32_t *)((uint8_t *)magma_buf_ptr(f->pcur) + f->p.ids);
    const double t0 = now();
    f->n_seg = 0;
    // The first unit's ids, the MTP draft's cells'.
    for (uint32_t t = 0; t < u->n_tok; t++) ids[t] = (int32_t)tokens[t];
    _Float16 *mask = magma_buf_ptr(f->mask);
    for (uint32_t t = 0; t < n_tok; t++) mask[pos + t] = 0;  // visible to the tokens that follow, as magma_fwd_attention does
    const double t1 = now();
    f->pt.prep += t1 - t0;
    const uint32_t ple_at = hp->ple_layer > 0 ? (uint32_t)hp->ple_layer : 0;
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        if ((il == ple_at && prompt_host_rows(f, *b_io, il, u, n_units, next, n_next, err, err_len)) ||
            prompt_layer(f, b_io, il, u, n_units, err, err_len))
            return -1;
        const int split_here = !f->profile && f->split && (il + 1) % f->split == 0 && il + 1 < hp->n_layer;
        if (split_here && magma_batch_flush(*b_io, err, err_len)) return -1;
    }
    f->step_n = 0;
    if (f->mtp_w && mtp_prompt(f, *b_io, u->n_tok, pos, err, err_len)) return -1;  // one unit (group_fits)
    f->pt.encode += now() - t1;  // the head's encoding left out, one token's
    if (!head) return 0;
    magma_batch *b = *b_io;
    const magma_arg x_last = arg_at(end->r.x, (uint64_t)(end->n_tok - 1) * f->res_len * sizeof(float)),
                  normed = {f->io, f->io_normed}, logits = {f->io, f->io_logits}, part = {f->io, f->io_part},
                  best = {f->io, f->io_best};
    // qwen4exp: the head mixer is the token's, on the last token's streams.
    const fwd_rows one = rows_one(f);
    const int norm = f->q4 ? hc_mix(f, b, &one, NULL, f->output_hc_norm, f->m->output_hc_down, f->output_hc_down,
                                    f->m->output_hc_up, f->output_hc_up, x_last, normed, err, err_len)
                           : magma_k_rms_norm(b, hp->n_embd, 1, (float)hp->rms_eps, x_last, f->output_norm, normed,
                                            err, err_len);
    return norm || head_logits(f, b, 1, normed, logits, part, 0, best, err, err_len) ||
                   segment(f, b, MAGMA_SEG_HEAD, 0, err, err_len)
               ? -1
               : 0;
}

static int prompt_run(magma_fwd *f, const uint32_t *tokens, uint32_t n, uint32_t pos, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    if (n == 0 || pos != f->n_pos || n > f->n_ctx - pos) {
        magma_errf(err, err_len, "a prompt of %u tokens at position %u, the next %u, the context %u tokens", n, pos,
                 f->n_pos, f->n_ctx);
        return -1;
    }
    if (kv_room(f, (uint64_t)pos + n, err, err_len) != 0) return -1;
    for (uint32_t t = 0; t < n; t++)
        if (tokens[t] >= hp->n_vocab) {
            magma_errf(err, err_len, "token %u of a vocabulary of %u", tokens[t], hp->n_vocab);
            return -1;
        }
    // prompt_deltanet's launches read the window and state with no rows pending.
    if (settle(f, err, err_len)) return -1;
    // The MTP draft's cache follows the prompt from the state before pos, in row 0 of mtp_rows,
    // once the cells a kept step left are written (magma_fwd_mtp_sync).
    if (f->mtp_w && (f->profile || magma_fwd_mtp_sync(f, err, err_len))) {
        if (f->profile) magma_errf(err, err_len, "the MTP draft's cache is not filled while profiling");
        return -1;
    }
    // The gathered products read the expert cache's pools; the router inputs are kept per token.
    if (!f->x || f->router_inputs) {
        magma_errf(err, err_len, "a batched prompt needs the expert cache, without %s",
                 !f->x ? "the experts mapped from the file" : "router inputs");
        return -1;
    }
    if (f->kept) {
        if ((n - 1) / f->kept_every >= f->kept_rows) {
            magma_errf(err, err_len, "a prompt of %u tokens, more than the %u router inputs kept of one in %u", n,
                     f->kept_rows, f->kept_every);
            return -1;
        }
        f->kept_from = pos;
    }
    // A guess describes the micro-batch before in the same prompt: decode steps since then replaced
    // cached experts.
    if (f->n_guess) memset(f->n_guess, 0, hp->n_layer * sizeof *f->n_guess);
    f->stage_short = 0;
    int stopped = 0;
    const double a0 = now();
    // The area first: a resize is refused once the staging slots are lent. It holds the prompt's
    // regions unless the forward does, then a group's units if the cache
    // can lend them too; a prompt that runs a micro-batch at a time needs only the regions.
    const uint32_t n_units = (n + MAGMA_FWD_UBATCH - 1) / MAGMA_FWD_UBATCH;
    const uint64_t own = f->p_held ? 0 : f->p_prompt_len;
    uint32_t g = group_fits(f, n_units) ? (n_units < MAGMA_FWD_GROUP ? n_units : MAGMA_FWD_GROUP) : 1;
    f->group = 1;
    f->unit_base = own;
    for (;; g = 1) {
        const uint64_t eds = (uint64_t)(g - 1) * f->ed_len,
                       bytes = own + (g > 1 ? eds + g * (f->eids_len + f->ew_len) + (uint64_t)(g - 1) * f->unit_len : 0);
        if (bytes == 0) break;
        const int rc = magma_experts_lend_area(f->x, bytes, &f->area, err, err_len);
        if (rc < 0) {
            magma_fwd_reset(f);
            return -1;
        }
        if (rc) {
            f->group = g;
            f->unit_base = own + eds;
            break;
        }
        // Guard: the cache keeps room for the regions (magma_experts_keep_area), so none is a bug.
        if (g == 1) {
            magma_errf(err, err_len, "the expert cache lent no area for the prompt's %.2f GB of scratch", own / 1e9);
            magma_fwd_reset(f);
            return -1;
        }
    }
    if (own) {
        f->pcur = f->area;
        f->p = f->p_prompt;
    }
    const uint32_t per = f->group * MAGMA_FWD_UBATCH;  // a group's tokens at most
    // The first group's rows fetched while the cache moves experts to lend its slots and the GPU
    // runs the layers before the n-gram one (prompt_host_rows).
    ahead_touch(f, tokens, n < per ? n : per, QOS_CLASS_USER_INITIATED);
    // The staging sets are the cache's slots, lent for the prompt; no batch runs
    // yet. A group's layers read their missing experts once for all its micro-batches when a round
    // holds them (prompt_experts_of), so the sets take their larger size from the start.
    int lent = f->group > 1;
    // A failure leaves the fetch in flight: magma_fwd_prompt waits for it.
    if (magma_experts_lend(f->x, lent, err, err_len)) {
        magma_fwd_reset(f);
        return -1;
    }
    f->pt.prep += now() - a0;
    f->pt_end = 0;
    for (uint32_t done = 0; done < n;) {
        const uint32_t n_here = n - done < per ? n - done : per,
                       n_u = (n_here + MAGMA_FWD_UBATCH - 1) / MAGMA_FWD_UBATCH;
        prompt_unit units[MAGMA_FWD_GROUP];
        const double p0 = now();
        for (uint32_t k = 0; k < n_u; k++) {
            const uint32_t at = k * MAGMA_FWD_UBATCH, n_tok = n_here - at < MAGMA_FWD_UBATCH ? n_here - at : MAGMA_FWD_UBATCH;
            units[k] = unit_make(f, k, pos + done + at, n_tok);
            units[k].from = unit_from(f, n_tok, done + at + n_tok == n);
            if (embed_rows(f, tokens + done + at, n_tok, f->res_len / hp->n_embd, arg_host(units[k].r.x), err, err_len)) {
                magma_fwd_reset(f);
                return -1;
            }
        }
        f->pt.prep += now() - p0;
        char end_err[512];
        f->pt_start = 1;
        magma_batch *b = magma_batch_begin(f->gpu);
        if (!b) {
            magma_errf(err, err_len, "out of memory");
            magma_fwd_reset(f);
            return -1;
        }
        f->stage_busy = 0;  // the batch before has ended
        // The next group's rows, fetched from this one's n-gram layer on (prompt_host_rows).
        const uint32_t next = done + n_here, n_next = n - next < per ? n - next : per;
        // The n-gram history as this group leaves it, for a stop: the read-ahead advances it
        // through the next one's tokens.
        int32_t prev_here[MAGMA_PLE_MAX_NGRAM];
        memcpy(prev_here, f->prev, sizeof f->prev);
        f->take = next == n ? n_here : 0;
        const int rc = encode_prompt(f, &b, tokens + done, units, n_u, tokens + next, n_next, next == n,
                                     err, err_len);
        f->take = 0;
        // Ending frees the batch even after a failure; a failed prompt_sync left none.
        const int rc_end = b ? prompt_end(f, b, end_err, sizeof end_err) : 0;
        if (rc || rc_end) {
            if (!rc) magma_errf(err, err_len, "%s", end_err);
            magma_fwd_reset(f);
            return -1;
        }
        done = next;
        f->n_pos = pos + done;
        f->prompt_last = units[n_u - 1].n_tok;
        if (f->mtp_w) {  // the batch's last state becomes the next batch's row 0; one unit (group_fits)
            const uint32_t n_tok = units[0].n_tok;
            uint8_t *io = magma_buf_ptr(f->mtp_io);
            const size_t row = (size_t)hp->n_embd * sizeof(float);
            const uint8_t *last = f->q4 ? (const uint8_t *)magma_buf_ptr(f->pcur) + step_h(f, n_tok - 1)
                                        : io + f->mtp_rows + (size_t)n_tok * row;
            memcpy(io + f->mtp_rows, last, (size_t)magma_hidden_len(hp) * sizeof(float));
            f->mtp_done = pos + done;
            f->mtp_src = MTP_H_ROWS;
        }
        // The batch has ended and every state up to n_pos is written: a stop leaves the forward
        // as a prompt of done tokens would, the n-gram history taken back from the read-ahead
        // (the next group's rows, their fetch maybe in flight, which magma_fwd_prompt waits for, go
        // unused).
        if (done < n && f->stop && f->stop(f->stop_ctx)) {
            memcpy(f->prev, prev_here, sizeof f->prev);
            stopped = 1;
            break;
        }
        // After a micro-batch in which a layer needed a second staging round, the sets take more
        // slots from the cache for the rest of the prompt: lent to a prompt that
        // stages each layer in one round they only cost the cache its experts. The batch has
        // ended, so nothing reads the pools while their experts move.
        if (f->stage_short && !lent && done < n) {
            const double l0 = now();
            if (magma_experts_lend(f->x, 1, err, err_len)) {
                magma_fwd_reset(f);
                return -1;
            }
            f->pt.prep += now() - l0;
            lent = 1;
        }
    }
    // The per-token routes and the indexer's per-layer outputs describe no token of the prompt.
    memset(f->routed, 0, sizeof f->routed);
    memset(f->predicted, 0, sizeof f->predicted);
    f->qsa_pos = UINT32_MAX;
    return stopped;
}

int magma_fwd_prompt(magma_fwd *f, const uint32_t *tokens, uint32_t n, uint32_t pos, char *err, size_t err_len) {
    if (queue_idle(f, err, err_len)) return -1;
    const int rc = prompt_run(f, tokens, n, pos, err, err_len);
    // A failed micro-batch leaves the next one's fetch in flight, reading tokens and prep_rows and
    // writing ple_raw.
    if (f->ahead_group) dispatch_group_wait(f->ahead_group, DISPATCH_TIME_FOREVER);
    // Decode has the whole cache again, after a failed prompt too: every batch has ended. The
    // steps take their own regions.
    f->area = NULL;
    f->group = 1;
    f->unit_base = 0;
    f->pcur = f->pscratch;
    f->p = f->p_held ? f->p_prompt : f->p_step;
    char ret_err[512];
    if (f->x && magma_experts_return(f->x, ret_err, sizeof ret_err) && rc >= 0) {
        magma_fwd_reset(f);
        magma_errf(err, err_len, "%s", ret_err);
        return -1;
    }
    return rc;
}

int magma_fwd_mixer_state(magma_fwd *f, uint32_t il, magma_fwd_mixer *s, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    memset(s, 0, sizeof *s);
    if (settle(f, err, err_len)) return -1;
    if (il == hp->n_layer && f->mtp_w) {  // the MTP draft's cells below n_pos, whoever wrote them
        const at_layer *A = &f->at[il];
        s->k = (const _Float16 *)((const uint8_t *)magma_buf_ptr(A->kcache.buf) + A->kcache.offset);
        s->v = (const _Float16 *)((const uint8_t *)magma_buf_ptr(A->vcache.buf) + A->vcache.offset);
        s->kv_n = (uint64_t)f->n_pos * f->kv_dim;
        return 0;
    }
    if (il >= hp->n_layer) {
        magma_errf(err, err_len, "layer %u of %u", il, hp->n_layer);
        return -1;
    }
    switch (f->m->layers[il].kind) {
    case MAGMA_LAYER_DELTANET: {
        const uint8_t *base = magma_buf_ptr(f->states);
        s->conv = (const float *)(base + f->dn[il].conv_state.offset);
        s->conv_n = (uint64_t)(hp->ssm_d_conv - 1) * f->conv_dim;
        s->state = (const float *)(base + f->dn[il].state.offset);
        s->state_n = (uint64_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state;
        return 0;
    }
    case MAGMA_LAYER_ATTENTION: {
        const at_layer *A = &f->at[il];
        if (f->kv_q8) {
            s->kq = (const uint8_t *)magma_buf_ptr(A->kq.buf) + A->kq.offset;
            s->vq = (const uint8_t *)magma_buf_ptr(A->vq.buf) + A->vq.offset;
        } else {
            s->k = (const _Float16 *)((const uint8_t *)magma_buf_ptr(A->kcache.buf) + A->kcache.offset);
            s->v = (const _Float16 *)((const uint8_t *)magma_buf_ptr(A->vcache.buf) + A->vcache.offset);
        }
        s->kv_n = (uint64_t)f->n_pos * f->kv_dim;
        return 0;
    }
    default:
        magma_errf(err, err_len, "layer %u: unknown kind %d", il, (int)f->m->layers[il].kind);
        return -1;
    }
}

int magma_fwd_qsa_state(const magma_fwd *f, uint32_t il, magma_fwd_qsa *s) {
    const magma_hparams *hp = &f->m->hp;
    memset(s, 0, sizeof *s);
    s->pos = UINT32_MAX;
    const int mtp = il == hp->n_layer && f->mtp_w;
    if (!f->q4 || (!mtp && (il >= hp->n_layer || f->m->layers[il].kind != MAGMA_LAYER_ATTENTION))) return -1;
    const at_layer *A = &f->at[il];
    s->raw = (const _Float16 *)((const uint8_t *)magma_buf_ptr(A->iraw.buf) + A->iraw.offset);
    s->pooled = (const _Float16 *)((const uint8_t *)magma_buf_ptr(A->ipool.buf) + A->ipool.offset);
    s->raw_rows = f->raw_rows;
    s->n_raw = f->n_pos < f->raw_rows ? f->n_pos : f->raw_rows;
    s->n_pool = f->n_pos / hp->idx_pool;
    if (mtp || f->qsa_pos == UINT32_MAX || f->qsa_pos + 1 != f->n_pos) return 0;
    const uint8_t *q = magma_buf_ptr(f->qsa);
    s->q = (const float *)(q + A->iq.offset);
    s->score = (const float *)(q + A->iscore.offset);
    s->list = (const int32_t *)(q + A->ilist.offset);
    s->n_list = (uint32_t)(magma_k_flash_attn_idx_bytes(1, f->n_sel) / sizeof *s->list);
    s->pos = f->qsa_pos;
    return 0;
}

void magma_fwd_poison_caches(magma_fwd *f, uint32_t n) {
    const magma_hparams *hp = &f->m->hp;
    if (n > magma_fwd_kv_room(f)) return;
    // Finite: the attention reads whole blocks, the rows past a token's position masked, and a NaN
    // times its zero weight would spoil every output.
    const uint16_t poison = 0x4400;  // 4.0 in f16, four times the normed keys' scale
    const uint32_t n16 = f->kv_q8 && n > f->kv_f16 ? f->kv_f16 : n;  // the positions the halves hold
    const uint32_t n_raw = n < f->raw_rows ? n : f->raw_rows;
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        if (f->m->layers[il].kind != MAGMA_LAYER_ATTENTION) continue;
        const at_layer *A = &f->at[il];
        const struct {
            const magma_arg *at;
            uint64_t values;
        } span[4] = {{&A->kcache, (uint64_t)n16 * f->kv_dim},
                     {&A->vcache, (uint64_t)n16 * f->kv_dim},
                     {&A->iraw, f->q4 ? (uint64_t)n_raw * hp->idx_head_dim : 0},
                     {&A->ipool, f->q4 ? (uint64_t)(n / hp->idx_pool) * hp->idx_head_dim : 0}};
        for (int k = 0; k < 4; k++) {
            if (!span[k].values) continue;
            uint16_t *v = (uint16_t *)((uint8_t *)magma_buf_ptr(span[k].at->buf) + span[k].at->offset);
            for (uint64_t i = 0; i < span[k].values; i++) v[i] = poison;
        }
        if (!f->kv_q8) continue;
        // The same 4.0 in every cell of the q8_0 blocks: a step of 4 / 127 (0x2808 in f16) times 127.
        const uint64_t blocks = (uint64_t)n * f->kv_dim / MAGMA_Q8_BLOCK;
        for (int k = 0; k < 2; k++) {
            const magma_arg *at = k ? &A->vq : &A->kq;
            uint8_t *q = (uint8_t *)magma_buf_ptr(at->buf) + at->offset;
            for (uint64_t i = 0; i < blocks; i++, q += MAGMA_Q8_BLOCK_BYTES) {
                const uint16_t step = 0x2808;
                memcpy(q, &step, sizeof step);
                memset(q + sizeof step, 127, MAGMA_Q8_BLOCK);
            }
        }
    }
}

int magma_fwd_ngram_state(const magma_fwd *f, magma_fwd_ngram *s) {
    const magma_hparams *hp = &f->m->hp;
    memset(s, 0, sizeof *s);
    if (!f->q4 || hp->ple_layer < 0) return -1;
    s->conv = (const float *)((const uint8_t *)magma_buf_ptr(f->states) + f->ple_state);
    s->conv_n = (uint64_t)(hp->ple_conv - 1) * hp->ple_ngram * f->res_len;
    s->prev = f->prev;
    s->n_prev = hp->ple_ngram - 1;
    return 0;
}

int magma_fwd_set_dense(magma_fwd *f, int dense, char *err, size_t err_len) {
    if (dense && f->kv_q8) {  // the halves stop at kv_f16: a dense read past them has no cells
        magma_errf(err, err_len, "dense attention: not with the 8-bit KV cache");
        return -1;
    }
    const uint64_t len = pmask_bytes(f, dense);
    if (len > magma_buf_len(f->pmask)) {  // the prompt's dense chunks past dense_kv
        magma_buf *pmask = magma_buf_new(f->gpu, len);
        if (!pmask) {
            magma_errf(err, err_len, "dense attention: cannot allocate %llu bytes of mask rows", (unsigned long long)len);
            return -1;
        }
        magma_buf_free(f->pmask);
        f->pmask = pmask;
    }
    f->dense = dense != 0;
    return 0;
}

void magma_fwd_set_fast(magma_fwd *f, int fast) { f->fast = fast != 0; }

int magma_fwd_fast(const magma_fwd *f) { return f->fast; }

int magma_fwd_kv_q8(const magma_fwd *f) { return f->kv_v4 ? MAGMA_KV_V4 : f->kv_q8 ? MAGMA_KV_Q8 : MAGMA_KV_F16; }

const float *magma_fwd_logits(const magma_fwd *f) {
    return (const float *)((const uint8_t *)magma_buf_ptr(f->io) + f->io_logits);
}

const float *magma_fwd_head_input(const magma_fwd *f) {
    return (const float *)((const uint8_t *)magma_buf_ptr(f->io) + f->io_normed);
}

uint32_t magma_fwd_best(const magma_fwd *f) {
    int32_t best;
    memcpy(&best, (const uint8_t *)magma_buf_ptr(f->io) + f->io_best, sizeof best);
    return (uint32_t)best;
}

// The kernel argument of MTP tensor t in mtp_w; f32_only as bind's.
static int bind_mtp(const magma_fwd *f, const magma_tensor *t, int f32_only, magma_arg *a, char *err, size_t err_len) {
    if (f32_only && t->type != MAGMA_T_F32) {
        magma_errf(err, err_len, "%.*s: type %u, the kernels read f32", (int)t->name.len, t->name.ptr, t->type);
        return -1;
    }
    for (uint32_t i = 0; i < f->m->n_mtp; i++) {
        if (f->m->mtp_tensors[i] != t) continue;
        *a = (magma_arg){f->mtp_w, f->mtp_off[i]};
        return 0;
    }
    magma_errf(err, err_len, "%.*s is not an MTP tensor", (int)t->name.len, t->name.ptr);
    return -1;
}

// Checks that f can take the MTP draft and lays out its weights' copies and its cache and buffers
// in f (the copies' offsets in f->mtp_off when not NULL), without allocating: their bytes in *w_len
// and *io_len. 0, or -1 with the reason in err.
static int mtp_layout(magma_fwd *f, uint64_t *w_len, uint64_t *io_len, char *err, size_t err_len) {
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t n = hp->n_embd, il = hp->n_layer, hw = magma_hidden_len(hp);
    const int q4 = f->q4;
    // The layer's arguments go in at[n_layer], ff[n_layer] and hc[n_layer]: refused past the arrays.
    if (il >= MAGMA_MAX_LAYER_SLOTS) {
        magma_errf(err, err_len, "MTP layer at index %u past the forward's %u layer slots", il, MAGMA_MAX_LAYER_SLOTS);
        return -1;
    }
    if (!m->has_mtp || m->n_skipped) {
        magma_errf(err, err_len, "no MTP draft: %s",
                 !m->has_mtp ? "the model has no MTP layer, or more than one" : "tensors of the MTP layer are not bound");
        return -1;
    }
    // The copies: the matrix kernels read whole groups of rows, past a matrix whose rows are not a
    // multiple of the group (magma_weights_read_bytes); a copy holds what they read, zeros past it.
    *w_len = 0;
    for (uint32_t i = 0; i < m->n_mtp; i++) {
        const uint64_t off = take_bytes(w_len, magma_weights_read_bytes(m->mtp_tensors[i]));
        if (f->mtp_off) f->mtp_off[i] = off;
    }
    const uint64_t n_kv = f->n_kv_max, cache_bytes = n_kv * f->kv_dim * sizeof(_Float16);
    *io_len = 0;
    at_layer *A = &f->at[il];
    // f16 caches of every position whatever the trunk's format: its kernels read halves, and a
    // draft layer's cells are few next to the trunk's.
    A->q8 = 0;
    A->kcache.offset = take_bytes(io_len, cache_bytes);
    A->vcache.offset = take_bytes(io_len, cache_bytes);
    if (q4) {  // its indexer's caches and outputs, as a trunk layer's (magma_fwd_new)
        const uint64_t idx_n = hp->idx_head_dim, n_pool_max = n_kv / hp->idx_pool;
        A->iraw.offset = take_bytes(io_len, (uint64_t)f->raw_rows * idx_n * sizeof(_Float16));
        A->ipool.offset = take_bytes(io_len, (n_pool_max ? n_pool_max : 1) * idx_n * sizeof(_Float16));
        A->iq.offset = take(io_len, (uint64_t)hp->idx_n_head * idx_n);
        A->iscore.offset = take(io_len, n_pool_max ? n_pool_max : 1);
        A->ilist.offset = take_bytes(io_len, magma_k_flash_attn_idx_bytes(1, f->n_sel));
    }
    f->mtp_emb = take(io_len, (uint64_t)MAGMA_FWD_UBATCH * n);
    f->mtp_mask = take_bytes(io_len, n_kv * sizeof(_Float16));
    f->mtp_table = take_bytes(io_len, (uint64_t)hp->n_expert * sizeof(int32_t));
    f->mtp_h = take(io_len, hw);
    f->mtp_cat = take(io_len, 2 * (uint64_t)n * (q4 ? hp->hc : 1));
    f->mtp_x = take(io_len, hw);
    f->mtp_normed = take(io_len, n);
    f->mtp_logits = take(io_len, hp->n_vocab);
    f->mtp_part = take_bytes(io_len, magma_k_argmax_part_bytes(hp->n_vocab));
    f->mtp_best = take_bytes(io_len, sizeof(int32_t));
    f->mtp_rows = take(io_len, q4 ? hw : (uint64_t)(MAGMA_FWD_UBATCH + 1) * n);
    return 0;
}

int magma_fwd_kv_q8_default(const magma_hparams *hp, uint32_t n_ctx) {
    return hp->arch == MAGMA_ARCH_QWEN4EXP && hp->head_dim % MAGMA_Q8_BLOCK == 0 && n_ctx >= MAGMA_KV_Q8_FROM_CTX;
}

int magma_fwd_plan_bytes(const magma_model *m, uint32_t n_ctx, int kv_q8, uint32_t step, int mtp, int ahead_fit,
                         uint32_t seqs, int dense, uint64_t *bytes, uint64_t *prompt, char *err, size_t err_len) {
    magma_fwd *f = calloc(1, sizeof *f);
    if (!f) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    fwd_lens l;
    uint64_t w_len = 0, io_len = 0, fit_bytes, stride = 0, n_mat = 0, r16_bytes, r16_stride;
    int rc = fwd_layout(f, m, n_ctx, kv_q8, &l, err, err_len);
    if (rc == 0 && dense && f->kv_q8) {  // magma_fwd_set_dense's guard
        magma_errf(err, err_len, "dense attention: not with the 8-bit KV cache");
        rc = -1;
    }
    if (rc == 0 && dense && pmask_bytes(f, 1) > l.pmask) l.pmask = pmask_bytes(f, 1);
    if (rc == 0 && step) {
        rc = step_check(f, step, err, err_len);
        if (rc == 0) l.states = layout_states(f, step);
    }
    if (rc == 0 && mtp) rc = mtp_layout(f, &w_len, &io_len, err, err_len);
    if (rc == 0 && ahead_fit) rc = ahead_fit_layout(&m->hp, &fit_bytes, &stride, &n_mat, err, err_len);
    if (rc == 0) rc = router16_layout(m, &r16_bytes, &r16_stride, err, err_len);
    if (rc == 0 && seqs > MAGMA_FWD_MAX_SEQS) {
        magma_errf(err, err_len, "%u sequences, not 1 to %d", seqs, MAGMA_FWD_MAX_SEQS);
        rc = -1;
    }
    if (rc == 0 && seqs > 1 && (mtp || step > 1)) {  // magma_fwd_set_seqs's guard
        magma_errf(err, err_len, "%u sequences with %s: one sequence drafts", seqs, mtp ? "the MTP draft" : "steps");
        rc = -1;
    }
    if (rc == 0)
        *bytes = fwd_lens_sum(&l) + ple_taps_bytes(f) + w_len + io_len + n_mat * stride +
                 (uint64_t)m->hp.n_layer * r16_stride + (seqs > 1 ? seqs - 1 : 0) * (l.states + l.caches + l.mask + l.kv);
    if (rc == 0 && prompt) *prompt = f->p_prompt_len;
    free(f);
    return rc;
}

int magma_fwd_set_mtp(magma_fwd *f, char *err, size_t err_len) {
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t il = hp->n_layer;
    const int q4 = f->q4;
    if (f->mtp_w) return 0;
    if (f->n_seqs > 1) {  // as magma_fwd_set_seqs's guard
        magma_errf(err, err_len, "the MTP draft with %u sequences: one sequence drafts", f->n_seqs);
        return -1;
    }
    f->mtp_off = calloc(m->n_mtp + 1, sizeof *f->mtp_off);
    if (!f->mtp_off) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    uint64_t w_len, io_len;
    if (mtp_layout(f, &w_len, &io_len, err, err_len) != 0) goto fail;
    const uint64_t n_kv = f->n_kv_max;
    at_layer *A = &f->at[il];
    f->mtp_w = magma_buf_new(f->gpu, w_len);
    f->mtp_io = magma_buf_new(f->gpu, io_len);
    if (!f->mtp_w || !f->mtp_io) {
        magma_errf(err, err_len, "cannot allocate %llu bytes of MTP weights and %llu of its cache and buffers",
                 (unsigned long long)w_len, (unsigned long long)io_len);
        goto fail;
    }
    uint8_t *w = magma_buf_ptr(f->mtp_w), *io = magma_buf_ptr(f->mtp_io);
    memset(w, 0, w_len);
    for (uint32_t i = 0; i < m->n_mtp; i++)
        memcpy(w + f->mtp_off[i], magma_tensor_data(m, m->mtp_tensors[i]), m->mtp_tensors[i]->size);
    // The attention reads the cache rows of hidden cells too: zeros, finite.
    memset(io, 0, io_len);
    _Float16 *mask = (_Float16 *)(io + f->mtp_mask);
    for (uint64_t i = 0; i < n_kv; i++) mask[i] = MASK_HIDDEN;
    f->mtp_vis = 0;
    f->mtp_done = 0;  // the cells of positions before have no call: drafts and prompts wait for a reset
    f->mtp_src = MTP_H_NONE;
    f->mtp_head = hp->n_vocab;
    int32_t *table = (int32_t *)(io + f->mtp_table);
    for (uint32_t e = 0; e < hp->n_expert; e++) table[e] = (int32_t)e;
    A->kcache.buf = A->vcache.buf = f->mtp_io;
    A->iraw.buf = A->ipool.buf = A->iq.buf = A->iscore.buf = A->ilist.buf = f->mtp_io;
    const magma_layer *L = &m->mtp;
    ffn_layer *F = &f->ff[il];
    hc_layer *C = &f->hc[il];
    int rc = bind_mtp(f, L->wq, 0, &A->wq, err, err_len) || bind_mtp(f, L->wk, 0, &A->wk, err, err_len) ||
             bind_mtp(f, L->wv, 0, &A->wv, err, err_len) || bind_mtp(f, L->wo, 0, &A->wo, err, err_len) ||
             bind_mtp(f, L->q_norm, 1, &A->q_norm, err, err_len) || bind_mtp(f, L->k_norm, 1, &A->k_norm, err, err_len) ||
             bind_mtp(f, L->router, 0, &F->router, err, err_len) ||
             bind_mtp(f, L->shexp_gate_inp, 1, &F->shexp_gate_inp, err, err_len) ||
             bind_mtp(f, m->mtp_eh_proj, 0, &f->mtp_eh_proj, err, err_len) ||
             bind_mtp(f, m->mtp_enorm, 1, &f->mtp_enorm, err, err_len) ||
             bind_mtp(f, m->mtp_hnorm, 1, &f->mtp_hnorm, err, err_len) ||
             (q4 ? bind_mtp(f, L->idx_q, 0, &A->idx_q, err, err_len) || bind_mtp(f, L->idx_k, 0, &A->idx_k, err, err_len) ||
                       bind_mtp(f, L->idx_q_norm, 1, &A->idx_q_norm, err, err_len) ||
                       bind_mtp(f, L->idx_k_norm, 1, &A->idx_k_norm, err, err_len) ||
                       bind_mtp(f, L->hc_attn_norm, 1, &C->attn_norm, err, err_len) ||
                       bind_mtp(f, L->hc_attn_down, 0, &C->attn_down, err, err_len) ||
                       bind_mtp(f, L->hc_attn_up, 0, &C->attn_up, err, err_len) ||
                       bind_mtp(f, L->hc_ffn_norm, 1, &C->ffn_norm, err, err_len) ||
                       bind_mtp(f, L->hc_ffn_down, 0, &C->ffn_down, err, err_len) ||
                       bind_mtp(f, L->hc_ffn_up, 0, &C->ffn_up, err, err_len) ||
                       bind_mtp(f, m->mtp_hc_head_norm, 1, &f->mtp_hc_head_norm, err, err_len) ||
                       bind_mtp(f, m->mtp_hc_head_down, 0, &f->mtp_hc_head_down, err, err_len) ||
                       bind_mtp(f, m->mtp_hc_head_up, 0, &f->mtp_hc_head_up, err, err_len)
                 : bind_mtp(f, L->attn_norm, 1, &F->attn_norm, err, err_len) ||
                       bind_mtp(f, L->post_norm, 1, &F->post_norm, err, err_len) ||
                       bind_mtp(f, m->mtp_head_norm, 1, &f->mtp_head_norm, err, err_len));
    for (int p = 0; p < MAGMA_N_PROJ && !rc; p++)
        rc = bind_mtp(f, L->shexp[p], 0, &F->shexp[p], err, err_len) ||
             bind_mtp(f, L->exps[p], 0, &f->mtp_pool[p], err, err_len);
    if (!rc) return 0;
fail:
    if (f->mtp_io) magma_buf_free(f->mtp_io);
    if (f->mtp_w) magma_buf_free(f->mtp_w);
    free(f->mtp_off);
    f->mtp_io = f->mtp_w = NULL;
    f->mtp_off = NULL;
    return -1;
}

// Checks a draft or cache cell of token at pos (magma_fwd_mtp, magma_fwd_mtp_next).
static int mtp_check(const magma_fwd *f, uint32_t token, uint32_t pos, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    if (!f->mtp_w) {
        magma_errf(err, err_len, "no MTP draft (magma_fwd_set_mtp)");
        return -1;
    }
    if (token >= hp->n_vocab) {
        magma_errf(err, err_len, "token %u of a vocabulary of %u", token, hp->n_vocab);
        return -1;
    }
    if (pos >= f->n_ctx) {
        magma_errf(err, err_len, "MTP position %u past the context of %u", pos, f->n_ctx);
        return -1;
    }
    // Segments count one token's kernels (magma_fwd_segments): the draft is not profiled.
    if (f->profile) {
        magma_errf(err, err_len, "the MTP draft is not profiled");
        return -1;
    }
    return 0;
}

// Shows the MTP cache's cells 0 to last and hides those after it shown before. The host writes the
// mask now: no batch in flight may read it.
static void mtp_show(magma_fwd *f, uint32_t last) {
    _Float16 *mask = (_Float16 *)((uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_mask);
    for (uint32_t t = f->mtp_vis; t <= last; t++) mask[t] = 0;
    for (uint32_t t = last + 1; t < f->mtp_vis; t++) mask[t] = MASK_HIDDEN;
    f->mtp_vis = last + 1;
}

// The MTP layer's input for r's tokens, as ref.c's magma_ref_mtp (llama.cpp's graph_mtp), qwen4exp's
// as its mtp_qwen4: per token (per hc stream) [enorm(embedding), hnorm(h)] into cat, through eh_proj
// into the residual r->x, then the attention mixer's normed input into r->h (qwen4exp: the mixer's
// streams mixed). emb holds the tokens' embedding rows, hin the trunk's states before them
// (magma_hidden_len floats each); r->h serves the norms first. Each token's rows bit for bit a lone
// token's: the norms and copies go row by row, the products through matvec_n.
static int mtp_in(magma_fwd *f, magma_batch *b, const fwd_rows *r, magma_arg emb, magma_arg hin, magma_arg cat,
                  char *err, size_t err_len) {
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t n = hp->n_embd, nt = r->n, hs = f->q4 ? hp->hc : 1, nv = nt * hs;
    const uint64_t nb = (uint64_t)n * sizeof(float);
    const float eps = (float)hp->rms_eps;
    const magma_arg hn = f->q4 ? r->xn : r->h;  // hnorm(h), [nt][hs][n]
    if (magma_k_rms_norm(b, n, nt, eps, emb, f->mtp_enorm, r->h, err, err_len)) return -1;
    for (uint32_t s = 0; s < hs; s++)  // token t, stream s: cat's row t * hs + s
        if (magma_k_copy_rows(b, n, nt, r->h, n, arg_at(cat, s * 2 * nb), hs * 2 * n, err, err_len)) return -1;
    if (magma_k_rms_norm(b, hs * n, nt, eps, hin, f->mtp_hnorm, hn, err, err_len) ||
        magma_k_copy_rows(b, n, nv, hn, n, arg_at(cat, nb), 2 * n, err, err_len))
        return -1;
    for (uint32_t v = 0; v < nv; v += MAGMA_MATVEC_MAX_TOK)
        if (matvec_n(f, b, m->mtp_eh_proj, f->mtp_eh_proj, nv - v < MAGMA_MATVEC_MAX_TOK ? nv - v : MAGMA_MATVEC_MAX_TOK,
                     arg_at(cat, v * 2 * nb), arg_at(r->x, v * nb), err, err_len))
            return -1;
    const ffn_layer *F = &f->ff[hp->n_layer];
    const hc_layer *C = &f->hc[hp->n_layer];
    return f->q4 ? hc_mix(f, b, r, NULL, C->attn_norm, m->mtp.hc_attn_down, C->attn_down, m->mtp.hc_attn_up, C->attn_up, r->x,
                          r->h, err, err_len)
                 : magma_k_rms_norm(b, n, nt, eps, r->x, F->attn_norm, r->h, err, err_len);
}

// As ref.c's magma_ref_mtp (llama.cpp's graph_mtp): mtp_in, the attention and MoE blocks of a trunk
// layer, and the trunk's head after shared_head_norm; qwen4exp's as ref.c's mtp_qwen4, its hc streams
// in the residual, its blocks between mixers and combines, its head mixer before the head. The
// trunk's scratch rows serve the blocks, the stream and outputs are the draft's own. hin is h's
// location on the GPU. The embedding row is decoded now into mtp_emb's row of pos, which no batch in
// flight may read.
static int mtp_encode(magma_fwd *f, magma_batch *b, magma_arg hin, uint32_t token, uint32_t pos, char *err,
                      size_t err_len) {
    const magma_model *m = f->m;
    const magma_hparams *hp = &m->hp;
    const uint32_t n = hp->n_embd, il = hp->n_layer;
    const uint64_t nb = (uint64_t)n * sizeof(float);
    const float eps = (float)hp->rms_eps;
    fwd_rows r = rows_one(f);
    r.x = (magma_arg){f->mtp_io, f->mtp_x};
    const magma_arg x = r.x, cat = {f->mtp_io, f->mtp_cat}, normed = {f->mtp_io, f->mtp_normed},
                  logits = {f->mtp_io, f->mtp_logits}, part = {f->mtp_io, f->mtp_part}, best = {f->mtp_io, f->mtp_best};
    const ffn_layer *F = &f->ff[il];
    const hc_layer *C = &f->hc[il];
    const magma_layer *W = &m->mtp;
    const magma_arg emb = {f->mtp_io, f->mtp_emb + (uint64_t)(pos % MAGMA_FWD_UBATCH) * nb};
    if (embed(f, token, 1, arg_host(emb), err, err_len)) return -1;
    int rc;
    if (mtp_in(f, b, &r, emb, hin, cat, err, err_len) || attention(f, b, il, pos, &r, r.h, r.mix, err, err_len))
        return -1;
    if (f->q4)
        rc = hc_combine(f, b, &r, r.mix, x, err, err_len) ||
             hc_mix(f, b, &r, NULL, C->ffn_norm, W->hc_ffn_down, C->ffn_down, W->hc_ffn_up, C->ffn_up, x, r.h2, err,
                    err_len) ||
             moe(f, b, il, &r, r.h2, r.ffn, err, err_len) || hc_combine(f, b, &r, r.ffn, x, err, err_len) ||
             hc_mix(f, b, &r, NULL, f->mtp_hc_head_norm, m->mtp_hc_head_down, f->mtp_hc_head_down, m->mtp_hc_head_up,
                    f->mtp_hc_head_up, x, normed, err, err_len);
    else
        rc = magma_k_add(b, n, x, r.mix, r.res, err, err_len) ||
             magma_k_rms_norm(b, n, 1, eps, r.res, F->post_norm, r.h2, err, err_len) ||
             moe(f, b, il, &r, r.h2, r.ffn, err, err_len) || magma_k_add(b, n, r.res, r.ffn, x, err, err_len) ||
             magma_k_rms_norm(b, n, 1, eps, x, f->mtp_head_norm, normed, err, err_len);
    return rc || rows_matvec_n(f, b, m->output, f->output, 0, f->mtp_head, 1, normed, logits, err, err_len) ||
                   magma_k_argmax(b, f->mtp_head, logits, part, best, err, err_len)
               ? -1
               : 0;
}

int magma_fwd_set_mtp_head(magma_fwd *f, uint32_t rows, char *err, size_t err_len) {
    if (!f->mtp_w) {
        magma_errf(err, err_len, "no MTP draft (magma_fwd_set_mtp)");
        return -1;
    }
    if (rows == 0 || rows > f->m->hp.n_vocab) {
        magma_errf(err, err_len, "a draft head of %u rows, of 1 to %u", rows, f->m->hp.n_vocab);
        return -1;
    }
    f->mtp_head = rows;
    return 0;
}

uint32_t magma_fwd_mtp_head(const magma_fwd *f) { return f->mtp_head; }

uint64_t magma_fwd_mtp_bytes(const magma_fwd *f) {
    return f->mtp_w ? magma_buf_len(f->mtp_w) + magma_buf_len(f->mtp_io) : 0;
}

// Upstream's draft sampler keeps the top 10 logits and its floor reads the first one's softmax over
// them (common/speculative.cpp, common_speculative_impl_draft_mtp: top_k 10, then the dist sampler).
#define MTP_CONF_TOP_K 10

double magma_fwd_mtp_confidence(const magma_fwd *f) {
    const float *l = magma_fwd_mtp_logits(f);
    float top[MTP_CONF_TOP_K];  // the largest logits seen, descending
    uint32_t n_top = 0;
    for (uint32_t i = 0; i < f->mtp_head; i++) {
        if (n_top == MTP_CONF_TOP_K && l[i] <= top[n_top - 1]) continue;
        uint32_t j = n_top < MTP_CONF_TOP_K ? n_top++ : n_top - 1;
        for (; j > 0 && top[j - 1] < l[i]; j--) top[j] = top[j - 1];
        top[j] = l[i];
    }
    double sum = 0;
    for (uint32_t k = 0; k < n_top; k++) sum += exp((double)top[k] - top[0]);
    return 1.0 / sum;
}

int magma_fwd_mtp(magma_fwd *f, magma_batch *b, const float *h, uint32_t token, uint32_t pos, char *err, size_t err_len) {
    if (queue_idle(f, err, err_len)) return -1;
    if (mtp_check(f, token, pos, err, err_len)) return -1;
    // The host writes h and the mask now: no batch in flight may read them. Cells 0 to pos shown.
    mtp_show(f, pos);
    uint8_t *io = magma_buf_ptr(f->mtp_io);
    const size_t len = (size_t)magma_hidden_len(&f->m->hp) * sizeof(float);
    if (h) memcpy(io + f->mtp_h, h, len);
    else memset(io + f->mtp_h, 0, len);
    if (pos < f->mtp_done) f->mtp_done = pos;  // cell pos comes from the caller's h, which the forward cannot vouch for
    return mtp_encode(f, b, (magma_arg){f->mtp_io, f->mtp_h}, token, pos, err, err_len);
}

// The MTP draft's cache cells of the n tokens at pos onward, whose ids are pscratch's from first, as
// their drafts (magma_fwd_mtp) write them bit for bit, MAGMA_MATVEC_MAX_TOK tokens at a time through
// mtp_in and cache_cells, the rest of the draft not computed: so a cell shown after them may hold
// anything when a draft runs. The trunk's state before token 0 is at h0, before token t > 0 at h1's
// row t - 1, magma_hidden_len floats each. The embedding rows are decoded now into mtp_emb's rows of
// their positions, which no batch in flight may read; a chunk stops where those rows wrap.
static int mtp_cells(magma_fwd *f, magma_batch *b, magma_arg h0, magma_arg h1, uint32_t first, uint32_t pos, uint32_t n,
                     char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint64_t nb = (uint64_t)hp->n_embd * sizeof(float), hrow = (uint64_t)magma_hidden_len(hp) * sizeof(float);
    const uint32_t *ids = (const uint32_t *)((const uint8_t *)magma_buf_ptr(f->pcur) + f->p.ids) + first;
    const int joined = h1.buf == h0.buf && h1.offset == h0.offset + hrow;  // token 0's state the rows' first
    for (uint32_t t = 0, c; t < n; t += c) {
        c = n - t < MAGMA_MATVEC_MAX_TOK ? n - t : MAGMA_MATVEC_MAX_TOK;
        if (t == 0 && !joined) c = 1;
        const uint32_t row = (pos + t) % MAGMA_FWD_UBATCH;
        if (row + c > MAGMA_FWD_UBATCH) c = MAGMA_FWD_UBATCH - row;
        const fwd_rows r = rows_mtp(f, c);
        const magma_arg emb = {f->mtp_io, f->mtp_emb + row * nb};
        if (embed_rows(f, ids + t, c, 1, arg_host(emb), err, err_len)) return -1;
        const magma_arg hin = t ? arg_at(h1, (t - 1) * hrow) : h0;
        if (mtp_in(f, b, &r, emb, hin, p_arg(f, f->p.mcat), err, err_len) ||
            cache_cells(f, b, hp->n_layer, pos + t, &r, r.h, p_arg(f, f->p.mik), p_arg(f, f->p.mimean), err, err_len))
            return -1;
    }
    return 0;
}

// Encodes the MTP cache cells from mtp_done to n_pos - 1, which only a step's kept tokens leave
// unwritten: cell c from the step's state at c - 1 and its token at c (mtp_cells), as a draft at c
// writes it. The step's rows and tokens stay until the next forward. 0, or -1 with the reason in err.
static int mtp_fill(magma_fwd *f, magma_batch *b, char *err, size_t err_len) {
    if (f->step_n) {
        magma_errf(err, err_len, "a step of %u tokens not kept yet (magma_fwd_step_keep)", f->step_n);
        return -1;
    }
    if (f->mtp_done >= f->n_pos) return 0;
    if (f->mtp_src != MTP_H_STEP || f->mtp_done <= f->step_pos) {
        magma_errf(err, err_len, "the MTP draft's cache holds %u of the %u positions encoded%s", f->mtp_done, f->n_pos,
                 f->n_pos && f->mtp_done == 0 ? ": set it before the first position, or reset" : "");
        return -1;
    }
    const uint32_t k = f->mtp_done - f->step_pos;  // the step's row of token mtp_done, at least 1
    if (mtp_cells(f, b, p_arg(f, step_h(f, k - 1)), p_arg(f, step_h(f, k)), k, f->mtp_done, f->n_pos - f->mtp_done, err,
                  err_len))
        return -1;
    f->mtp_done = f->n_pos;
    return 0;
}

// The MTP cache's missing cells in a batch of their own (mtp_fill), then the trunk's state at
// n_pos - 1 into row 0 of mtp_rows, where a prompt or a checkpoint finds it.
int magma_fwd_mtp_sync(magma_fwd *f, char *err, size_t err_len) {
    if (!f->mtp_w || f->n_pos == 0) return 0;
    if (f->mtp_done < f->n_pos) {
        char end_err[512];
        magma_batch *b = magma_batch_begin(f->gpu);
        if (!b) {
            magma_errf(err, err_len, "out of memory");
            return -1;
        }
        const int rc = mtp_fill(f, b, err, err_len), rc_end = magma_batch_end(b, end_err, sizeof end_err);
        if (rc || rc_end) {
            if (!rc) magma_errf(err, err_len, "%s", end_err);
            return -1;
        }
    }
    const float *h = mtp_state(f);
    if (!h) {
        magma_errf(err, err_len, "no trunk state before position %u for the MTP draft's cache", f->n_pos);
        return -1;
    }
    uint8_t *rows = (uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_rows;
    if ((const uint8_t *)h != rows) memcpy(rows, h, (size_t)magma_hidden_len(&f->m->hp) * sizeof(float));
    f->mtp_src = MTP_H_ROWS;
    return 0;
}

int magma_fwd_mtp_next(magma_fwd *f, magma_batch *b, uint32_t token, char *err, size_t err_len) {
    const uint32_t pos = f->n_pos;
    if (mtp_check(f, token, pos, err, err_len) || mtp_fill(f, b, err, err_len)) return -1;
    magma_arg hin = {f->mtp_io, f->mtp_h};
    const uint64_t row = (uint64_t)magma_hidden_len(&f->m->hp) * sizeof(float);
    switch (pos ? f->mtp_src : MTP_H_NONE) {
    case MTP_H_NONE:
        if (pos) {
            magma_errf(err, err_len, "no trunk state before position %u for the MTP draft", pos);
            return -1;
        }
        memset((uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_h, 0, row);  // zeros before position 0
        break;
    case MTP_H_ROWS:
        hin = (magma_arg){f->mtp_io, f->mtp_rows};
        break;
    case MTP_H_TOKEN:
        hin = (magma_arg){f->io, f->q4 ? 0 : f->io_normed};
        break;
    case MTP_H_STEP:
        hin = p_arg(f, step_h(f, pos - 1 - f->step_pos));
        break;
    default:
        abort();  // an mtp_source this switch does not know
    }
    mtp_show(f, pos);
    if (mtp_encode(f, b, hin, token, pos, err, err_len)) return -1;
    f->mtp_done = pos + 1;
    return 0;
}

// The MTP draft's cache cells of a prompt micro-batch (magma_fwd_prompt), whose ids are pscratch's:
// each token's cell from its embedding and the trunk's state before it (mtp_cells); the state before
// the batch's first token in row 0 of mtp_rows. qwen35moe's states after the output norm go into
// mtp_rows from row 1; qwen4exp's hc streams are read where the batch's layers left them.
static int mtp_prompt(magma_fwd *f, magma_batch *b, uint32_t n_tok, uint32_t pos, char *err, size_t err_len) {
    const magma_hparams *hp = &f->m->hp;
    const uint64_t row = (uint64_t)hp->n_embd * sizeof(float);
    const magma_arg rows = {f->mtp_io, f->mtp_rows};
    if (pos == 0)  // zeros before position 0
        memset((uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_rows, 0, (size_t)magma_hidden_len(hp) * sizeof(float));
    mtp_show(f, pos + n_tok - 1);
    if (!f->q4 && magma_k_rms_norm(b, hp->n_embd, n_tok, (float)hp->rms_eps, p_arg(f, f->p.x), f->output_norm,
                                 arg_at(rows, row), err, err_len))
        return -1;
    return mtp_cells(f, b, rows, f->q4 ? p_arg(f, step_h(f, 0)) : arg_at(rows, row), 0, pos, n_tok, err, err_len);
}

const float *magma_fwd_mtp_logits(const magma_fwd *f) {
    return (const float *)((const uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_logits);
}

uint32_t magma_fwd_mtp_best(const magma_fwd *f) {
    int32_t best;
    memcpy(&best, (const uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_best, sizeof best);
    return (uint32_t)best;
}

const float *magma_fwd_mtp_hidden(const magma_fwd *f) {
    return (const float *)((const uint8_t *)magma_buf_ptr(f->mtp_io) + (f->q4 ? f->mtp_x : f->mtp_normed));
}

const float *magma_fwd_hidden(const magma_fwd *f) {
    return (const float *)((const uint8_t *)magma_buf_ptr(f->io) + (f->q4 ? 0 : f->io_normed));
}

const float *magma_fwd_prompt_hidden(const magma_fwd *f, uint32_t t) {
    if (!f->mtp_w || t >= f->prompt_last) return NULL;
    // qwen4exp's sit in the prompt's regions, which a lent area takes back with the prompt's end.
    if (f->q4) return f->p_held ? (const float *)((const uint8_t *)magma_buf_ptr(f->pcur) + step_h(f, t)) : NULL;
    const uint64_t row = (uint64_t)f->m->hp.n_embd * sizeof(float);
    return (const float *)((const uint8_t *)magma_buf_ptr(f->mtp_io) + f->mtp_rows + (t + 1) * row);  // row 0: the state before
}

const float *magma_fwd_step_hidden(const magma_fwd *f, uint32_t t) {
    if (f->mtp_src != MTP_H_STEP || t >= f->n_pos - f->step_pos) return NULL;
    return (const float *)((const uint8_t *)magma_buf_ptr(f->pcur) + step_h(f, t));
}

const float *magma_fwd_read_node(const magma_fwd *f, magma_fwd_node node) {
    if ((unsigned)node >= MAGMA_FWD_N_NODES) return NULL;
    return (const float *)((const uint8_t *)magma_buf_ptr(f->scratch) + f->node[node]);
}

magma_fwd_route magma_fwd_routing(const magma_fwd *f, uint32_t il) {
    magma_fwd_route r = {0};
    if (il > f->m->hp.n_layer || (il == f->m->hp.n_layer && !f->mtp_w) || !f->routed[il]) return r;
    const uint8_t *base = magma_buf_ptr(f->route);
    r.ids = (const int32_t *)(base + route_slot(f, il, 0).offset);
    r.weights = (const float *)(base + route_slot(f, il, 1).offset);
    if (f->predicted[il]) r.next = (const int32_t *)(base + route_slot(f, il, 2).offset);
    return r;
}
