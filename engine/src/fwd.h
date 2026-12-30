// The GPU forward of one token: each call encodes one
// block's, layer's or the whole token's dispatches into a batch and advances the state buffers
// of the layers it runs. The formulas are the CPU reference's (ref.c), the oracle each block is
// checked against. qwen4exp runs a token, a step or a batched
// prompt, its attention dense up to idx_top_k + idx_pool - 1 positions and over its indexer's
// selection past them.
#ifndef MAGMA_FWD_H
#define MAGMA_FWD_H

#include <stdio.h>
#include <sys/uio.h>

#include "dflash.h"
#include "experts.h"
#include "gpu.h"
#include "headscreen.h"
#include "model.h"
#include "weights.h"

typedef struct magma_fwd magma_fwd;

// The states start at zero and the KV caches hold n_ctx positions. w holds the weights but the
// routed experts, x the experts (magma_fwd_set_experts), or NULL to hand them over later, once the
// forward's own size has set the expert cache's. m, w and x must outlive the
// forward. With kv_q8, the 8-bit KV cache (qwen4exp only): keys and values as
// llama.cpp's q8_0 blocks, 8.5 bits a value, which the sparse rows read; the halves are kept only
// for the positions the dense reads reach, before the first sparse position. The MTP draft and
// magma_fwd_set_dense are refused with it. kv_q8 is one of the formats below: MAGMA_KV_V4 is the
// 8-bit cache with its values at q4_0's 16 levels in the same blocks (a quality screen: the
// 4-bit values' arithmetic through the 8-bit reads, no memory saved). NULL with the reason in err.
enum { MAGMA_KV_F16 = 0, MAGMA_KV_Q8 = 1, MAGMA_KV_V4 = 2 };
// kv_first: the positions the KV cache has room for at first (magma_fwd_kv_resize), 0 the whole context.
magma_fwd *magma_fwd_new(magma_gpu *gpu, const magma_model *m, const magma_weights *w, magma_experts *x, uint32_t n_ctx,
                     uint32_t kv_first, int kv_q8, char *err, size_t err_len);
// The context the forward was made with.
uint32_t magma_fwd_n_ctx(const magma_fwd *f);
// The positions the KV cache has room for now, n_ctx at most: a token or a prompt past them is
// refused.
uint32_t magma_fwd_kv_room(const magma_fwd *f);
// The bytes, of magma_fwd_bytes, of one sequence's KV cache with room for positions.
uint64_t magma_fwd_kv_bytes(const magma_fwd *f, uint32_t positions);
// Gives the KV cache room for positions, up to the whole context, its cells kept: more takes new
// memory, fewer gives it back to the system. With no batch in flight, one sequence, and not under
// the positions held. 0, or -1 with the reason in err; a refusal to grow changes nothing.
int magma_fwd_kv_resize(magma_fwd *f, uint32_t positions, char *err, size_t err_len);
// The forward's KV cache format, MAGMA_KV_F16, _Q8 or _V4: nonzero when the cache is at 8 bits.
int magma_fwd_kv_q8(const magma_fwd *f);
// Hands the forward its experts, once: with a cache that holds only part of them the forward
// streams (magma_fwd_stream), and each prompt takes its scratch in an area the cache lends it, the
// cache keeping room for it (magma_experts_keep_area); with a cache that holds every expert the
// forward holds that scratch (magma_fwd_hold_prompt). MoE blocks are refused before it. 0, or -1
// with the reason in err.
int magma_fwd_set_experts(magma_fwd *f, magma_experts *x, char *err, size_t err_len);
// The bytes of the batched prompt's scratch, MAGMA_FWD_UBATCH rows of its regions, that a
// streaming expert cache lends each prompt: outside magma_fwd_bytes, so a
// budget gives them to the cache, which then holds that much more while no prompt runs; 0 once the
// forward holds them.
uint64_t magma_fwd_prompt_bytes(const magma_fwd *f);
// The forward holds the prompt's scratch in a buffer of its own, magma_fwd_bytes growing by
// magma_fwd_prompt_bytes, for a cache that lends no area or a check that reads a prompt's rows
// after it (magma_fwd_prompt_hidden). Before the first position; once, 0 after. 0, or -1 with the
// reason in err.
int magma_fwd_hold_prompt(magma_fwd *f, char *err, size_t err_len);
// The experts handed over, NULL before. Their cache is the forward's while it computes.
magma_experts *magma_fwd_experts(const magma_fwd *f);
// Bytes of the forward's own Metal buffers: token mixer states, KV caches (qwen4exp: with its
// indexer's), mask, scratch, routing, input and output, batched prompt, qwen4exp's n-gram taps
// and indexer outputs, and the routers' BF16 copies.
uint64_t magma_fwd_bytes(const magma_fwd *f);
// The bytes magma_fwd_bytes reports for a forward of m made with n_ctx and kv_q8, then given steps
// of step tokens (magma_fwd_set_step; 0 none), the MTP draft (magma_fwd_set_mtp) when mtp, and
// read-ahead matrices (magma_fwd_set_ahead_fit) when ahead_fit and seqs sequences
// (magma_fwd_set_seqs; 0 as 1), in that order, and dense attention (magma_fwd_set_dense) when
// dense, without a GPU: the open's plan before any memory is taken (magma wizard).
// prompt, unless NULL, gets magma_fwd_prompt_bytes before any hold. The same checks as those calls
// but the drafter's. 0, or -1 with the reason in err.
int magma_fwd_plan_bytes(const magma_model *m, uint32_t n_ctx, int kv_q8, uint32_t step, int mtp, int ahead_fit,
                         uint32_t seqs, int dense, uint64_t *bytes, uint64_t *prompt, char *err, size_t err_len);
// The steps a forward with the MTP draft takes (serve, generate): the token and its draft, checked
// together.
#define MAGMA_FWD_MTP_STEP 2
// With neither --kv-q8 nor --kv-f16, the KV cache is at 8 bits from this context up:
// from 32K the 8-bit cache is level or ahead on speed and frees memory, below it frees little,
// costs 1% to 3% of prompt time and puts the KL measured at 8K over the bound the engine is held
// to; recall at 64K and 128K measured as f16's.
#define MAGMA_KV_Q8_FROM_CTX 32768u
// Whether a forward with no KV option keeps its cache at 8 bits: from MAGMA_KV_Q8_FROM_CTX up on a
// model whose sparse attention reads q8_0 blocks (the condition magma_fwd_new checks). An MTP
// draft's layer keeps f16 caches of its own beside either format (magma_fwd_set_mtp).
int magma_fwd_kv_q8_default(const magma_hparams *hp, uint32_t n_ctx);
void magma_fwd_free(magma_fwd *f);
// Streaming: each MoE block pauses the GPU after its router and its shared expert
// (magma_batch_publish after the router, magma_batch_await after the shared expert), and
// a thread of the forward's own reads the layer's experts not cached into the cache
// (magma_experts_step, magma_experts_read), then lets the GPU go on. The thread waits for each pause by polling the
// forward's fence, so it keeps a CPU core busy while a token runs, and sleeps between tokens. On
// with a cache that does not hold every expert; turned on with one that does, it pauses without
// reading, which prices the pauses alone. MoE blocks are then encoded only by magma_fwd_token, and
// each token's batch must end (magma_batch_end) before the next is encoded. 0, or -1 with the reason.
int magma_fwd_stream(magma_fwd *f, char *err, size_t err_len);
int magma_fwd_streaming(const magma_fwd *f);
// Streaming's read-ahead, on by default with a cache that does not hold every
// expert: each MoE block also runs the next layer's router on its input, and at its pause the
// service thread, once it has released the GPU, reads at most n experts of that guess, the most
// likely of those the cache lacks (magma_experts_prefetch), n at most n_expert_used. With n 0, a
// cache that holds every expert or no streaming, it does nothing. No token may be in flight.
// overran counts the read-aheads that ended with the GPU already waiting at the next pause. It runs
// on every one-token forward, also where the cache misses little: there too the guess hides more
// than its GPU and encoding time cost (measured on Qwen4 at 7.43 GB of slots and Ornith).
// The default is what the SSD reads within a layer's GPU work: a group of reads sent together comes
// back after about 0.24 ms plus 0.18 ms an expert, a layer takes the GPU about 0.75 ms, and a third
// expert holds the next pause (2 beat 1, 3, 4 and 8 on Qwen4 at a
// 4.75 GB cache; on Ornith at 8 GB it was level with 3 and 0.4% to 1.6% ahead of 8).
#define MAGMA_FWD_AHEAD_DEFAULT 2
void magma_fwd_set_ahead(magma_fwd *f, uint32_t n);
// The same for a forward of more tokens: each token guesses as one does, and the
// service reads at most n of the experts the cache lacks from the guesses' union, those more tokens
// name first, keeping the current layer's union. n at most MAGMA_CACHE_MAX_STEP, 0 for none. The
// default measured best on Qwen4 with DFlash: 8 cut the 8K decode from 16.35 to 15.6 ms a
// token on Splash 4e1b206's text and from 19.2 to 18.85 on magma's own, 2, 4 and 16 between them,
// and the 128K one from 19.45 to 16.9; the generation reads about twice from the SSD, of which 23%
// to 40% of the guessed are used. Reading only the guesses two rows name loses most of the gain.
#define MAGMA_FWD_AHEAD_WIDE_DEFAULT 8
void magma_fwd_set_ahead_wide(magma_fwd *f, uint32_t n);
// The read-ahead's fitted guess: a matrices file, one matrix a layer but the last, n_expert rows of
// n_embd bfloat16, each the next layer's router plus a correction fitted on a replay's router inputs. The guess at
// layer il is then matrix il's product with the layer's MoE input in place of the next layer's
// router's: the same cost, more of the next layer's experts named. Only the experts read ahead
// change, never a token. The file starts with MAGMA_AHEAD_FIT_HEADER bytes, little endian: the
// magic "MAGMAAHD", then as u32 the version (MAGMA_AHEAD_FIT_VERSION), the layers, the experts and
// n_embd, then as u64 the model's key, magma_fnv64 of the first MAGMA_AHEAD_FIT_KEY_BYTES bytes of
// layer 1's router. The matrices are copied into one Metal buffer, part of magma_fwd_bytes, so
// call it before the budget is planned. 0, or -1 with the reason in err, the forward unchanged.
#define MAGMA_AHEAD_FIT_HEADER 32
#define MAGMA_AHEAD_FIT_VERSION 1
#define MAGMA_AHEAD_FIT_KEY_BYTES 4096
int magma_fwd_set_ahead_fit(magma_fwd *f, const char *path, char *err, size_t err_len);
// The router values the forward's BF16 copies do not hold exactly: every compute
// layer's F32 router is read from a BF16 copy, rounded to nearest, ties to even, made by
// magma_fwd_new; the weights leave the F32 matrices unmapped (magma_is_copied_router). 0 on these
// models, where the copies give the F32 matrices' logits bit for bit.
uint64_t magma_fwd_router_rounded(const magma_fwd *f);
// Whether a header of such a file is this version's and names these layers, experts, n_embd and
// key. 0, or -1 with the reason in err.
int magma_fwd_ahead_fit_check(const uint8_t header[MAGMA_AHEAD_FIT_HEADER], uint32_t n_layer, uint32_t n_expert,
                              uint32_t n_embd, uint64_t key, char *err, size_t err_len);
uint32_t magma_fwd_ahead(const magma_fwd *f);
uint32_t magma_fwd_ahead_wide(const magma_fwd *f);
uint64_t magma_fwd_ahead_overran(const magma_fwd *f);
// A split pause, on by default while streaming: in a step of n tokens or more, a layer of EXL3
// experts starts on those the cache held as soon as the service has named the missing ones, and
// computes the missing ones after their reads; without it the GPU spins at the pause for the whole
// read. The rows are the same bit for bit: a missed expert's are zeros until its own launches write
// them. A split layer takes a second wait and two launches more, read or no read. Timed on an M1 Pro
// at a budget of 10.4 to 10.5 GB: 2% less time a token at 8K, 4% to 7% at 128K and 256K. 0 for none;
// 1 as 2, since one token's kernels read no list. Call it after magma_fwd_stream, with no token in
// flight.
#define MAGMA_FWD_PAUSE_SPLIT_DEFAULT 2
void magma_fwd_set_pause_split(magma_fwd *f, uint32_t n);
uint32_t magma_fwd_pause_split(const magma_fwd *f);
// The split pauses that read with the GPU at work and the pairs of a token and an expert they left
// for after the reads, since magma_fwd_stream; read with no token in flight.
void magma_fwd_pause_split_stats(const magma_fwd *f, uint64_t *waits, uint64_t *pairs);
// How the service thread waits for a pause while streaming. With
// a negative value, the default, it spins on the fence for the whole wait, a core's worth of CPU a
// token. With 0 or more it sleeps until seconds before the time it expects the GPU to reach the
// pause, learnt per layer from the tokens before, and spins from there, in the time-constraint
// scheduling class, which it leaves when the value turns negative again; where the system refuses
// the class it spins as by default. No token may be in flight. slept counts the waits with a
// sleep, late those of them that woke with the GPU already at its pause, over the seconds between
// the sleeps' timers and their wakes, summed.
#define MAGMA_FWD_PAUSE_SPIN_DEFAULT (-1.0)
void magma_fwd_set_pause_spin(magma_fwd *f, double seconds);
void magma_fwd_pause_stats(const magma_fwd *f, uint64_t *slept, uint64_t *late, double *over);
// After a token's batch has ended: 0, or -1 with the reason in err when a read failed, the token's
// outputs then wrong, or a token failed to encode; the forward refuses later tokens either way.
int magma_fwd_stream_status(magma_fwd *f, char *err, size_t err_len);
// Zeroes the token mixers' states (qwen4exp: and the n-gram block's histories) and hides every
// cached position, so the next token encoded starts a new sequence at position 0. No batch of the
// forward may be in flight.
void magma_fwd_reset(magma_fwd *f);
// The DFlash 2 drafter: with d set, every forward feeds it the rows of the
// layers it captures (magma_dflash_capture: a prompt's micro-batch and a one-token forward
// committed, a step's held), magma_fwd_step_keep its kept count and magma_fwd_reset its reset. NULL
// unsets it. The drafter stays the caller's. 0, or -1 with the reason in err: refused with several
// sequences (magma_fwd_set_seqs).
int magma_fwd_set_dflash(magma_fwd *f, magma_dflash *d, char *err, size_t err_len);
// A check magma_fwd_prompt runs after each micro-batch but the last, given ctx: nonzero stops the
// prompt there (a server's client that hung up). NULL, the default, unsets it.
void magma_fwd_set_stop(magma_fwd *f, int (*stop)(void *ctx), void *ctx);
// The bound output head (output.weight), which the drafter reads.
magma_arg magma_fwd_output_arg(const magma_fwd *f);
// The output head behind its codes (headscreen.h): with s set, the caller's, and top not 0, the head
// of a token, a step or a prompt gives exact only the best top logits of each row, its pick among
// them, the others exact or lower estimates. NULL unsets it. Top 0, the default, or past
// MAGMA_HEADSCREEN_MAX_TOP is the whole head. Neither is called with a forward encoded and not
// waited for, queued ones included.
void magma_fwd_set_screen(magma_fwd *f, magma_headscreen *s);
void magma_fwd_set_top(magma_fwd *f, uint32_t top);
// To be called once the batch of a forward of n_tok tokens has run (a prompt: 1), before its logits
// or picks are read: the rows the screen could not tell are made again whole. Nothing without one.
void magma_fwd_head_settle(magma_fwd *f, uint32_t n_tok);
// Every logit of the last forward made on the CPU, over the screen's: magma_fwd_logits's with row -1,
// else magma_fwd_step_logits's of that row. Nothing when the head was whole.
void magma_fwd_head_whole(magma_fwd *f, int row);
// The position magma_fwd_token encodes next: the positions it encoded since creation, the last
// reset or the last restore.
uint32_t magma_fwd_position(const magma_fwd *f);
// Checkpoints of a sequence encoded with magma_fwd_token, to continue it from an earlier position
// as llama-server does between the turns of a conversation. magma_fwd_save copies the token
// mixers' states (qwen4exp: and the n-gram block's histories) at magma_fwd_position; magma_fwd_restore copies them back and hides the positions
// encoded since, so the next token goes at the saved position. The KV caches are not copied: the
// rows below the saved position stay valid while only later positions are written, that is while
// no reset or other restore comes in between, so a checkpoint is restored at most once and only
// then (refused otherwise, 0 or -1 with the reason in err). With the MTP draft set before
// magma_fwd_checkpoint_new, the draft's cache follows: the save keeps how many of its cells the
// sequence filled and the trunk's state the next draft or prompt starts from. No batch may be in
// flight for either. The save first folds a kept step's tokens into the states, a batch of its own:
// 0, or -1 with the reason in err.
typedef struct magma_fwd_checkpoint magma_fwd_checkpoint;
magma_fwd_checkpoint *magma_fwd_checkpoint_new(const magma_fwd *f);  // NULL when out of memory
void magma_fwd_checkpoint_free(magma_fwd_checkpoint *c);
int magma_fwd_save(magma_fwd *f, magma_fwd_checkpoint *c, char *err, size_t err_len);
int magma_fwd_restore(magma_fwd *f, magma_fwd_checkpoint *c, char *err, size_t err_len);

// Prompt states on disk: what a restorable checkpoint holds and the cache rows
// below its position, written out and read back into a forward of the same model and format, so a
// sequence goes on after a restart or after another sequence. A state is handed over in parts, in
// order. Part 0 is what every position changes: each DeltaNet layer's window then state, by layer;
// qwen4exp's n-gram history; the tokens before the next (MAGMA_PLE_MAX_NGRAM int32); with the MTP
// draft and mtp_has_h, the trunk's state the draft reads (magma_hidden_len floats); qwen4exp's raw
// indexer keys of the incomplete pool before n_pos, by attention layer (none at a pool's start), and
// those of the MTP layer before mtp_done. Part i holds the rows of the positions from (i - 1) *
// MAGMA_FWD_STATE_ROWS up to i * MAGMA_FWD_STATE_ROWS that are below n_pos, which later positions
// leave as they are: each attention layer's, by layer, key rows then value rows (with the 8-bit cache
// the halves of those below kv_f16, then the q8_0 blocks, keys then values) and qwen4exp's pooled
// keys of the whole pools that end there; then the MTP layer's cells below mtp_done the same way, in
// halves. Invariant: a change to this list, to a part's layout or to the rows a part holds raises
// MAGMA_FWD_STATE_VERSION, which a file carries.
#define MAGMA_FWD_STATE_VERSION 3
#define MAGMA_FWD_STATE_ROWS 512
#define MAGMA_FWD_STATE_PAGE 16384  // the parts' rooms are whole pages
typedef struct {
    uint32_t n_pos;     // the sequence's positions held
    uint32_t mtp_done;  // the MTP draft's cells of the sequence, up to n_pos; 0 without the draft
    int mtp_has_h;      // the trunk's state for the draft is held
} magma_fwd_state_pos;
// A part's pieces in memory, in order: the writer reads them, the reader fills them. room is the most
// bytes the part takes at any position, so the parts laid out by their rooms stay in place as the
// sequence grows.
typedef struct {
    uint32_t i;
    uint64_t room;
    const struct iovec *v;
    int n;
} magma_fwd_state_part;
// 0, or -1 to stop.
typedef int (*magma_fwd_state_io)(void *ctx, const magma_fwd_state_part *p);
// The model's key, magma_fnv64 of the first MAGMA_AHEAD_FIT_KEY_BYTES bytes of layer 1's router, which
// ties read-ahead matrices and prompt states to it, and the forward's format a state must match:
// kv_f16 0 with the f16 cache, else the positions the 8-bit cache keeps in halves; mtp 1 with the MTP
// draft set.
uint64_t magma_model_key(const magma_model *m);
uint64_t magma_fwd_model_key(const magma_fwd *f);
// The prompt states' key: magma_fnv64 of the model's key and of magma_fnv64 of the first
// MAGMA_AHEAD_FIT_KEY_BYTES bytes of layer 0's routed gate experts and of the n-gram table (0
// without one). Two quantizations of one model share their routers, so the model's key alone would
// restore one's states on the other (GSQ-RCO's file and another's), as would another table. Fewer
// experts a token than the model's own count make other states: the key then takes both counts too.
// A file magma mix made (MAGMA_MIX_KEY in its metadata) may share layer 0 with the file it came from:
// its key takes every layer's gate experts, their type and first bytes.
uint64_t magma_model_states_key(const magma_model *m);
uint64_t magma_fwd_states_key(const magma_fwd *f);
// The format a state file must match: kv_f16 the halves' positions with the 8-bit cache (0 at f16),
// v4 the values at q4_0's 16 levels (MAGMA_KV_V4), mtp the draft's layer.
void magma_fwd_state_format(const magma_fwd *f, uint32_t *kv_f16, int *v4, int *mtp);
// The position checkpoint c holds; 0, or -1 with the reason when it cannot be restored (fwd.h's
// checkpoint rules), and then nothing is written of it.
int magma_fwd_state_of(const magma_fwd *f, const magma_fwd_checkpoint *c, magma_fwd_state_pos *s, char *err,
                       size_t err_len);
// The parts of s, and the bytes they take on this forward laid out by their rooms: up to the end of
// the last one's pieces. 0 when out of memory.
uint32_t magma_fwd_state_parts(const magma_fwd_state_pos *s);
uint64_t magma_fwd_state_bytes(const magma_fwd *f, const magma_fwd_state_pos *s);
// Hands io checkpoint c's parts in order; c must be restorable. No batch may be in flight. 0, or
// -1 with the reason in err (io's failure: "stopped").
int magma_fwd_state_write(const magma_fwd *f, const magma_fwd_checkpoint *c, magma_fwd_state_io io, void *ctx,
                          char *err, size_t err_len);
// Resets the forward and has io fill the parts of s, then stands at s->n_pos as after a restore:
// the next token goes there, earlier checkpoints are void. No batch may be in flight. 0, or -1
// with the reason in err, the forward then reset.
int magma_fwd_state_read(magma_fwd *f, const magma_fwd_state_pos *s, magma_fwd_state_io io, void *ctx, char *err,
                         size_t err_len);
// Encodes the token mixer of DeltaNet layer il: in holds the layer's normed input and out gets
// the mixer's output, n_embd floats each. The layer's convolution window and delta rule state
// advance by one token when the batch runs. 0, or -1 with the reason in err.
int magma_fwd_deltanet(magma_fwd *f, magma_batch *b, uint32_t il, magma_arg in, magma_arg out, char *err, size_t err_len);
// Encodes the token mixer of attention layer il for the token at position pos (below n_ctx), in
// and out as for magma_fwd_deltanet. The token's key and value enter the layer's cache when the
// batch runs, and it attends to positions 0 to pos. Positions are encoded in order: the call
// makes pos visible to every attention layer at once. 0, or -1 with the reason in err.
int magma_fwd_attention(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, magma_arg in, magma_arg out, char *err,
                      size_t err_len);
// Encodes the MoE block of layer il: in holds its post_attention_norm input and out gets its
// output, n_embd floats each. The routing lands in the forward's own buffer (magma_fwd_routing).
// 0, or -1 with the reason in err.
int magma_fwd_moe(magma_fwd *f, magma_batch *b, uint32_t il, magma_arg in, magma_arg out, char *err, size_t err_len);
// Encodes all of layer il for `token` at position pos: x holds the residual stream entering the
// layer and gets the stream leaving it, n_embd floats (qwen4exp: its hc streams, hc * n_embd
// floats), and must not lie in the forward's scratch, which the layer's intermediates use. The
// token mixer advances as with magma_fwd_deltanet and magma_fwd_attention, positions encoded in order.
// qwen4exp's n-gram layer also advances its convolution history and token history: the host
// decodes the token's table rows into the forward's own buffer, so no batch of the forward may be
// in flight; token matters there only. With predict, and below the last layer, the next layer's
// router also runs on the output (magma_fwd_routing's next); qwen35moe only, qwen4exp's router
// reading a mixer's output. 0, or -1 with the reason in err.
int magma_fwd_layer(magma_fwd *f, magma_batch *b, uint32_t il, uint32_t pos, uint32_t token, magma_arg x, int predict,
                  char *err, size_t err_len);
// Encodes the whole forward of `token` at position pos: its embedding row (decoded on the host,
// qwen4exp's into every stream, so no batch of the forward may be in flight), every layer as
// magma_fwd_layer (predict passed on), the output norm (qwen4exp: the head mixer) and head, and the
// greedy pick. pos must be
// magma_fwd_position: positions are encoded in order from 0, a reset or a restore. The next token's
// n_vocab logits are readable with magma_fwd_logits, and the index of the largest (magma_k_argmax)
// with magma_fwd_best, once the batch has run, until the next token is encoded. The head is encoded
// last and committed only by the batch's end: until then the last forward's logits and a step's
// (magma_fwd_step_logits) stay as they were. 0, or -1 with the reason in err.
int magma_fwd_token(magma_fwd *f, magma_batch *b, uint32_t token, uint32_t pos, int predict, char *err, size_t err_len);
// The queue: the next one-token forward encoded and committed before its token is
// known, so the GPU starts it the moment the host picks the token, with no wait for the host to
// encode. A queued forward's batch begins at a pause the feed releases: the token's row is decoded
// there into io, and qwen4exp's n-gram rows started there; the n-gram block waits for them behind a
// second pause. With the queue on, every one-token forward's head ends with a publish, so
// magma_fwd_queue_wait returns once its logits and pick are written, before the command buffer's end
// wakes anyone. The arithmetic is magma_fwd_token's, bit for bit (magma queuecheck). On or off (the
// default) with no queued forward pending; the first call creates the queue's fence. 0, or -1 with
// the reason in err.
int magma_fwd_set_queue(magma_fwd *f, int on, char *err, size_t err_len);
// Whether magma_fwd_queue may run now: the queue on and no forward pending, no draft (MTP or
// DFlash), no router inputs, no profile, the fences' counters far from their top, and the
// streaming service's ring with room for one more forward.
int magma_fwd_can_queue(const magma_fwd *f);
// Encodes the forward at position pos (magma_fwd_position) for a token the caller feeds later,
// committing its layers as one segment; the head's segment stays open in b: commit it once the
// forward before's logits are no longer read. b must begin after the forward before's batch, whose head the
// caller must commit before this forward's segments. Until the feed or an abort every other entry
// point that encodes, saves or restores fails. 0, or -1 with the reason in err: the forward's
// segments are then released to run on whatever io holds, and the caller must end b and reset.
int magma_fwd_queue(magma_fwd *f, magma_batch *b, uint32_t pos, char *err, size_t err_len);
int magma_fwd_queue_pending(const magma_fwd *f);
// The queued forward's token: once the forward before has published its head (magma_fwd_queue_wait),
// checks the streaming service's ids for that forward, shows the queued position in the mask,
// writes the token's parts and releases the pauses. The pauses are released after a failure too,
// leaving the queued forward's position with garbage: the caller must then reset. 0, or -1 with the
// reason in err.
int magma_fwd_queue_feed(magma_fwd *f, uint32_t token, char *err, size_t err_len);
// Releases a queued forward that will get no token, so its batch can end; the caller must reset.
void magma_fwd_queue_abort(magma_fwd *f);
// With the queue on, waits for the last fed or encoded forward's head in b, committed: blocks
// through the segments before it, then spins on its publish. Its logits and pick are then readable,
// with b still running its last dispatches. 0, or -1 with the reason in err when b ended without the
// publish (a failure).
int magma_fwd_queue_wait(magma_fwd *f, magma_batch *b, char *err, size_t err_len);
// magma_fwd_queue_wait's counts since the open: its calls, those that slept before spinning, those
// whose sleep ended after the publish (each a GPU idle the length of the overshoot), the seconds spent
// spinning, and the seconds the sleeps ended after their timers, summed.
void magma_fwd_queue_stats(const magma_fwd *f, uint64_t *waits, uint64_t *slept, uint64_t *late, double *spun,
                          double *over);
const float *magma_fwd_logits(const magma_fwd *f);
uint32_t magma_fwd_best(const magma_fwd *f);
// The output head's input for magma_fwd_token's token, n_embd floats: the vector the output matrix
// multiplies into the logits (qwen35moe: after the output norm; qwen4exp: the head mixer's output);
// readable as magma_fwd_logits.
const float *magma_fwd_head_input(const magma_fwd *f);
// The MTP draft's h for the position after magma_fwd_token's token, magma_hidden_len floats:
// qwen35moe's hidden state after the output norm, qwen4exp's hc streams before the head mixer;
// readable as magma_fwd_logits.
const float *magma_fwd_hidden(const magma_fwd *f);
// The same for token t of the last prompt micro-batch (magma_fwd_prompt), with the MTP draft set: the
// state its cache cell of the next position is written from, for checks. Valid until the next call
// that encodes; NULL without the draft or when t is not of that micro-batch, and for qwen4exp
// unless the forward holds the prompt's scratch (magma_fwd_hold_prompt), as its rows sit there.
const float *magma_fwd_prompt_hidden(const magma_fwd *f, uint32_t t);
// The same for token t of the last step's kept tokens (magma_fwd_steps, magma_fwd_step_keep): the state
// the draft's cell of the next position is written from, for checks. Valid until the next call that
// encodes; NULL when the last forward was no step or t is not one of its kept tokens.
const float *magma_fwd_step_hidden(const magma_fwd *f, uint32_t t);

// The MTP draft, llama.cpp's graph_mtp for qwen35moe and qwen4exp. magma_fwd_set_mtp
// copies the MTP layer's tensors into a buffer of their own (every expert: no cache, no streaming
// pause) and allocates its KV cache (qwen4exp: and its indexer's), mask and outputs, counted in
// magma_fwd_bytes; once, 0 after the first. From then on magma_fwd_prompt also writes the draft's
// cache cells of the prompt's positions. 0, or -1 with the reason in err (no single MTP layer, a
// tensor of it left unbound).
int magma_fwd_set_mtp(magma_fwd *f, char *err, size_t err_len);
// Encodes the draft of the token after `token`, which sits at pos: h is the trunk's hidden state of
// position pos - 1 (magma_fwd_hidden after that token, or a chained draft's magma_fwd_mtp_hidden; NULL
// for zeros, position 0), magma_hidden_len floats copied now, so the batch that wrote it must have
// ended; no batch in flight may read the draft's inputs, which the host writes now. The draft's KV
// cache is its own: the call writes cell pos and shows cells 0 to pos, so each position before must
// have had its call, and a call at an earlier position rewinds. Since h is the caller's, the cells
// magma_fwd_mtp_next counts as the sequence's end before pos. It shares the trunk's scratch, whose
// intermediates (magma_fwd_read_node) it overwrites. Once the batch has run, the logits of the
// draft head's rows (magma_fwd_set_mtp_head, n_vocab by default), their argmax and the draft's own
// state (magma_fwd_mtp_hidden, a chained draft's h, magma_hidden_len floats) are readable until the
// next call. Not while profiling. 0, or -1 with the reason in err.
int magma_fwd_mtp(magma_fwd *f, magma_batch *b, const float *h, uint32_t token, uint32_t pos, char *err, size_t err_len);
// The draft of the sequence's next position: `token` is the pick that goes at magma_fwd_position,
// and the call encodes the draft of the token after it, as magma_fwd_mtp would with h the trunk's
// state of the position before, wherever the last forward left it (magma_fwd_token, a prompt, a
// restore, or the last kept token of a step). The draft's cells of a kept step's tokens after its
// first, which no draft wrote, are written first from the step's own states. Each position before
// must have its cell: from a prompt, this call, or a kept step after it; the MTP draft set before
// the first position. Before the next forward; the outputs as magma_fwd_mtp's. 0, or -1 with the
// reason in err (a step not kept yet, positions without their cell).
int magma_fwd_mtp_next(magma_fwd *f, magma_batch *b, uint32_t token, char *err, size_t err_len);
// Writes the draft's cells that a kept step's tokens after the first left, in a batch of its own,
// so the cache holds every position encoded, as a prompt does before its first batch; then a
// checkpoint saved holds them all. No batch may be in flight; 0 without the MTP draft or position.
// 0, or -1 with the reason in err.
int magma_fwd_mtp_sync(magma_fwd *f, char *err, size_t err_len);
const float *magma_fwd_mtp_logits(const magma_fwd *f);
uint32_t magma_fwd_mtp_best(const magma_fwd *f);
// The draft head: the output matrix's first rows only, so the draft can propose
// tokens 0 to rows - 1 and reads that share of the matrix; low ids are the frequent ones. rows of
// 1 to n_vocab, n_vocab after magma_fwd_set_mtp. 0, or -1 with the reason in err.
int magma_fwd_set_mtp_head(magma_fwd *f, uint32_t rows, char *err, size_t err_len);
uint32_t magma_fwd_mtp_head(const magma_fwd *f);
// The MTP layer's bytes on the GPU (its weights, cache and buffers; part of magma_fwd_bytes), 0 unset.
uint64_t magma_fwd_mtp_bytes(const magma_fwd *f);
// The last draft's top probability for a floor, as upstream's: the softmax of the head's 10 largest
// logits at the first of them, on the host.
double magma_fwd_mtp_confidence(const magma_fwd *f);
const float *magma_fwd_mtp_hidden(const magma_fwd *f);

// Speculative steps: magma_fwd_steps encodes n tokens at positions pos to
// pos + n - 1 in one forward, each token's logits and greedy pick bit for bit those of the same
// tokens encoded one by one with magma_fwd_token, readable with magma_fwd_step_logits and
// magma_fwd_step_best (t from 0) once the batch has run, until the next forward. magma_fwd_step_keep
// then keeps the first k: the position becomes pos + k and the token mixers' states those after
// token k - 1, without copies; until it is called the step is wholly kept. A step needs
// magma_fwd_set_step, which resets the forward and gives every DeltaNet layer tapes of n rows of
// a step's inputs (Qwen4 at 8 tokens 0.53 MB a layer), the next launch folding
// the kept ones into the window and state first, and refuses router inputs, n outside 2 to
// magma_fwd_max_step and (qwen4exp) a step longer than the n-gram convolution's window, from which
// magma_fwd_step_keep rebuilds the kept tokens' window and n-gram history on the host. Streaming loads the union of the tokens' experts at each layer's
// pause, with no read-ahead. The batch and position rules are magma_fwd_token's. 0, or -1
// with the reason in err.
#define MAGMA_FWD_MAX_STEP MAGMA_CACHE_STEP_TOKENS
// While streaming, the service counts the experts of each layer of a step by how many of its
// tokens use them (share[k], k from 1 to MAGMA_FWD_MAX_STEP), with those layer steps and their
// tokens summed (what a kernel decoding a shared expert once would save). Read it
// with no token in flight.
void magma_fwd_step_share(const magma_fwd *f, uint64_t share[MAGMA_FWD_MAX_STEP + 1], uint64_t *layers,
                          uint64_t *tokens);
int magma_fwd_set_step(magma_fwd *f, uint32_t n, char *err, size_t err_len);
uint32_t magma_fwd_max_step(const magma_fwd *f);
int magma_fwd_steps(magma_fwd *f, magma_batch *b, const uint32_t *tokens, uint32_t n, uint32_t pos, char *err,
                  size_t err_len);
const float *magma_fwd_step_logits(const magma_fwd *f, uint32_t t);
uint32_t magma_fwd_step_best(const magma_fwd *f, uint32_t t);
int magma_fwd_step_keep(magma_fwd *f, uint32_t k, char *err, size_t err_len);

// Several sequences: magma_fwd_set_seqs gives the forward n of them, each with its
// own token mixer states, KV and indexer caches, mask, position and n-gram history (one sequence's
// magma_fwd_bytes more each), the first the forward's until then, the others reset; n 1 frees the
// others. Every call but magma_fwd_seqs_step works on the selected sequence (magma_fwd_select, 0
// first), as on a forward of its own: its prompt, tokens, reset, checkpoints (valid on that sequence
// only) and states. magma_fwd_seqs_step encodes one token of each of n sequences seqs[0..n), n from 2
// to magma_fwd_seqs and none twice, tokens[t] at its sequence's position, in one forward: the dense
// products (the mixers' projections included) and the routed experts once for the n tokens, as a
// step's, the rest of each token's mixers (convolution, delta rule, indexer, attention) alone on its
// own sequence's states and caches, as its own one-token forward's. Each token's logits and greedy pick,
// readable with magma_fwd_step_logits and magma_fwd_step_best (t from 0) once the batch has run until
// the next forward, are those of magma_fwd_token on its sequence alone, bit for bit in the exact mode
// (magma_fwd_set_fast), and each sequence's position advances by one. A draft keeps one sequence's
// rows: several sequences are refused with the MTP draft, a drafter or steps of more than one token,
// and those then refused; magma_fwd_seqs_step also refuses router inputs and a profile. The selection
// stays. The batch rules are magma_fwd_token's. 0, or -1 with the reason in err; a failed step leaves
// each position and history as it was.
#define MAGMA_FWD_MAX_SEQS 4
int magma_fwd_set_seqs(magma_fwd *f, uint32_t n, char *err, size_t err_len);
uint32_t magma_fwd_seqs(const magma_fwd *f);
int magma_fwd_select(magma_fwd *f, uint32_t s, char *err, size_t err_len);
uint32_t magma_fwd_selected(const magma_fwd *f);
int magma_fwd_seqs_step(magma_fwd *f, magma_batch *b, const uint32_t *seqs, const uint32_t *tokens, uint32_t n,
                        char *err, size_t err_len);

// The batched prompt: the n tokens at positions pos to pos + n - 1 computed
// together, MAGMA_FWD_UBATCH at a time, each batch of its own committed and waited for here, with
// matrix products instead of matrix-vector ones. It leaves what n calls of magma_fwd_token would
// leave, up to the f16 rounding of the products: the states, the cache rows, the position, and
// the last token's logits and greedy pick (magma_fwd_logits, magma_fwd_best). The model's last layer
// writes every token's cache cells but computes the rest for the prompt's last rows alone, at most
// MAGMA_FWD_ATTN_ROWS, unless the MTP draft or kept inputs read them all. pos must be
// magma_fwd_position and pos + n at most n_ctx. With a cache that lacks experts, each MoE layer sends
// its routes back to the CPU, which loads the union of the batch's experts without replacing any
// cached one (magma_experts_admit, magma_experts_stage), so a batch waits for the GPU once per layer;
// the experts without a cache slot go through two sets of staging slots in turn, read while the
// GPU works from the other set, and from a prompt's second micro-batch on each layer's are read
// ahead of its routes, guessed from the micro-batch before. From the micro-batch
// after one in which a layer needed a second staging round the sets hold twice their slots, lent
// by the cache, which has them back, free, when the call returns (magma_experts_lend).
// Refused without the expert cache or while recording router inputs: those go one token at
// a time. With the MTP draft set (magma_fwd_set_mtp), each micro-batch
// also writes the draft's cache cells of its positions, from the trunk's states the draft reads
// (magma_fwd_hidden's), so the first draft can follow the prompt; each position before the prompt
// must have its cell (as magma_fwd_mtp_next asks), and a prompt is refused while profiling. While
// profiling, each micro-batch is cut into the segments
// a token's profile has, staging rounds into the MoE block's, and their GPU times add up in
// magma_fwd_prompt_times. No batch of the forward may be in flight. 0; 1 when the stop check
// (magma_fwd_set_stop) ended it after a micro-batch, the forward then holding the tokens before
// magma_fwd_position as after a shorter prompt; or -1
// with the reason in err; after a failure the forward is reset (magma_fwd_reset), since a batch that
// failed may have advanced part of the states.
#define MAGMA_FWD_UBATCH 2048  // Splash's prefill chunk, four times llama.cpp's default micro-batch; the prompt's scratch and `magma overhead`'s prompt scale with it
// qwen4exp's micro-batches a prompt with a cache that lacks experts runs together layer by layer,
// so each layer's experts are read once for all of them (Splash 4e1b206's
// kPrefillGroupChunks). The micro-batches past the first carry their state in an area the expert
// cache lends for the prompt (magma_experts_lend_area), about 112 MiB each at Qwen4's shapes.
#define MAGMA_FWD_GROUP 4
// The most queries a micro-batch's attention takes at once: past it the indexer's scores, the masks
// and the index lists go in chunks of balanced rows, so the scratch growing with the context holds
// a chunk's rows, not the micro-batch's.
#define MAGMA_FWD_ATTN_ROWS 512
int magma_fwd_prompt(magma_fwd *f, const uint32_t *tokens, uint32_t n, uint32_t pos, char *err, size_t err_len);

// How many of a layer's n guessed experts a micro-batch of n_tok tokens reads ahead of its routes:
// routes holds each one's routes in the micro-batch before, of n_tok_before tokens, most routed
// first. None unless the guess fills a staging set of n_set slots: a layer that staged fewer reads
// them in one round under the GPU's work on its cached experts, where a read ahead only adds the
// reads the routes do not confirm (Ornith at an 8 GB cache, prompts of 1,100 and 1,280 tokens: 1.1%
// to 1.5% slower with it). Of a full guess the ones taken are those expected to be routed at least
// once, routes * n_tok >= n_tok_before: a read ahead takes the same time whatever the batch's size
// while the GPU's work under it shrinks with the tokens, and a prompt's short last micro-batch
// used 75 of 1,280 guesses read for it.
uint32_t magma_fwd_guess_take(const uint32_t *routes, uint32_t n, uint32_t n_set, uint32_t n_tok,
                              uint32_t n_tok_before);

// The token mixer state of layer il as the last batch left it, for checks: a DeltaNet layer's
// convolution window and delta rule state (f32), an attention layer's key and value cache rows
// below magma_fwd_position (f16 in k and v, or with the 8-bit KV cache q8_0 blocks in kq and vq,
// 34 bytes for 32 values), NULL and 0 for what the layer does not have; il n_layer, with
// the MTP draft set, the draft's key and value cells below magma_fwd_position as the last draft
// or prompt that wrote each left it. A kept step's tokens are first folded into the DeltaNet
// states, a batch of its own, no batch in flight. 0, or -1 with the reason in err (il out of
// range, or the fold failed).
typedef struct {
    const float *conv, *state;
    uint64_t conv_n, state_n;  // values
    const _Float16 *k, *v;
    const uint8_t *kq, *vq;
    uint64_t kv_n;             // values of each
} magma_fwd_mixer;
int magma_fwd_mixer_state(magma_fwd *f, uint32_t il, magma_fwd_mixer *s, char *err, size_t err_len);

// qwen4exp's sparse attention as the last batch left attention layer il, for
// checks: the indexer's raw keys of the last n_raw positions below magma_fwd_position, position p's
// in row p % raw_rows of raw (so rows 0 to n_raw - 1 are filled), and the pooled keys of its whole
// pools (f16, idx_head_dim values each), and, when the last position encoded was encoded sparse (pos),
// that token's indexer query heads after norm and rotary (f32, idx_n_head * idx_head_dim), its
// n_pool pool scores and the n_list entries of its list of the cells it sees (in order, then -1).
// pos is UINT32_MAX, and the last three NULL, when it was dense. il n_layer, with the MTP draft set,
// gives the draft's raw and pooled keys below magma_fwd_position as its cells' writers left them,
// pos UINT32_MAX. 0, or -1 when il is not an attention layer of a qwen4exp forward.
typedef struct {
    const _Float16 *raw, *pooled;
    const float *q, *score;
    const int32_t *list;
    uint32_t raw_rows, n_raw, n_pool, n_list, pos;
} magma_fwd_qsa;
int magma_fwd_qsa_state(const magma_fwd *f, uint32_t il, magma_fwd_qsa *s);
// qwen4exp's n-gram block as the last batch left it, for checks: its convolution's history (f32,
// conv_n values, oldest position first) and the tokens before the next (n_prev, oldest first, -1
// for none). 0, or -1 when the forward has no n-gram block.
typedef struct {
    const float *conv;
    uint64_t conv_n;
    const int32_t *prev;
    uint32_t n_prev;
} magma_fwd_ngram;
int magma_fwd_ngram_state(const magma_fwd *f, magma_fwd_ngram *s);
// For checks, after a reset and before a prompt of n tokens: 4.0 in every value of every attention
// layer's cache rows below n (keys, values, qwen4exp's indexer raw keys held and whole pools), which a
// reset keeps, so a prompt that leaves one unwritten shows in its states and outputs instead of
// reading an earlier run's row. No batch of the forward may be in flight; n above the context does
// nothing.
void magma_fwd_poison_caches(magma_fwd *f, uint32_t n);
// Dense attention at every length (0 at creation), qwen4exp's indexer then still filling its
// caches: the gap to the sparse forward is what the selection changes, for checks. Its prompt
// chunks take mask rows over the whole context, which the forward then allocates
// (outside dense mode they stop at the first sparse position's blocks), part of magma_fwd_bytes from
// then on; no batch of the forward may be in flight. 0, or -1 with the reason in err: the 8-bit KV
// cache, whose halves stop before the first sparse position, or no memory for the rows.
int magma_fwd_set_dense(magma_fwd *f, int dense, char *err, size_t err_len);
// The fast mode (0 at creation): the decode's dense products of the types
// the register tile takes (magma_k_matmul_rt_has) through it at every step size, the rest through
// the matrix-vector kernels; and in a step of more tokens the experts magma_k_moe_runs_has takes decoded
// once for the tokens that share them. Both sum in another order, so a row equals the plain decode's only
// to the rounding, and with such experts another step size's too. No batch of the forward may be in flight.
void magma_fwd_set_fast(magma_fwd *f, int fast);
int magma_fwd_fast(const magma_fwd *f);

// Command buffers per token (MAGMA_FWD_SPLIT_DEFAULT at creation; 0: one): with layers > 0,
// magma_fwd_token closes a batch segment (magma_batch_flush) after 1 layer, then after segments of 2,
// 4 and so on, doubling up to `layers` layers each, the last segment ending with the head (a queued
// forward, magma_fwd_queue, closes one segment after its last layer, its head alone after it); the GPU
// starts on the first layer while the CPU encodes the rest, each next segment while the GPU runs
// one half its length. Profiling, which closes its own segments, overrides it. The cap is the
// fastest of magma speed's sweep, with equal segments, on the M1 Pro: past about 5
// command buffers per token the GPU idled between them, and with 20 or more a token took over
// twice as long. The doubling start took Qwen4's GPU start from 2.6 to 3.0 ms
// after the step's start to 0.2 to 0.5; a cap of 16 instead of 8 measured the same.
#define MAGMA_FWD_SPLIT_DEFAULT 8
void magma_fwd_set_split(magma_fwd *f, uint32_t layers);

// Profiling (off at creation): with it on, magma_fwd_layer closes a batch segment (magma_batch_flush)
// after its token mixer, the attn_norm and residual sum included, and another after its MoE block,
// post_attention_norm, residual sum and predictor included; magma_fwd_token's output norm, head and
// greedy pick are the segment left for the batch's end. An attention mixer is cut further: the
// attn_norm with qwen4exp's indexer (indexer), the projections with rotary and the cache writes
// (attention), the flash attention alone (flash), then the gate, output projection and residual
// sum (attention again).
// magma_fwd_segments gives the kind of each segment of the last token encoded, in batch order.
typedef enum {
    MAGMA_SEG_DELTANET,
    MAGMA_SEG_INDEXER,
    MAGMA_SEG_ATTENTION,
    MAGMA_SEG_FLASH,
    MAGMA_SEG_MOE,
    MAGMA_SEG_HEAD,
    MAGMA_SEG_N
} magma_fwd_seg;
void magma_fwd_set_profile(magma_fwd *f, int on);
const magma_fwd_seg *magma_fwd_segments(const magma_fwd *f, uint32_t *n);
// The batched prompts' times in seconds, summed over their micro-batches since the last
// magma_fwd_prompt_times, which zeroes them: prep, the host's writes before a group's first layer
// is encoded (the masks, the decoding of the embedding rows, and the copies
// of the experts the cache moves to lend its slots, magma_experts_lend); encode, the rest of its
// encoding, staging waits and reads and qwen4exp's n-gram rows included;
// read, the part of encode spent reading experts from the file, and read_ahead, the part of read
// spent on the layers' guesses, the GPU running the layer's routes meanwhile, and admit, the part of
// read spent in the cache's admission of a layer's experts (magma_experts_admit), which reads the
// admitted experts with the batch ended and the GPU idle, admitted of them;
// ahead, the part of encode waiting for qwen4exp's n-gram rows at the n-gram layer, the GPU
// running the layers before, their read begun with the group before's n-gram layer or, for the
// first group, before the cache lends its slots; wait, the host's in ending its batches; queued,
// from each batch's first commit to its start on the GPU; woke, from each batch's end on the GPU to
// the host's return from waiting for it; span, the GPU's, from its first command
// buffer's start to its last one's end, gaps included; gaps, the part of span between command
// buffers, the GPU idle; between, from each batch's end to the next one's start in the same
// prompt, the GPU idle while the host reads the routes, admits and stages experts and encodes, and
// starts, the part of between at group starts; batches, how many batches ended; group_layers, the
// MoE layers run over a group of more than one micro-batch, and group_rounds, those of them whose
// missing experts exceeded a staging set, read then in more than one round; gpu, each
// segment kind's GPU time, filled only by micro-batches run while profiling.
typedef struct {
    double prep, encode, read, read_ahead, admit, ahead, wait, queued, woke, span, gaps, between, starts,
        gpu[MAGMA_SEG_N];
    uint32_t batches, admitted, group_layers, group_rounds;
} magma_fwd_prompt_time;
void magma_fwd_prompt_times(magma_fwd *f, magma_fwd_prompt_time *t);

// The host's waits for qwen4exp's n-gram rows in one-token steps (ple_wait), since the forward
// opened: their count, total and longest, in seconds. The GPU idles for at most that time: it
// runs the layers before the rows' while the host waits.
typedef struct {
    uint64_t n;
    double t, longest;
} magma_fwd_ple_time;
magma_fwd_ple_time magma_fwd_ple_waits(const magma_fwd *f);

// The intermediates of the last layer encoded with magma_fwd_layer, named as the reference traces
// them, n_embd floats each: readable once its batch has run, until the next layer is encoded.
// qwen4exp's names after the slash; it has no attn_residual, its residual being hc streams.
typedef enum {
    MAGMA_FWD_ATTN_NORM,      // attn_norm / hc_mixed
    MAGMA_FWD_MIX,            // linear_attn_out or attn_output
    MAGMA_FWD_ATTN_RESIDUAL,  // attn_residual / unused
    MAGMA_FWD_POST_NORM,      // attn_post_norm / hc_mixed#2
    MAGMA_FWD_FFN,            // ffn_out
    MAGMA_FWD_N_NODES
} magma_fwd_node;
const float *magma_fwd_read_node(const magma_fwd *f, magma_fwd_node node);

// Layer il's routing, readable once the batch with its MoE block has run: the n_expert_used
// expert ids, highest weight first, and their weights (magma_k_route's); next, the ids the next
// layer's router gives on this layer's output, when magma_fwd_layer ran with predict below the
// last layer, else NULL. All NULL before the layer's first MoE block. il n_layer is the MTP
// layer's, set by its last draft (magma_fwd_mtp, magma_fwd_mtp_next).
typedef struct {
    const int32_t *ids;
    const float *weights;
    const int32_t *next;
} magma_fwd_route;
magma_fwd_route magma_fwd_routing(const magma_fwd *f, uint32_t il);
// Writes layer il's routing as one line of the route trace: "route <pos> <il> ids=<ids>
// weights=<weights> next=<ids, or - without a prediction>", comma-separated, highest weight
// first. Nothing for a layer not yet routed; write errors stay in out's error flag.
void magma_fwd_write_route(const magma_fwd *f, uint32_t pos, uint32_t il, FILE *out);
// Router inputs (off at creation): with it on, magma_fwd_layer also writes its MoE block's input,
// the post_attention_norm output, as f16 to layer il's slot, n_embd halves readable with
// magma_fwd_router_input once the batch has run, until the layer is next encoded with it on. NULL
// for a layer outside the model.
void magma_fwd_set_router_inputs(magma_fwd *f, int on);
const _Float16 *magma_fwd_router_input(const magma_fwd *f, uint32_t il);
// The same for the batched prompt (off at creation): each magma_fwd_prompt call from here on keeps
// the MoE block's input of its tokens 0, every, 2 * every and on, at most rows of them a call, a
// longer call refused, and the routes of all its tokens. The buffers, n_layer * rows * n_embd halves
// and n_layer * rows * every * n_expert_used ids, are not in magma_fwd_bytes. 0, or -1 with the reason
// in err.
int magma_fwd_keep_prompt_inputs(magma_fwd *f, uint32_t every, uint32_t rows, char *err, size_t err_len);
// Layer il's kept rows of the last prompt, one after another, as f16.
const _Float16 *magma_fwd_prompt_inputs(const magma_fwd *f, uint32_t il);
// Layer il's experts of the last prompt's tokens, n_expert_used ids a token, highest weight first.
const int32_t *magma_fwd_prompt_routes(const magma_fwd *f, uint32_t il);

#endif
