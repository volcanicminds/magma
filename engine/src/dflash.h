// The DFlash 2 drafter's interface. The draft vocabularies and the acceptance model it declares follow
// Splash 9673ab7 (github.com/paperniuk/splash, Apache-2.0, runtime/model/QwenHybridLayout.hpp and
// VerifyBudget), written here in C and refitted at another interval.
#ifndef MAGMA_DFLASH_H
#define MAGMA_DFLASH_H

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"
#include "gpu.h"
#include "kargs.h"  // MAGMA_DF_BLOCK, MAGMA_DF_HEAD
#include "model.h"

// The DFlash 2 block drafter, a GGUF of architecture "dflash2" that dfconvert.h
// writes from a release's checkpoint. It drafts MAGMA_DF_BLOCK - 1
// tokens at once from the target's own states: the mixer input of a few target layers (the
// hyper-connections' mix before the attention or DeltaNet block) at every position the target
// computes, projected (fc) and normed into one context row a position, whose keys and values each of
// the drafter's layers caches in a ring of `window` slots. A draft is one forward of MAGMA_DF_BLOCK
// rows, the anchor (the target's last pick, not yet in the context) and mask tokens, through the
// target's token table and output head; its proposals are the greedy chain of the candidate
// selector (the top MAGMA_DF_TOP logits a row rescored by the codebooks' edge from the token
// before).
//
// Positions: the context holds the positions [first, n_ctx). The target's forward feeds it through
// magma_dflash_capture: a prompt's micro-batch and a one-token forward are committed as they run,
// a step's rows (magma_fwd_steps) once magma_dflash_keep names how many of them stay, at the next
// capture or draft. A forward at a position other than n_ctx moves the context there: back
// (a shorter cache) keeps the positions still in the ring, ahead leaves a gap, and the drafter then
// sees fewer positions but stays correct.
typedef struct magma_dflash magma_dflash;

#define MAGMA_DF_CAPTURES 5  // target layers read
#define MAGMA_DF_TOP 16      // candidates a row (selector_top_k)

// Opens path for the target m, whose output head (out_arg, the bound output.weight) and token
// table it reads: checks the drafter's shape against the target's (width, vocabulary, captured
// layers) and maps its projections for the GPU, its codebooks for the host only. NULL with the
// reason in err.
magma_dflash *magma_dflash_open(magma_gpu *gpu, const char *path, const magma_model *m, magma_arg out_arg, char *err,
                                size_t err_len);
void magma_dflash_close(magma_dflash *d);
// Whether path is a drafter whose shape fits the target m, without a GPU: the open's own check of the
// hyperparameters. 0, or -1 with the reason in err.
int magma_dflash_fits(const char *path, const magma_model *m, char *err, size_t err_len);
// magma serve's warm window: locks the drafter's projections in memory (mlock), the
// range its budget counts, or unlocks them with on 0; the codebooks, read on the host a row at a time
// and outside the budget, are left to the system. Returns the bytes locked
// (0 when unlocking or already as asked), or -1 with the reason in err and nothing locked.
int64_t magma_dflash_hold(magma_dflash *d, int on, char *err, size_t err_len);
// Bytes the drafter holds on the GPU: its mapped projections and its buffers.
uint64_t magma_dflash_bytes(const magma_dflash *d);
// Empties the context (a forward reset).
void magma_dflash_reset(magma_dflash *d);
// Prompt rows at positions before from are not committed: the caller promises no draft will see
// them (from at most the prompt's end minus the window). 0 by default.
void magma_dflash_skip_before(magma_dflash *d, uint32_t from);
// Encodes the capture of layer il's mixer input h, n_tok rows at pos onward, into b: nothing when
// il is not a captured layer. prompt: the rows are committed now (a prompt's micro-batch or a
// one-token forward), else held for magma_dflash_keep. A prompt's group of micro-batches
// (MAGMA_FWD_GROUP) is captured layer by layer: unit is the micro-batch's place in it, the units
// in order at each layer, each one's rows the ones after the unit before's; acc holds the unit's
// captures' sum, n_tok rows of n_embd floats no one else writes from its first captured layer to
// its last, or NULL for the drafter's own, which unit 0 and a step use. 0, or -1 with the reason
// in err.
int magma_dflash_capture(magma_dflash *d, magma_batch *b, uint32_t il, magma_arg h, uint32_t pos, uint32_t n_tok,
                         int prompt, uint32_t unit, const magma_arg *acc, char *err, size_t err_len);
// The first layer whose mixer input the drafter captures.
uint32_t magma_dflash_first_layer(const magma_dflash *d);
// The first n rows of the last step stay (magma_fwd_step_keep); all of them until this is called.
void magma_dflash_keep(magma_dflash *d, uint32_t n);
// A draft's vocabulary: the tokens below lead and those from trail to the end, or, with listed
// set, the drafter's listed tokens (magma_dflash_listed; lead and trail are then not read). The
// whole one is {n_vocab, n_vocab}. A draft over a subset computes the head's rows of its tokens
// only, the same values as the whole head's, and proposes from them alone.
typedef struct {
    uint32_t lead, trail;
    int listed;
} magma_df_vocab;
#define MAGMA_DF_VOCAB_WINDOW 64  // the anchor and the tokens before it a subset must hold
// The drafter's subsets, narrowest first: how many, at most 3, and the i-th, the whole vocabulary
// for i from their count on. On Qwen's 248,320 tokens they are Splash 9673ab7's narrow range, the
// listed tokens and Splash's wider range.
uint32_t magma_dflash_subsets(const magma_dflash *d);
magma_df_vocab magma_dflash_subset(const magma_dflash *d, uint32_t i);
// The listed tokens, ascending: those of the target's vocabulary with no letter of a script other
// than Latin (magma_tok_latin), 57.7% of Qwen's. Text in a Latin alphabet other than English has
// about a fifth of its tokens above both of Splash's ranges, and its drafts read these rows in
// place of the whole head's. NULL and 0 without subsets.
const uint32_t *magma_dflash_listed(const magma_dflash *d, uint32_t *n);
// With on 0 magma_dflash_vocab passes the listed subset by and the rule is the two ranges' alone
// (--draft-ranges, to measure the list against them); with 1, the default, it reads it again.
void magma_dflash_use_listed(magma_dflash *d, int on);
// The vocabulary of a draft after anchor, before[0..n) the tokens before it, as magma_dflash_subset's
// index: the narrowest subset that holds the anchor and the last MAGMA_DF_VOCAB_WINDOW - 1 tokens
// before it, else the whole vocabulary (Splash's DFlashDraft::vocabulary).
uint32_t magma_dflash_vocab(const magma_dflash *d, const uint32_t *before, uint32_t n, uint32_t anchor);
// Encodes into b the commit of the rows held, then a draft for anchor at pos (the position after the
// last one the target computed) over the vocabulary v. After the batch ran, magma_dflash_propose
// reads it. 0, or -1.
int magma_dflash_draft(magma_dflash *d, magma_batch *b, uint32_t anchor, uint32_t pos, magma_df_vocab v, char *err,
                       size_t err_len);
// The text a draft goes on from: before[0..n) and the anchor. Given before a proposal, the chain weighs
// what followed the same tokens earlier in it (magma_dflash_chain); its part shared with the text given
// last is kept, so a token more costs its own work and a comparison of the rest. 0, or -1.
int magma_dflash_text(magma_dflash *d, const uint32_t *before, uint32_t n, uint32_t anchor, char *err, size_t err_len);
// What that text's own past goes on with, in place of a draft (magma_draft_copy).
uint32_t magma_dflash_copy(const magma_dflash *d, uint32_t near, uint32_t need, uint32_t most, uint32_t *out);
// The draft's proposals, the selector's chain from the anchor (magma_dflash_draw): MAGMA_DF_BLOCK - 1 tokens,
// out[i] for position pos + 1 + i, and when est is not NULL est[i] the chance the target takes
// out[0..i] by the acceptance model (magma_dflash_model). Returns how many it wrote.
uint32_t magma_dflash_propose(magma_dflash *d, uint32_t *out, float *est);
// How the target draws the tokens at a temperature: the noise of magma_sample_noise under key.
typedef struct {
    uint64_t key;
    float temp;
} magma_df_draw;
// From the next proposal on, the tokens are drawn by w's noise and the chain proposes with it
// (magma_dflash_pick); NULL: they are the likeliest, or drawn by noise the drafter does not know,
// and the chain is greedy. The acceptance model starts afresh when the two ways change, a pick's
// chance having another meaning in each.
void magma_dflash_draw(magma_dflash *d, const magma_df_draw *w);
// The candidate proposed for position pos among n (at least 1) of these scores, as its index: the
// best score (ties to the first), or with w the largest of the score over the temperature, sharpened,
// plus the noise the target's own draw adds to the same token there. share, when not NULL, gets
// how sure the pick is, a softmax share of the scores compared.
uint32_t magma_dflash_pick(const float *score, const uint32_t *id, uint32_t n, const magma_df_draw *w, uint64_t pos,
                           double *share);
// The acceptance model, Splash 9673ab7's (runtime/model/VerifyBudget): a proposal's own chance at
// draft row p is sigmoid(t[0] logit(q) + t[1 + p]), q its softmax share of the row's rescored
// candidates, and the chain's through a row the product of its own along the chain. It starts at
// Splash's prior, t = {0.7, 0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45} (kPrior, fitted on its
// logged cycles); MAGMA_DF_BLOCK values.
const double *magma_dflash_model(const magma_dflash *d);
// The target's verdict on the last proposal's first n tokens: the first `taken` taken, the rest
// (at most one) not. Every 16 calls (Splash's are 64) the model is refitted to the last 4,096 labels
// under a prior centred on its start; returns 1 then, else 0.
int magma_dflash_observe(magma_dflash *d, uint32_t n, uint32_t taken);
// The last proposal's top MAGMA_DF_TOP candidates at out[i]'s position, by logit (then lower id),
// before the edge's rescoring: the candidates a tree of drafts would branch on.
const uint32_t *magma_dflash_top(const magma_dflash *d, uint32_t i);
// That chain over any logits and selector rows laid out as a draft over v's ([MAGMA_DF_BLOCK - 1]
// rows of v.lead logits, the tokens below it, then as many rows of the tokens from v.trail; with
// the whole vocabulary [MAGMA_DF_BLOCK - 1][n_vocab]; with the listed tokens as many rows of
// theirs, in the list's order; the selector's [..][sel_rank]): each row's
// top MAGMA_DF_TOP (by value, then lower id) rescored by the codebooks' edge from the token before,
// the best kept (ties to the higher logit's), from anchor. text: the candidates are rescored also by
// what followed the chain's last tokens at their earlier places in magma_dflash_text's text, whose
// last token is the anchor. top, when not NULL, gets each row's top
// MAGMA_DF_TOP ids in that order. w, when not NULL: the picks are magma_dflash_pick's with it, the
// anchor at pos. share, when not NULL, gets each pick's magma_dflash_pick share.
void magma_dflash_chain(const magma_dflash *d, uint32_t anchor, magma_df_vocab v, const float *logits,
                        const float *sel, int text, const magma_df_draw *w, uint32_t pos, uint32_t *out,
                        uint32_t (*top)[MAGMA_DF_TOP], double *share);
// The last proposal's candidates, what a tree of drafts would branch on: at position pos + 1 + p,
// n[p] candidates, id[p][k] and val[p][k] as magma_dflash_top's with their logits, and edge[p][j][k]
// the codebooks' edge to candidate k from the token before it: the anchor for p = 0 (j = 0 only),
// candidate j of position p - 1 otherwise. The chain scores k after j at val[p][k] + edge[p][j][k].
typedef struct {
    uint32_t n[MAGMA_DF_BLOCK - 1];
    uint32_t id[MAGMA_DF_BLOCK - 1][MAGMA_DF_TOP];
    float val[MAGMA_DF_BLOCK - 1][MAGMA_DF_TOP];
    float edge[MAGMA_DF_BLOCK - 1][MAGMA_DF_TOP][MAGMA_DF_TOP];
} magma_df_candidates;
void magma_dflash_candidates(const magma_dflash *d, magma_df_candidates *c);
// The context's positions, [*first, *n_ctx), and the rows held for magma_dflash_keep.
void magma_dflash_context(const magma_dflash *d, uint32_t *first, uint32_t *n_ctx, uint32_t *held);

// For magma dflashcheck: when on, every capture also copies its raw rows into a host-readable
// table of n_pos positions by capture (MAGMA_DF_CAPTURES x n_pos x width floats), read with
// magma_dflash_debug_rows once the batch ran; the last draft's logits rows (laid out as its
// vocabulary's, magma_dflash_chain) and selector rows are read with magma_dflash_debug_draft. 0, or
// -1 with the reason in err.
int magma_dflash_debug(magma_dflash *d, uint32_t n_pos, char *err, size_t err_len);
const float *magma_dflash_debug_rows(const magma_dflash *d, uint32_t j, uint32_t pos);
void magma_dflash_debug_draft(const magma_dflash *d, const float **logits, const float **sel);
// The drafter's file and shape, for the check's CPU reference.
typedef struct {
    uint32_t n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, window, block, mask_token, conv_group, sel_rank;
    uint32_t n_vocab;
    uint32_t targets[MAGMA_DF_CAPTURES];
    float eps, theta;
} magma_dflash_hp;
const magma_dflash_hp *magma_dflash_hparams(const magma_dflash *d);
const magma_gguf *magma_dflash_gguf(const magma_dflash *d);

#endif
