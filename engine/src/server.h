// The engine's OpenAI-compatible server: the part of llama-server's API below, one slot, as
// tools/server of the reference build does it.
//   POST /v1/chat/completions (and /chat/completions): the chat prompt of chat.h, the reasoning
//        budget, the sampling of sampler.h, the tool-call grammar (lazy for Ornith, from the first
//        token for Qwen4) and the reply parse of reply.h; the JSON response, or server-sent events
//        with "stream": true
//   POST /tokenize, POST /detokenize, GET /health, GET /props (a subset of llama-server's)
// The slot keeps the tokens its forward holds: a request whose prompt starts with them goes on
// from there, else from the checkpoint taken 4 tokens before the last prompt's end when the
// prompts agree up to it (the turns of a run), else from the start. With a state directory
// (states.h) it also writes, once a reply is out, the checkpoint and the state after the prompt's
// leading system messages when new, and a request goes on from the longest of the slot's
// tokens, its checkpoint and the states on disk that its prompt begins with.
// Requests asking for what this engine does not do (other samplers, stop strings, grammars,
// log probabilities, tool_choice other than auto) are refused with 400 rather than ignored.
#pragma once

#include <stdint.h>
#include <stdio.h>
#include "chat.h"
#include "fwd.h"
#include "gguf.h"
#include "sampler.h"

typedef struct {
    const char *model_path;    // reported as llama-server reports its -m
    const char *host;
    int port;
    int docker;                // Host may also be host.docker.internal (--docker)
    uint32_t n_ctx;            // the forward's positions
    uint32_t n_logits;         // magma_fwd_logits's count (the model's n_vocab)
    int32_t reasoning_budget;  // tokens, -1 unlimited (--reasoning-budget)
    const char *reasoning_budget_message;  // forced before the end tag at the budget, NULL for none
                                           // (--reasoning-budget-message)
    magma_sampling sampling;     // the defaults a request may override
    magma_sampling sampling_off; // the same for Qwen4 without thinking (magma_args_sampling)
    const char *state_dir;     // prompt states on disk (--state-dir), NULL for none
    uint32_t state_convs;      // the conversations' states it holds (--state-convs)
    double state_gb;           // the space its states take, GB of 1e9 bytes (--state-gb)
    uint32_t state_idle_s;     // seconds with no request before the conversation's state is
                               // written (--state-idle), 0 for after every reply
    uint32_t keep_warm_s;      // seconds with no chat request before the driver's rest (--keep-warm),
                               // 0 for no keep nor rest
} magma_serve_opt;

// The sampling of a chat completions body on t's model: its own values over the defaults of a reply
// that thinks or does not. 0, or -1 with the reason in err.
int magma_serve_sampling(const magma_serve_opt *o, const magma_chat_template *t, const magma_json *body,
                         magma_sampling *s, char *err, size_t err_len);

// --keep-warm's default: 15 minutes after the last prompt.
#define MAGMA_KEEP_WARM_DEFAULT 900u

// What feeds the forward, each call given ctx. prompt: the n tokens at pos onward (n at least 1).
// step: a picked token at pos, before[0..pos) the tokens before it, with at most left tokens still
// to pick after it. After either,
// logits gives the next pick's, n_logits floats (a speculative driver keeps them where its step
// left them). finish ends a generation: the forward then holds every token fed, at the positions
// before magma_fwd_position, so a prompt may follow them or a checkpoint be saved; it is called
// again harmlessly. prompt, step and finish: 0, or -1 with the reason printed; prompt also 1 when
// the forward's stop check (magma_fwd_set_stop) ended it early, the forward then holding the tokens
// before magma_fwd_position.
typedef struct {
    // room, twice at a request's start with its prompt's length: before the slot's tokens or a state
    // from the disk are taken up, so what is read has its cells, and after, when a prompt much
    // shorter than the slot's last conversation can give memory back. 0, or -1 with the reason
    // printed. NULL when the forward holds its whole context from the start.
    int (*room)(void *ctx, uint32_t positions);
    int (*prompt)(void *ctx, const uint32_t *tokens, uint32_t n, uint32_t pos);
    int (*step)(void *ctx, const uint32_t *before, uint32_t token, uint32_t pos, uint32_t left);
    const float *(*logits)(void *ctx);
    int (*finish)(void *ctx);
    // A step may queue the next position's forward before its token is known, so a
    // generation that ends after a pick leaves one waiting. settle gives it token, the last pick,
    // before finish: 1 when a forward took it, the forward then holding token too, 0 when none
    // waited, -1 with the reason printed. NULL when no step queues.
    int (*settle)(void *ctx, uint32_t token);
    // top, before a request's prompt: only its best top logits of each row need be exact from there
    // on, the others exact or lower (0: all of them). whole then makes exact every logit logits
    // gave last, for a pick among fewer tokens than all.
    void (*top)(void *ctx, uint32_t top);
    void (*whole)(void *ctx);
    // draw, before a reply's first pick: with noise, the picks at a temperature over 0 can be made by
    // magma_sample_noise under key. 1 when a drafter then proposes with the same noise; 0 when none
    // does (or without noise), and the picks are magma_sample's.
    int (*draw)(void *ctx, int noise, uint64_t key, float temp);
    // With --keep-warm: keep locks the weights and the expert cache in memory, the
    // weights read back at once if the system dropped them, the cache refilled by the prompts after
    // a rest; rest unlocks them and gives the expert cache back to the system. The server keeps them
    // from the start, before each chat request's prompt and after it (a resize of the cache drops
    // the lock, and a cache emptied by a rest is locked only after a prompt), and rests them once
    // --keep-warm seconds pass with no chat request. Each prints a line when it changed something;
    // a refused lock is a warning. Rest returns 0, or -1 with the reason printed: the forward is
    // unusable.
    void (*keep)(void *ctx);
    int (*rest)(void *ctx);
    void *ctx;
} magma_serve_driver;

// Serves until SIGINT or SIGTERM, computing each request's prompt with the driver's prompt in two
// runs, up to the checkpoint and after it (three with a system messages' state to save, split at
// its end), and each generated token with its step. 0, or -1 when
// it could not start (the reason printed).
int magma_serve(const magma_serve_opt *o, const magma_gguf *g, magma_fwd *f, const magma_serve_driver *drv);

// Whether the server takes model m, from its file's header alone: 0, or -1 with the reason in err,
// for a chat template or a vocabulary magma_serve refuses, or routed experts of a type with no
// gathered product.
int magma_serve_check(const magma_model *m, char *err, size_t err_len);
// magma_model_open's verdict on the file at path, then magma_serve_check's.
int magma_serve_takes(const char *path, char *err, size_t err_len);

// The server's reply handling with no forward, to compare with upstream llama.cpp's: for each JSON
// line of ref (name, tools, parallel, thinking and ids, the reply's token ids), the request it
// describes rendered and the ids taken as the server takes generated tokens, then one JSON line
// to out: the generation prompt, the parse after each token that leaves
// whole UTF-8 (consecutive equal ones once), the final parse and the tool-call grammar's verdict.
// Qwen4 only. 0, or -1 with the reason printed.
int magma_serve_replyparse(const magma_gguf *g, const char *ref, size_t ref_n, FILE *out);
