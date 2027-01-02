// The registry of opts.h and what reads it: the parser, the help, the settings file.
#include "opts.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "bytes.h"
#include "cache.h"
#include "fileio.h"
#include "fwd.h"
#include "gguf.h"
#include "json.h"
#include "model.h"
#include "paths.h"
#include "server.h"
#include "states.h"

#define B(c) (1ull << MAGMA_CMD_##c)
// What serve takes, magma add keeps for a model.
#define SERVED (B(SERVE) | B(ADD))
#define ENGINE                                                                                                     \
    (B(KL) | B(GENERATE) | B(SPEED) | B(REPLAY) | SERVED | B(PREFILLCHECK) | B(OVERHEAD) | B(STEPCOST) |          \
     B(STEPCHECK) | B(QUEUECHECK) | B(RESTORECHECK) | B(SEQCHECK) | B(SEQSPEED) | B(KERNELTIME) | B(MTPCHECK) |     \
     B(DFLASHCHECK) | B(KVKL) | B(AHEAD) | B(BENCHMARK))
// Every command but those that print or write settings themselves.
#define ALL (((1ull << MAGMA_CMD_COUNT) - 1) & ~(B(HELP) | B(WIZARD)))
#define PROFILED                                                                                                   \
    (B(KL) | B(GENERATE) | B(SPEED) | B(REPLAY) | SERVED | B(LOAD) | B(REF) | B(RECOMMEND) | B(PREFILLCHECK) |    \
     B(OVERHEAD) | B(STEPCOST) | B(SEQSPEED) | B(KERNELTIME) | B(AHEAD) | B(SETUP) | B(BENCHMARK))
#define DEF MAGMA_OF_DEFAULT
#define DIAG MAGMA_OPT_DIAGNOSTIC

const magma_opt_def magma_opts[MAGMA_OPT_COUNT] = {
    [MAGMA_OPT_PRINT_SETTINGS] = {"--print-settings", NULL, MAGMA_T_FLAG, 1, ALL, 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                                  "prints the command, its arguments and every option it takes with the value in "
                                  "effect, then stops: nothing runs",
                                  NULL},
    [MAGMA_OPT_PROFILE] = {"--profile", NULL, MAGMA_T_TEXT, 1, PROFILED, 0, 0, MAGMA_OF_PATH, 0, NULL, NULL, DIAG,
                           "<file>",
                           "the hardware profile to read in place of the build's (magma profile writes one)", NULL},
    [MAGMA_OPT_MEMORY] = {"--memory", NULL, MAGMA_T_REAL, 1, ENGINE, 0, 1e6, MAGMA_OF_MIN_OPEN | MAGMA_OF_MAX_OPEN, 0,
                          NULL, NULL, MAGMA_OPT_CURRENT, "<GiB>",
                          "the most the engine holds; with no budget option, auto: what macOS counts as free at "
                          "the start less 2.5 GB, the expert cache then following the free memory",
                          "Memory: auto, at most some GiB, keep some GiB of the Mac's free, or the expert cache's "
                          "size"},
    [MAGMA_OPT_KEEP_FREE] = {"--keep-free", NULL, MAGMA_T_REAL, 1, ENGINE, 0, 1e6,
                             MAGMA_OF_MIN_OPEN | MAGMA_OF_MAX_OPEN, 0, NULL, NULL, MAGMA_OPT_CURRENT, "<GiB>",
                             "what the engine leaves of the Mac's memory, counted from its total", NULL},
    [MAGMA_OPT_CACHE] = {"--cache", NULL, MAGMA_T_REAL, 1, ENGINE, 0, 1e6, MAGMA_OF_MIN_OPEN | MAGMA_OF_MAX_OPEN, 0,
                         NULL, NULL, MAGMA_OPT_CURRENT, "<GB>", "the expert cache's size itself, in GB of 1e9", NULL},
    [MAGMA_OPT_NO_FOLLOW] = {"--no-follow", NULL, MAGMA_T_FLAG, 1, ENGINE, 0, 0, 0, 0, NULL, NULL, MAGMA_OPT_CURRENT,
                             NULL, "auto's expert cache keeps its size from the start instead of following the free "
                             "memory", NULL},
    [MAGMA_OPT_FOLLOW_WOBBLE] = {"--follow-wobble", NULL, MAGMA_T_REAL, 1, ENGINE, 0, 1e6,
                                 MAGMA_OF_MIN_OPEN | MAGMA_OF_MAX_OPEN, 0, NULL, NULL, DIAG, "<GB>",
                                 "a check of the following: the cache that much smaller and back at alternate steps",
                                 NULL},
    [MAGMA_OPT_KV_Q8] = {"--kv-q8", NULL, MAGMA_T_FLAG, 1, ENGINE, 0, 0, 0, 0, NULL, NULL,
                         MAGMA_OPT_CURRENT, NULL,
                         "the KV cache at 8 bits (qwen4exp only; the MTP draft's own layer stays f16); with neither "
                         "--kv-q8 nor --kv-f16, 8 bits from a context of 32768 up, f16 below",
                         "KV cache: auto, 8 bits or f16"},
    [MAGMA_OPT_KV_F16] = {"--kv-f16", NULL, MAGMA_T_FLAG, 1, ENGINE, 0, 0, 0, 0, NULL, NULL, MAGMA_OPT_CURRENT, NULL,
                          "the KV cache at f16", NULL},
    [MAGMA_OPT_KV_V4] = {"--kv-v4", NULL, MAGMA_T_FLAG, 1, ENGINE, 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                         "the 8-bit KV cache with its values at q4_0's 16 levels, in the same blocks (a "
                         "quality screen: no memory saved; qwen4exp only)",
                         NULL},
    [MAGMA_OPT_FAST] = {"--fast", NULL, MAGMA_T_FLAG, 1, ENGINE, 0, 0, 0, 0, NULL, NULL, MAGMA_OPT_CURRENT, NULL,
                        "the fast mode, generate's and serve's default with a drafter: the "
                        "decode's dense products through the register tile, and an expert several tokens of a step "
                        "chose decoded once for them; the text may differ from the plain decode's, and "
                        "between two runs whose steps differ",
                        NULL},
    [MAGMA_OPT_EXACT] = {"--exact", NULL, MAGMA_T_FLAG, 1, ENGINE, 0, 0, 0, 0, NULL, NULL, MAGMA_OPT_CURRENT, NULL,
                         "the exact mode, the default but for generate and serve with a drafter: every pick "
                         "plain decoding's, the drafted tokens checked against them",
                         NULL},
    [MAGMA_OPT_EXPERTS] = {"--experts", NULL, MAGMA_T_UINT, 1, ENGINE | B(KERNELS) | B(MVTIME), 1, INT32_MAX, 0, 0,
                           NULL, NULL, MAGMA_OPT_CURRENT, "<n>",
                           "the router keeps its n best experts a token, from 1 to the model's own count, at the "
                           "weights they have among the model's own; unset, the model's own count",
                           "Experts a token: the model's own count, or fewer (faster, further from the model)"},
    [MAGMA_OPT_PLE] = {"--ple", NULL, MAGMA_T_TEXT, 1,
                       ENGINE | B(KERNELS) | B(MVTIME) | B(LOAD) | B(REF) | B(ROWS) | B(NGRAM) | B(RECOMMEND) |
                           B(CACHESIM),
                       0, 0, MAGMA_OF_PATH,
                       0, NULL, NULL, MAGMA_OPT_CURRENT, "<gguf>",
                       "the n-gram table (qwen4exp) read from this file's per_layer_token_embd.weight, the model "
                       "file's own left unread; for a model whose table ships in its own file",
                       NULL},
    [MAGMA_OPT_AHEAD] = {"--ahead", NULL, MAGMA_T_UINT, 1, ENGINE, 0, MAGMA_CACHE_MAX_STEP, 0, 0, NULL, NULL, DIAG,
                         "<n>",
                         "streaming reads ahead at most n of each next layer's guessed experts, 0 none; unset, the "
                         "forward's default of 2",
                         NULL},
    [MAGMA_OPT_AHEAD_WIDE] = {"--ahead-wide", NULL, MAGMA_T_UINT, 1, ENGINE, 0, MAGMA_CACHE_MAX_STEP, 0, 0, NULL, NULL,
                              DIAG, "<n>",
                              "a step of more tokens reads ahead at most n of the union of its tokens' guesses, 0 "
                              "none; unset, the forward's default of 8",
                              NULL},
    // recommend's streaming run reads ahead as the model's runs do, its child included (spawn_overhead).
    [MAGMA_OPT_AHEAD_FIT] = {"--ahead-fit", NULL, MAGMA_T_TEXT, 1, ENGINE | B(RECOMMEND), 0, 0, MAGMA_OF_PATH, 0, NULL,
                             NULL, DIAG, "<file>",
                             "the read-ahead guesses with a file of fitted matrices, one a layer; unset, the model "
                             "file's path with .ahead added when it exists",
                             NULL},
    [MAGMA_OPT_NO_AHEAD_FIT] = {"--no-ahead-fit", NULL, MAGMA_T_FLAG, 1, ENGINE | B(RECOMMEND), 0, 0, 0, 0, NULL, NULL,
                                DIAG, NULL,
                                "the read-ahead guesses with the next layer's router", NULL},
    [MAGMA_OPT_PAUSE_SPIN] = {"--pause-spin", NULL, MAGMA_T_UINT, 1, ENGINE, 0, 100000, 0, 0, NULL, "all", DIAG,
                              "<us> | all",
                              "streaming's service thread sleeps until so long before each pause and spins from "
                              "there, less CPU for a slower step; unset or all, it spins for the whole wait",
                              NULL},
    [MAGMA_OPT_PAUSE_SPLIT] = {"--pause-split", NULL, MAGMA_T_UINT, 1, ENGINE, 0, MAGMA_CACHE_MAX_STEP, 0, 0, NULL, NULL,
                               DIAG, "<n>",
                               "a step of n tokens or more starts each layer of EXL3 experts on those the cache "
                               "holds while its pause reads the others, 0 never; unset, the forward's default of 2",
                               NULL},
    [MAGMA_OPT_PAUSES] = {"--pauses", NULL, MAGMA_T_FLAG, 1, ENGINE, 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                          "the GPU pauses after every router even with every expert cached", NULL},
    [MAGMA_OPT_TOKEN_PREFILL] = {"--token-prefill", NULL, MAGMA_T_FLAG, 1, ENGINE, 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                                 "prompts fed one token at a time instead of as a batched prompt", NULL},
    [MAGMA_OPT_CHECK_QSA] = {"--check-qsa", NULL, MAGMA_T_FLAG, 1, B(KL), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                             "compares every token's sparse attention selection with the reference's formulas", NULL},
    [MAGMA_OPT_DENSE_ATTENTION] = {"--dense-attention", NULL, MAGMA_T_FLAG, 1, B(KL) | B(PREFILLCHECK), 0, 0, 0, 0,
                                   NULL, NULL, DIAG, NULL, "turns qwen4exp's sparse attention selection off", NULL},

    [MAGMA_OPT_YES] = {"--yes", "-y", MAGMA_T_FLAG, 0, B(SETUP) | B(UNINSTALL), 0, 0, 0, 0, NULL, NULL,
                       MAGMA_OPT_CURRENT, NULL, "takes every question's default without asking", NULL},
    [MAGMA_OPT_TEXT] = {"--text", NULL, MAGMA_T_TEXT, 0, B(AHEAD), 0, 0, 0, 0, NULL, NULL, MAGMA_OPT_CURRENT, "<file>",
                        "the text the model reads in place of magma's own: one like those it will write fits best",
                        NULL},
    [MAGMA_OPT_ROUTES] = {"--routes", NULL, MAGMA_T_TEXT, 0, B(AHEAD), 0, 0, 0, 0, NULL, NULL, MAGMA_OPT_CURRENT,
                          "<file>", "also writes the experts every token of the text used, the route trace recommend "
                          "and cachesim read", NULL},
    [MAGMA_OPT_CTX] = {"--ctx", "-c", MAGMA_T_UINT, 0, SERVED, 16, 1 << 20, DEF, 32768, NULL, NULL,
                       MAGMA_OPT_CURRENT, "<positions>", "the context every conversation shares",
                       "Context: the positions a conversation holds"},
    [MAGMA_OPT_MTP] = {"--mtp", NULL, MAGMA_T_FLAG, 0, SERVED | B(GENERATE) | B(BENCHMARK), 0, 0, 0, 0, NULL, NULL,
                       MAGMA_OPT_CURRENT, NULL,
                       "drafts one token a step with the model's MTP layer, checked with the next; needs an f16 KV "
                       "cache and the batched prompt",
                       "MTP: draft a token a step with the model's MTP layer"},
    // The head's default rows: ids under 32,768 cover 99.2% of the greedy picks on
    // 8K code and 95.3% on prose, an eighth of Ornith's output matrix.
    [MAGMA_OPT_MTP_HEAD] = {"--mtp-head", NULL, MAGMA_T_UINT, 0, SERVED | B(GENERATE) | B(BENCHMARK), 1, 1 << 30, DEF, 32768, NULL,
                            NULL, DIAG, "<rows>", "the MTP draft's head on the output matrix's first rows", NULL},
    // The default floor on the draft's top probability (upstream's top-10 softmax): at 8K it left
    // code at 1.098 times plain decoding against 1.089 with none, and prose at 0.956 against 0.836.
    [MAGMA_OPT_MTP_FLOOR] = {"--mtp-floor", NULL, MAGMA_T_REAL, 0, SERVED | B(GENERATE) | B(BENCHMARK), 0, 1, DEF | MAGMA_OF_MAX_OPEN,
                             0.75, NULL, NULL, DIAG, "<p>", "no draft when its top probability is below p", NULL},
    [MAGMA_OPT_HOST] = {"--host", NULL, MAGMA_T_TEXT, 0, SERVED, 0, 0, DEF, 0, "127.0.0.1", NULL, MAGMA_OPT_CURRENT,
                        "<127.x.x.x>", "the loopback address the server listens on", NULL},
    [MAGMA_OPT_PORT] = {"--port", NULL, MAGMA_T_UINT, 0, SERVED, 1, 65535, DEF, 8080, NULL, NULL, MAGMA_OPT_CURRENT,
                        "<port>", "the server's port", "Server port"},
    // Off by default: a hostile network's DNS can answer host.docker.internal with a web page's
    // server and then with 127.0.0.1 (DNS rebinding), so the name is trusted only when asked for.
    [MAGMA_OPT_DOCKER] = {"--docker", NULL, MAGMA_T_FLAG, 0, SERVED, 0, 0, 0, 0, NULL, NULL, MAGMA_OPT_CURRENT, NULL,
                          "also answers requests naming host.docker.internal, the Mac as a Docker Desktop container "
                          "sees it (Open WebUI)",
                          "Will a program in Docker on this Mac, such as Open WebUI, use the server"},
    [MAGMA_OPT_STATE_DIR] = {"--state-dir", NULL, MAGMA_T_TEXT, 0, SERVED, 0, 0, MAGMA_OF_PATH, 0, NULL, NULL,
                             MAGMA_OPT_CURRENT, "<dir>",
                             "keeps conversations' prompt states on disk there, so a conversation that comes back "
                             "after another, or after a restart, skips its prompt, and the expert cache's use "
                             "profile, which fills the cache at the next start; unset, none",
                             "Prompt states on disk: a directory, or none"},
    [MAGMA_OPT_STATE_CONVS] = {"--state-convs", NULL, MAGMA_T_UINT, 0, SERVED, 1, 1 << 20, DEF,
                               MAGMA_STATES_CONVS_DEFAULT, NULL, NULL, MAGMA_OPT_CURRENT, "<n>",
                               "the conversations whose states the directory keeps, the least recent dropped",
                               "Prompt states: conversations kept"},
    [MAGMA_OPT_STATE_GB] = {"--state-gb", NULL, MAGMA_T_REAL, 0, SERVED, 0, 1e6, DEF | MAGMA_OF_MIN_OPEN,
                            MAGMA_STATES_GB_DEFAULT, NULL, NULL, MAGMA_OPT_CURRENT, "<GB>",
                            "the most the directory's states take", "Prompt states: GB at most"},
    // A day at most: poll's int milliseconds.
    [MAGMA_OPT_STATE_IDLE] = {"--state-idle", NULL, MAGMA_T_UINT, 0, SERVED, 0, 86400, DEF,
                              MAGMA_STATES_IDLE_DEFAULT, NULL, NULL, MAGMA_OPT_CURRENT, "<s>",
                              "a conversation's state is written after that many idle seconds, before a switch and "
                              "at the stop; 0 after every reply",
                              "Prompt states: idle seconds before a write"},
    // A day at most, as --state-idle.
    [MAGMA_OPT_KEEP_WARM] = {"--keep-warm", NULL, MAGMA_T_UINT, 0, SERVED, 0, 86400, DEF, MAGMA_KEEP_WARM_DEFAULT,
                             NULL, NULL, MAGMA_OPT_CURRENT, "<s>",
                             "the weights and the expert cache stay locked in memory until that many seconds pass "
                             "with no chat request, then the cache goes back to the system and the next prompts "
                             "fill it again; 0 never locks them",
                             "Seconds the model stays warm after a request"},
    [MAGMA_OPT_REASONING_BUDGET] = {"--reasoning-budget", NULL, MAGMA_T_INT, 0, SERVED, -1, INT32_MAX, DEF, 8192,
                                    NULL, NULL, MAGMA_OPT_CURRENT, "<tokens>",
                                    "the most thinking tokens a reply takes, -1 no limit", NULL},
    [MAGMA_OPT_REASONING_BUDGET_MESSAGE] = {"--reasoning-budget-message", NULL, MAGMA_T_TEXT, 0, SERVED, 0, 0, 0, 0,
                                            NULL, NULL, MAGMA_OPT_CURRENT, "<text>",
                                            "the text forced before the end of a thinking cut at the budget, "
                                            "as llama-server's option; unset, none",
                                            NULL},
    [MAGMA_OPT_TEMP] = {"--temp", NULL, MAGMA_T_REAL, 0, SERVED, -1e6, 1e6, DEF, 1.0, NULL, NULL, MAGMA_OPT_CURRENT,
                        "<t>", "the sampling temperature when a request gives none; unset, 0.7 for Qwen4 without "
                               "thinking", NULL},
    [MAGMA_OPT_TOP_P] = {"--top-p", NULL, MAGMA_T_REAL, 0, SERVED, -1e6, 1e6, DEF, 0.95, NULL, NULL,
                         MAGMA_OPT_CURRENT, "<p>", "top-p when a request gives none; unset, 0.8 for Qwen4 without thinking", NULL},
    [MAGMA_OPT_TOP_K] = {"--top-k", NULL, MAGMA_T_UINT, 0, SERVED, 0, INT32_MAX, DEF, 20, NULL, NULL,
                         MAGMA_OPT_CURRENT, "<k>", "top-k when a request gives none", NULL},
    [MAGMA_OPT_MIN_P] = {"--min-p", NULL, MAGMA_T_REAL, 0, SERVED, -1e6, 1e6, DEF, 0, NULL, NULL, MAGMA_OPT_CURRENT,
                         "<p>", "min-p when a request gives none", NULL},

    [MAGMA_OPT_GEN_CTX] = {"--ctx", NULL, MAGMA_T_UINT, 0, B(GENERATE), 1, 1 << 20, 0, 0, NULL, NULL, DIAG,
                           "<positions>", "the context; unset, the prompt's and the generated tokens'", NULL},
    [MAGMA_OPT_DRAFT] = {"--draft", NULL, MAGMA_T_UINT, 0, B(GENERATE), 1, MAGMA_FWD_MAX_STEP - 1, 0, 0, NULL, NULL,
                         DIAG, "<n>", "each step also checks up to n tokens the context's n-grams propose", NULL},
    [MAGMA_OPT_MTP_TRACE] = {"--mtp-trace", NULL, MAGMA_T_TEXT, 0, B(GENERATE), 0, 0, 0, 0, NULL, NULL, DIAG, "<file>",
                             "writes each draft's probability and whether it was kept", NULL},
    [MAGMA_OPT_MTP_SWEEP] = {"--mtp-sweep", NULL, MAGMA_T_TEXT, 0, B(GENERATE), 0, 0, 0, 0, NULL, NULL, DIAG, "<file>",
                             "writes the draft's outcomes at a range of floors", NULL},
    [MAGMA_OPT_DFLASH] = {"--dflash", NULL, MAGMA_T_TEXT, 0, SERVED | B(GENERATE) | B(BENCHMARK), 0, 0, MAGMA_OF_PATH, 0, NULL, NULL,
                          MAGMA_OPT_CURRENT, "<gguf>",
                          "each cycle checks the 7 tokens a DFlash 2 drafter (magma drafter) proposes; "
                          "unset, the file named as the model with .dflash added when it sits beside it (a link to "
                          "the drafter does), unless --no-draft, --mtp or --draft",
                          NULL},
    [MAGMA_OPT_WHOLE_HEAD] = {"--whole-head", NULL, MAGMA_T_FLAG, 0, SERVED | B(GENERATE), 0, 0, 0, 0, NULL, NULL, DIAG,
                              NULL,
                              "the fast mode multiplies every row of the output head, instead of only those that can "
                              "hold the best logits",
                              NULL},
    [MAGMA_OPT_WHOLE_KV] = {"--whole-kv", NULL, MAGMA_T_FLAG, 0, SERVED, 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                            "the whole context's memory reserved from the start, instead of growing with the "
                            "conversation while the expert cache uses the rest",
                            NULL},
    [MAGMA_OPT_NO_QUEUE] = {"--no-queue", NULL, MAGMA_T_FLAG, 0, SERVED | B(GENERATE), 0, 0, 0, 0, NULL, NULL, DIAG,
                            NULL,
                            "each one-token step encoded after the last one's pick, instead "
                            "of queued while the GPU runs the last one",
                            NULL},
    [MAGMA_OPT_NO_DRAFT] = {"--no-draft", NULL, MAGMA_T_FLAG, 0, SERVED | B(GENERATE) | B(BENCHMARK), 0, 0, 0, 0, NULL, NULL,
                            MAGMA_OPT_CURRENT, NULL,
                            "no drafter, not even the one beside the model: a token a step, in the exact mode "
                            "unless --fast",
                            NULL},
    [MAGMA_OPT_DFLASH_SWEEP] = {"--dflash-sweep", NULL, MAGMA_T_TEXT, 0, B(GENERATE), 0, 0, 0, 0, NULL, NULL, DIAG,
                                "<file>", "drafts at every position and writes the candidates, checking none", NULL},
    [MAGMA_OPT_DFLASH_ROWS] = {"--dflash-rows", NULL, MAGMA_T_UINT, 0, B(GENERATE), 2, MAGMA_DF_BLOCK, 0, 0, NULL, NULL,
                               DIAG, "<rows>", "each cycle checks at most rows - 1 of the draft's tokens", NULL},
    [MAGMA_OPT_DRAFT_RANGES] = {"--draft-ranges", NULL, MAGMA_T_FLAG, 0, SERVED | B(GENERATE), 0, 0, 0, 0, NULL, NULL,
                                DIAG, NULL,
                                "the drafter's vocabulary by its two token ranges alone, without the list of "
                                "Latin-script tokens",
                                NULL},
    [MAGMA_OPT_FORCE] = {"--force", NULL, MAGMA_T_TEXT, 0, B(GENERATE), 0, 0, 0, 0, NULL, NULL, DIAG, "<ids file>",
                         "generates the file's tokens instead of the picks, to score a draft on another text", NULL},

    [MAGMA_OPT_REFERENCE] = {"--reference", NULL, MAGMA_T_FLAG, 0, B(KL), 0, 0, MAGMA_OF_ALONE, 0, NULL, NULL, DIAG,
                             NULL, "scores the CPU reference instead of the GPU forward", NULL},
    [MAGMA_OPT_SPLIT] = {"--split", NULL, MAGMA_T_UINT, 0, B(SPEED), 0, MAGMA_MAX_LAYERS, DEF, MAGMA_FWD_SPLIT_DEFAULT,
                         NULL, NULL, DIAG, "<layers>", "the layers of a token's first command buffer", NULL},
    [MAGMA_OPT_PREFILL] = {"--prefill", NULL, MAGMA_T_FLAG, 0, B(SPEED), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                           "times the batched prompt too", NULL},
    [MAGMA_OPT_PREFILL_KINDS] = {"--prefill-kinds", NULL, MAGMA_T_FLAG, 0, B(SPEED), 0, 0, 0, 0, NULL, NULL, DIAG,
                                 NULL, "times the batched prompt by kind of layer", NULL},
    [MAGMA_OPT_TIMES] = {"--times", NULL, MAGMA_T_TEXT, 0, B(REPLAY), 0, 0, 0, 0, NULL, NULL, DIAG, "<file>",
                         "writes each step's time", NULL},
    [MAGMA_OPT_HEAD] = {"--head", NULL, MAGMA_T_TEXT, 0, B(REPLAY), 0, 0, 0, 0, NULL, NULL, DIAG, "<file>",
                        "writes the output head's inputs", NULL},
    [MAGMA_OPT_RESPLIT] = {"--resplit", NULL, MAGMA_T_UINT, 0, B(CACHESIM), 1, INT32_MAX, 0, 0, NULL, NULL, DIAG,
                           "<steps>", "splits the slots between classes again by the uses so far every so many steps",
                           NULL},

    [MAGMA_OPT_TRACE] = {"--trace", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                         "prints every layer's activations", NULL},
    [MAGMA_OPT_LIKE_LLAMA_CPU] = {"--like-llama-cpu", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG,
                                  NULL, "rounds as llama.cpp's CPU backend does", NULL},
    [MAGMA_OPT_REF_MTP] = {"--mtp", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                           "runs the MTP layer after each token", NULL},
    [MAGMA_OPT_GPU_DELTANET] = {"--gpu-deltanet", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                                "the DeltaNet layers' mixers on the GPU", NULL},
    [MAGMA_OPT_CHECK_DELTANET] = {"--check-deltanet", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG,
                                  NULL, "the DeltaNet mixers on both, compared", NULL},
    [MAGMA_OPT_GPU_ATTENTION] = {"--gpu-attention", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                                 "the attention mixers on the GPU", NULL},
    [MAGMA_OPT_CHECK_ATTENTION] = {"--check-attention", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG,
                                   NULL, "the attention mixers on both, compared", NULL},
    [MAGMA_OPT_GPU_MOE] = {"--gpu-moe", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                           "the MoE blocks on the GPU", NULL},
    [MAGMA_OPT_CHECK_MOE] = {"--check-moe", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                             "the MoE blocks on both, compared", NULL},
    [MAGMA_OPT_GPU_LAYERS] = {"--gpu-layers", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                              "whole layers on the GPU", NULL},
    [MAGMA_OPT_CHECK_LAYERS] = {"--check-layers", NULL, MAGMA_T_FLAG, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, NULL,
                                "whole layers on both, compared", NULL},
    [MAGMA_OPT_ROUTE_TRACE] = {"--route-trace", NULL, MAGMA_T_TEXT, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, "<file>",
                               "writes every token's routes", NULL},
    [MAGMA_OPT_ACT_DUMP] = {"--act-dump", NULL, MAGMA_T_TEXT, 0, B(REF), 0, 0, 0, 0, NULL, NULL, DIAG, "<file>",
                            "writes the activations", NULL},
};

// The options that cannot go together: each group's members are pairwise exclusive.
typedef struct {
    magma_opt opt[4];  // zero-terminated
    const char *why;
} opt_conflict;
static const opt_conflict conflicts[] = {
    {{MAGMA_OPT_MEMORY, MAGMA_OPT_KEEP_FREE, MAGMA_OPT_CACHE}, "one budget"},
    {{MAGMA_OPT_NO_FOLLOW, MAGMA_OPT_MEMORY}, "only auto's budget follows"},
    {{MAGMA_OPT_NO_FOLLOW, MAGMA_OPT_KEEP_FREE}, "only auto's budget follows"},
    {{MAGMA_OPT_NO_FOLLOW, MAGMA_OPT_CACHE}, "only auto's budget follows"},
    {{MAGMA_OPT_NO_FOLLOW, MAGMA_OPT_FOLLOW_WOBBLE}, "the wobble is a check of the following"},
    {{MAGMA_OPT_KV_Q8, MAGMA_OPT_KV_F16, MAGMA_OPT_KV_V4}, "one KV format"},
    {{MAGMA_OPT_FAST, MAGMA_OPT_EXACT}, "one mode"},
    // The 8-bit cache keeps halves for the dense positions only (magma_fwd_new).
    {{MAGMA_OPT_KV_Q8, MAGMA_OPT_DENSE_ATTENTION}, "dense attention reads an f16 cache"},
    {{MAGMA_OPT_KV_V4, MAGMA_OPT_DENSE_ATTENTION}, "dense attention reads an f16 cache"},
    // The MTP draft's cache is filled by the batched prompt (magma_fwd_prompt), not token by token.
    {{MAGMA_OPT_MTP, MAGMA_OPT_TOKEN_PREFILL}, "the MTP draft needs the batched prompt"},
    {{MAGMA_OPT_AHEAD_FIT, MAGMA_OPT_NO_AHEAD_FIT}, "one way to guess"},
    {{MAGMA_OPT_DRAFT, MAGMA_OPT_MTP}, "one draft"},
    {{MAGMA_OPT_DFLASH, MAGMA_OPT_MTP}, "one draft"},
    {{MAGMA_OPT_DFLASH, MAGMA_OPT_DRAFT}, "one draft"},
    {{MAGMA_OPT_NO_DRAFT, MAGMA_OPT_DFLASH}, "a draft or none"},
    {{MAGMA_OPT_NO_DRAFT, MAGMA_OPT_MTP}, "a draft or none"},
    {{MAGMA_OPT_NO_DRAFT, MAGMA_OPT_DRAFT}, "a draft or none"},
    {{MAGMA_OPT_PREFILL, MAGMA_OPT_PREFILL_KINDS}, "one prompt timing"},
    {{MAGMA_OPT_GPU_DELTANET, MAGMA_OPT_CHECK_DELTANET}, "one mode a part"},
    {{MAGMA_OPT_GPU_ATTENTION, MAGMA_OPT_CHECK_ATTENTION}, "one mode a part"},
    {{MAGMA_OPT_GPU_MOE, MAGMA_OPT_CHECK_MOE}, "one mode a part"},
    {{MAGMA_OPT_GPU_LAYERS, MAGMA_OPT_CHECK_LAYERS}, "one mode a part"},
};
#define N_CONFLICTS (sizeof conflicts / sizeof conflicts[0])

// An option that needs another one given.
typedef struct {
    magma_opt opt, needs;
} opt_need;
static const opt_need needs[] = {
    {MAGMA_OPT_MTP_HEAD, MAGMA_OPT_MTP},          {MAGMA_OPT_MTP_FLOOR, MAGMA_OPT_MTP},
    {MAGMA_OPT_MTP_TRACE, MAGMA_OPT_MTP},         {MAGMA_OPT_MTP_SWEEP, MAGMA_OPT_MTP},
    {MAGMA_OPT_DFLASH_SWEEP, MAGMA_OPT_DFLASH},
    {MAGMA_OPT_DFLASH_ROWS, MAGMA_OPT_DFLASH},
    {MAGMA_OPT_STATE_CONVS, MAGMA_OPT_STATE_DIR}, {MAGMA_OPT_STATE_GB, MAGMA_OPT_STATE_DIR},
    {MAGMA_OPT_STATE_IDLE, MAGMA_OPT_STATE_DIR},
};
#define N_NEEDS (sizeof needs / sizeof needs[0])

#define STR_(x) #x
#define STR(x) STR_(x)

const magma_cmd_def magma_cmds[MAGMA_CMD_COUNT] = {
    [MAGMA_CMD_KL] = {"kl", "<gguf> [<llama-perplexity base file> [chunks]]",
                      "KL divergence from a llama-perplexity base, or the short check", 1, 3, 0},
    [MAGMA_CMD_GENERATE] = {"generate", "<gguf> <tokens to generate> <prompt ids file>",
                            "greedy decoding on the GPU after a batched prompt", 3, 3, 0},
    [MAGMA_CMD_SPEED] = {"speed", "<gguf> <token ids file> <depth>... (ascending, at most " STR(MAGMA_SPEED_DEPTHS) ")",
                         "decode speed at each depth", 3, 2 + MAGMA_SPEED_DEPTHS, 0},
    [MAGMA_CMD_REPLAY] = {"replay", "<gguf> <stream file> <route trace out> [<router inputs out>]",
                          "replays a token stream and writes its routes", 3, 4, 0},
    [MAGMA_CMD_SERVE] = {"serve", "[<gguf>]",
                         "the OpenAI-compatible server, on a model's name with the options kept for it; with none, on "
                         "the default model",
                         0, 1, 0},
    [MAGMA_CMD_SETUP] = {"setup", "[<name or gguf>]",
                         "prepares a model by questions: found or downloaded, with its drafter, this Mac's measures and "
                         "the server's options; run again, it goes on or changes an answer",
                         0, 1, 0},
    [MAGMA_CMD_UNINSTALL] = {"uninstall", "", "deletes what magma made on this Mac; the models downloaded only after "
                             "asking", 0, 0, 0},
    [MAGMA_CMD_BENCHMARK] = {"benchmark", "[<gguf>]",
                             "measures how fast a model reads and writes on this Mac, with the options kept for it, and "
                             "writes a report, published only if you say ok; with none, the default model",
                             0, 1, 0},
    [MAGMA_CMD_LS] = {"ls", "", "the models added, the default marked, with their files and options", 0, 0, 0},
    [MAGMA_CMD_ADD] = {"add", "<gguf> [<name>]",
                       "adds a model under a short name, with the options its server starts with", 1, 2, 0},
    [MAGMA_CMD_RM] = {"rm", "<name>",
                      "removes a model and the files magma made for it; a GGUF magma downloaded only after asking",
                      1, 1, 0},
    [MAGMA_CMD_DEFAULT] = {"default", "<name>",
                           "makes a model the default: the one serve and benchmark take when given none", 1, 1, 0},
    [MAGMA_CMD_REALIGN] = {"realign", "<gguf> <out gguf>",
                           "a copy of a model aligned to 4 KiB, checked against it: less CPU work while decoding", 2, 2, 0},
    [MAGMA_CMD_MIX] = {"mix", "<gguf> <second gguf or EXL3 folder> <layers> <out gguf>",
                       "a copy of a model with the experts of some layers (0-9,11) from another quantization of it", 4, 4, 0},
    [MAGMA_CMD_DRAFTER] = {"drafter", "<checkpoint folder> <out gguf>",
                           "converts a DFlash 2 drafter's config.json and model.safetensors to the GGUF magma reads", 2, 2,
                           0},
    [MAGMA_CMD_AHEAD] = {"ahead", "<gguf> [<out>]",
                         "fits the read-ahead's matrices on the model reading a text, into <gguf>.ahead: fewer waits on "
                         "the SSD while decoding",
                         1, 2, 0},
    [MAGMA_CMD_PREFILLCHECK] = {"prefillcheck", "<gguf> <llama-perplexity base file> <prompt tokens> [first call tokens]",
                                "the batched prompt's logits against the base file's", 3, 4, 0},
    [MAGMA_CMD_OVERHEAD] = {"overhead", "<gguf> <token ids file>", "the GPU overhead the budget counts", 2, 2, 0},
    [MAGMA_CMD_STEPCOST] = {"stepcost", "<gguf> <token ids file> <depth>",
                            "the cost of steps of 1 to " STR(MAGMA_FWD_MAX_STEP) " tokens", 3, 3, 0},
    [MAGMA_CMD_STEPCHECK] = {"stepcheck", "<gguf> <token ids file>", "steps of several tokens against single ones", 2,
                             2, 0},
    [MAGMA_CMD_QUEUECHECK] = {"queuecheck", "<gguf> <token ids file>",
                              "one-token steps with the next forward queued against plain ones", 2, 2, 0},
    [MAGMA_CMD_RESTORECHECK] = {"restorecheck", "<gguf> <token ids file>",
                                "a state restored and read back against the run that went on", 2, 2, 0},
    [MAGMA_CMD_SEQCHECK] = {"seqcheck", "<gguf> <token ids file>",
                            "sequences decoded together against each alone", 2, 2, 0},
    [MAGMA_CMD_SEQSPEED] = {"seqspeed", "<gguf> <token ids file> <depth> <sequences, 2 to " STR(MAGMA_FWD_MAX_SEQS) ">",
                            "the tokens a second of sequences decoded together against one", 4, 4, 0},
    [MAGMA_CMD_KERNELTIME] = {"kerneltime",
                              "<gguf> <token ids file> <depth> [<tokens a step, 1 to " STR(MAGMA_FWD_MAX_STEP) ">]",
                              "each kernel's time in a step", 3, 4, 0},
    [MAGMA_CMD_MTPCHECK] = {"mtpcheck", "<gguf> <token ids file> <tokens to generate>",
                            "the MTP draft on the GPU against the CPU's", 3, 3, 0},
    [MAGMA_CMD_DFLASHCHECK] = {"dflashcheck", "<gguf> <drafter gguf> <token ids file>",
                               "the DFlash 2 draft on the GPU against the CPU's", 3, 3, 0},
    [MAGMA_CMD_KVKL] = {"kvkl", "<gguf> <token ids file> <depth> <window> <records file> write | score",
                        "a run's predictions written, then another's scored against them", 6, 6, 0},
    [MAGMA_CMD_RUN] = {"run", "<settings file>", "runs the command a settings file holds (magma wizard writes one)", 1,
                       1, 0},
    [MAGMA_CMD_WIZARD] = {"wizard", "[<settings file>]",
                          "asks for the server's settings and writes them, by default to magma-settings.json", 0, 1, 0},
    [MAGMA_CMD_HELP] = {"help", "[<command> | advanced]",
                        "the everyday commands, one command's arguments and options, or the other commands", 0, 1, 0},
    [MAGMA_CMD_LOAD] = {"load", "<gguf>", "loads the model's weights on the GPU", 1, 1, 0},
    [MAGMA_CMD_REF] = {"ref", "<gguf> <tokens to generate> <prompt token id>...", "the CPU reference forward", 3,
                       MAGMA_ARGS_ANY, 0},
    [MAGMA_CMD_RECOMMEND] = {"recommend", "<gguf> <route trace> <token ids file>",
                             "measures the model's recommended and minimum expert caches into the profile", 3, 3, 0},
    [MAGMA_CMD_PROFILE] = {"profile", "<gguf> [<profile out>]", "measures this Mac's hardware profile", 1, 2, 0},
    [MAGMA_CMD_KERNELS] = {"kernels", "<gguf>", "checks the matrix products against the CPU", 1, 1, 0},
    [MAGMA_CMD_MVTIME] = {"mvtime", "<gguf>", "times the matrix products", 1, 1, 0},
    [MAGMA_CMD_EXPTIME] = {"exptime", "<gguf>",
                           "checks the routed experts' products, then times a step's",
                           1, 1, 0},
    [MAGMA_CMD_CODETIME] = {"codetime", "", "times EXL3's 2-bit decode against IQ2_XS on synthetic weights", 0, 0, 0},
    [MAGMA_CMD_INFO] = {"info", "", "the Mac's GPU and memory", 0, 0, 0},
    [MAGMA_CMD_SELFTEST] = {"selftest", "", "the engine's own tests", 0, 0, 0},
    [MAGMA_CMD_INSPECT] = {"inspect", "<gguf>", "the model's tensors and parameters", 1, 1, 0},
    [MAGMA_CMD_ROWS] = {"rows", "<gguf> <out prefix>", "writes decoded rows of the weights", 2, 2, 0},
    [MAGMA_CMD_NGRAM] = {"ngram", "<gguf> <token ids file>", "the n-gram draft's hits on a text", 2, 2, 0},
    [MAGMA_CMD_CACHESIM] = {"cachesim", "<gguf> <route trace> <budget GB>... (at most " STR(MAGMA_CACHESIM_BUDGETS) ")",
                            "replays a route trace through the expert cache's bookkeeping", 3,
                            2 + MAGMA_CACHESIM_BUDGETS, 0},
    [MAGMA_CMD_TOKENIZE] = {"tokenize", "<gguf> (<text file> <ids out>)...", "text to token ids", 3, MAGMA_ARGS_ANY, 1},
    [MAGMA_CMD_DETOKENIZE] = {"detokenize", "<gguf> (<ids file> <text out>)...", "token ids to text", 3,
                              MAGMA_ARGS_ANY, 1},
    [MAGMA_CMD_RENDER] = {"render", "<gguf> (<chat request json> <prompt out>)...",
                          "a chat request rendered as the model's prompt", 3, MAGMA_ARGS_ANY, 1},
    [MAGMA_CMD_REPLYPARSE] = {"replyparse", "<gguf> <reference replies jsonl> <out jsonl>",
                              "parses replies as the server does", 3, 3, 0},
    [MAGMA_CMD_TOOLGRAMMAR] = {"toolgrammar", "<tool schema cases json> <out jsonl>",
                               "tool schemas to GBNF as the server converts them", 2, 2, 0},
};

int magma_cmd_takes(magma_cmd c, magma_opt o) {
    return o > MAGMA_OPT_NONE && o < MAGMA_OPT_COUNT && (magma_opts[o].cmds >> c & 1);
}

magma_budget_opt magma_args_budget(const magma_args *a) {
    static const struct {
        magma_opt opt;
        magma_budget_mode mode;
        double unit;
    } modes[] = {{MAGMA_OPT_MEMORY, MAGMA_BUDGET_AT_MOST, 1073741824.0},
                 {MAGMA_OPT_KEEP_FREE, MAGMA_BUDGET_KEEP_FREE, 1073741824.0},
                 {MAGMA_OPT_CACHE, MAGMA_BUDGET_CACHE, 1e9}};
    // One at most: the registry's conflicts.
    for (size_t k = 0; k < sizeof modes / sizeof modes[0]; k++)
        if (magma_args_has(a, modes[k].opt))
            return (magma_budget_opt){modes[k].mode, (uint64_t)(magma_args_num(a, modes[k].opt) * modes[k].unit)};
    return (magma_budget_opt){MAGMA_BUDGET_AUTO, 0};
}

int magma_args_kv(const magma_args *a) {
    return magma_args_has(a, MAGMA_OPT_KV_V4)    ? 2
           : magma_args_has(a, MAGMA_OPT_KV_Q8)  ? 1
           : magma_args_has(a, MAGMA_OPT_KV_F16) ? 0
                                                 : -1;
}

static magma_opt find_opt(const char *s, int before, int cmd) {
    for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
        const magma_opt_def *d = &magma_opts[o];
        if (d->before != before || !(strcmp(s, d->name) == 0 || (d->alias && strcmp(s, d->alias) == 0))) continue;
        // Before the command the name alone decides; after it, the command's own option of that name.
        if (before || (d->cmds >> cmd & 1)) return (magma_opt)o;
    }
    return MAGMA_OPT_NONE;
}

static int parse_value(magma_opt o, const char *s, magma_optval *v) {
    const magma_opt_def *d = &magma_opts[o];
    v->text = s;
    v->word = 0;
    if (d->word && strcmp(s, d->word) == 0) {
        v->word = 1;
        v->num = 0;
        return 1;
    }
    char *end;
    errno = 0;
    switch (d->type) {
    case MAGMA_T_FLAG:
        return 0;
    case MAGMA_T_TEXT:
        return *s != '\0';
    case MAGMA_T_UINT:
    case MAGMA_T_INT: {
        if (d->type == MAGMA_T_UINT && (s[0] == '-' || s[0] == '+')) return 0;
        const long long n = strtoll(s, &end, 10);
        if (errno || *end || end == s || (double)n < d->min || (double)n > d->max) return 0;
        v->num = (double)n;
        return 1;
    }
    case MAGMA_T_REAL: {
        const double x = strtod(s, &end);
        if (errno || *end || end == s || !isfinite(x)) return 0;
        if ((d->flags & MAGMA_OF_MIN_OPEN) ? x <= d->min : x < d->min) return 0;
        if ((d->flags & MAGMA_OF_MAX_OPEN) ? x >= d->max : x > d->max) return 0;
        v->num = x;
        return 1;
    }
    }
    return 0;
}

int magma_opt_valid(magma_opt o, const char *s) {
    magma_optval v;
    return o > MAGMA_OPT_NONE && o < MAGMA_OPT_COUNT && magma_opts[o].type != MAGMA_T_FLAG && parse_value(o, s, &v);
}

static void print_cmd_list(FILE *out, uint64_t cmds) {
    int n = 0, total = 0;
    for (int c = 0; c < MAGMA_CMD_COUNT; c++) total += (int)(cmds >> c & 1);
    for (int c = 0; c < MAGMA_CMD_COUNT; c++) {
        if (!(cmds >> c & 1)) continue;
        fprintf(out, "%s%s", n == 0 ? "" : n == total - 1 ? " or " : ", ", magma_cmds[c].name);
        n++;
    }
}

// A number as the settings, the command line and the messages write it: whole numbers without a
// point, others in the shortest text that reads back as x (0.95, not 0.94999999999999996).
static void format_num(char *out, size_t n, magma_opt_type t, double x) {
    if (t == MAGMA_T_UINT || t == MAGMA_T_INT) {
        snprintf(out, n, "%.0f", x);
        return;
    }
    for (int digits = 1; digits <= 17; digits++) {
        snprintf(out, n, "%.*g", digits, x);
        if (strtod(out, NULL) == x) return;
    }
}

// Takes option o at argv[*i] with its value; 0, or 2 with the reason printed.
static int take(magma_args *a, magma_opt o, int argc, char **argv, int *i) {
    const magma_opt_def *d = &magma_opts[o];
    magma_optval *v = &a->v[o];
    if (v->set) {
        fprintf(stderr, "%s: given twice\n", d->name);
        return 2;
    }
    v->set = 1;
    if (d->type == MAGMA_T_FLAG) {
        v->num = 1;
        v->text = NULL;
        return 0;
    }
    if (*i + 1 >= argc || !parse_value(o, argv[*i + 1], v)) {
        fprintf(stderr, "%s needs %s", d->name, d->value);
        if (d->type == MAGMA_T_REAL || d->type == MAGMA_T_UINT || d->type == MAGMA_T_INT) {
            char lo[64], hi[64];
            format_num(lo, sizeof lo, d->type, d->min);
            format_num(hi, sizeof hi, d->type, d->max);
            fprintf(stderr, ", from %s%s to %s%s", lo, d->flags & MAGMA_OF_MIN_OPEN ? " (out)" : "", hi,
                    d->flags & MAGMA_OF_MAX_OPEN ? " (out)" : "");
        }
        fprintf(stderr, "\n");
        return 2;
    }
    (*i)++;
    return 0;
}

int magma_args_put(magma_args *a, magma_opt o, const char *text) {
    const magma_opt_def *d = &magma_opts[o];
    magma_optval v = {.set = 1, .num = 1};
    if (d->type != MAGMA_T_FLAG && !parse_value(o, text, &v)) return -1;
    a->v[o] = v;
    return 0;
}

int magma_args_bars(const magma_args *a, magma_opt o) {
    for (size_t g = 0; g < N_CONFLICTS; g++) {
        const magma_opt *m = conflicts[g].opt;
        int here = 0, other = 0;
        for (int x = 0; x < 4 && m[x]; x++) {
            if (m[x] == o) here = 1;
            else other |= a->v[m[x]].set;
        }
        if (here && other) return 1;
    }
    for (int k = 1; magma_opts[o].before && k < MAGMA_OPT_COUNT; k++)
        if (a->v[k].set && (magma_opts[k].flags & MAGMA_OF_ALONE)) return 1;
    return 0;
}

magma_cmd magma_cmd_find(const char *name) {
    if (strcmp(name, "list") == 0) return MAGMA_CMD_LS;
    int c = 0;
    while (c < MAGMA_CMD_COUNT && strcmp(name, magma_cmds[c].name) != 0) c++;
    return (magma_cmd)c;
}

int magma_args_read(int argc, char **argv, magma_args *a) {
    memset(a, 0, sizeof *a);
    int i = 1;
    for (; i < argc && argv[i][0] == '-'; i++) {
        const magma_opt o = find_opt(argv[i], 1, 0);
        if (o == MAGMA_OPT_NONE) {
            fprintf(stderr, "%s: no such option before the command (magma help)\n", argv[i]);
            return 2;
        }
        const int rc = take(a, o, argc, argv, &i);
        if (rc) return rc;
    }
    if (i >= argc) return 1;
    const magma_cmd c = magma_cmd_find(argv[i]);
    if (c == MAGMA_CMD_COUNT) return 1;
    a->cmd = c;
    if (!(a->pos = calloc((size_t)argc, sizeof *a->pos))) {
        fprintf(stderr, "out of memory\n");
        return 2;
    }
    for (i++; i < argc; i++) {
        magma_opt o = argv[i][0] == '-' ? find_opt(argv[i], 0, c) : MAGMA_OPT_NONE;
        // An option of before the command is taken after it too, where the command has it.
        if (o == MAGMA_OPT_NONE && argv[i][0] == '-' && !magma_cmd_takes((magma_cmd)c, o = find_opt(argv[i], 1, 0)))
            o = MAGMA_OPT_NONE;
        if (o != MAGMA_OPT_NONE) {
            const int rc = take(a, o, argc, argv, &i);
            if (rc) return rc;
        } else if (strncmp(argv[i], "--", 2) == 0) {
            fprintf(stderr, "%s: %s takes no such option (magma help %s)\n", argv[i], magma_cmds[c].name,
                    magma_cmds[c].name);
            return 2;
        } else {
            a->pos[a->n_pos++] = argv[i];
        }
    }
    return 0;
}

int magma_args_check(const magma_args *a) {
    const int c = (int)a->cmd;
    const magma_cmd_def *cd = &magma_cmds[c];
    if (a->n_pos < cd->min || a->n_pos > cd->max || (cd->pairs && (a->n_pos - 1) % 2)) {
        fprintf(stderr, "%s: wrong arguments\n", cd->name);
        magma_help(stderr, c);
        return 2;
    }
    int any_before = 0;
    for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
        const magma_opt_def *d = &magma_opts[o];
        if (!a->v[o].set) continue;
        if (d->before) {
            any_before |= o != MAGMA_OPT_PRINT_SETTINGS;
            if (!(d->cmds >> c & 1)) {
                fprintf(stderr, "%s goes before ", d->name);
                print_cmd_list(stderr, d->cmds);
                fprintf(stderr, "\n");
                return 2;
            }
        }
        if (d->state == MAGMA_OPT_DEPRECATED) fprintf(stderr, "warning: %s is deprecated: %s\n", d->name, d->help);
    }
    for (int o = 1; o < MAGMA_OPT_COUNT; o++)
        if (a->v[o].set && (magma_opts[o].flags & MAGMA_OF_ALONE) && any_before) {
            fprintf(stderr, "%s %s takes no option before the command\n", magma_cmds[c].name, magma_opts[o].name);
            return 2;
        }
    for (size_t g = 0; g < N_CONFLICTS; g++) {
        const magma_opt *m = conflicts[g].opt;
        for (int x = 0; x < 4 && m[x]; x++)
            for (int y = x + 1; y < 4 && m[y]; y++)
                if (a->v[m[x]].set && a->v[m[y]].set) {
                    fprintf(stderr, "%s and %s: one or the other (%s)\n", magma_opts[m[x]].name,
                            magma_opts[m[y]].name, conflicts[g].why);
                    return 2;
                }
    }
    for (size_t n = 0; n < N_NEEDS; n++)
        if (a->v[needs[n].opt].set && !a->v[needs[n].needs].set) {
            fprintf(stderr, "%s goes with %s\n", magma_opts[needs[n].opt].name,
                    magma_opts[needs[n].needs].name);
            return 2;
        }
    return 0;
}

int magma_args_parse(int argc, char **argv, magma_args *a) {
    const int rc = magma_args_read(argc, argv, a);
    return rc ? rc : magma_args_check(a);
}

void magma_args_free(magma_args *a) {
    free(a->pos);
    a->pos = NULL;
}

double magma_args_num(const magma_args *a, magma_opt o) {
    if (a->v[o].set) return a->v[o].num;
    return magma_opts[o].flags & MAGMA_OF_DEFAULT ? magma_opts[o].def : 0;
}

const char *magma_args_text(const magma_args *a, magma_opt o) {
    if (a->v[o].set) return a->v[o].text;
    return magma_opts[o].flags & MAGMA_OF_DEFAULT ? magma_opts[o].def_text : NULL;
}

int magma_args_has(const magma_args *a, magma_opt o) { return a->v[o].set; }

const char *magma_args_drafter(const magma_args *a, const char *gguf, char beside[PATH_MAX]) {
    const int found = magma_path_beside(gguf, ".dflash", beside);
    if (magma_args_has(a, MAGMA_OPT_DFLASH)) return magma_args_text(a, MAGMA_OPT_DFLASH);
    const int none = magma_args_has(a, MAGMA_OPT_NO_DRAFT) || magma_args_has(a, MAGMA_OPT_MTP) ||
                     magma_args_has(a, MAGMA_OPT_DRAFT);
    return found && !none ? beside : NULL;
}

void magma_args_sampling(const magma_args *a, magma_sampling *on, magma_sampling *off) {
    *on = (magma_sampling){.temp = (float)magma_args_num(a, MAGMA_OPT_TEMP),
                           .top_p = (float)magma_args_num(a, MAGMA_OPT_TOP_P),
                           .min_p = (float)magma_args_num(a, MAGMA_OPT_MIN_P),
                           .top_k = (int32_t)magma_args_num(a, MAGMA_OPT_TOP_K)};
    *off = *on;
    if (!magma_args_has(a, MAGMA_OPT_TEMP)) off->temp = 0.7f;
    if (!magma_args_has(a, MAGMA_OPT_TOP_P)) off->top_p = 0.8f;
}

static void print_opt_help(FILE *out, magma_opt o) {
    const magma_opt_def *d = &magma_opts[o];
    fprintf(out, "  %s%s%s%s%s: %s", d->name, d->alias ? ", " : "", d->alias ? d->alias : "", d->value ? " " : "",
            d->value ? d->value : "", d->help);
    if (d->flags & MAGMA_OF_DEFAULT) {
        if (d->def_text) fprintf(out, " (default %s)", d->def_text);
        else {
            char num[64];
            format_num(num, sizeof num, d->type, d->def);
            fprintf(out, " (default %s)", num);
        }
    }
    if (d->state == MAGMA_OPT_DIAGNOSTIC) fprintf(out, " [diagnostic]");
    if (d->state == MAGMA_OPT_DEPRECATED) fprintf(out, " [deprecated]");
    fprintf(out, "\n");
}

// The sections of the help, in the order of use: the everyday ones in the overview, the others in
// magma help advanced, which ends with every command in no section, the engine's measures and checks.
typedef struct {
    int advanced;
    const char *title;
    struct {
        magma_cmd cmd;
        const char *args, *brief;  // one line of 80 columns
    } c[8];  // up to the first with no brief
} help_section;

static const help_section help_sections[] = {
    {0, "Models",
     {{MAGMA_CMD_SETUP, "[<model>]", "prepare a model, or change its answers"},
      {MAGMA_CMD_LS, "", "list the models (also: list)"},
      {MAGMA_CMD_ADD, "<gguf> [<name>]", "add a model file as it is"},
      {MAGMA_CMD_DEFAULT, "<name>", "make a model the one serve starts with no name"},
      {MAGMA_CMD_RM, "<name>", "remove a model and the files made for it"}}},
    {0, "Use",
     {{MAGMA_CMD_SERVE, "[<model>]", "start the OpenAI-compatible server"},
      {MAGMA_CMD_BENCHMARK, "[<model>]", "measure a model's speed on this Mac"}}},
    {0, "This program",
     {{MAGMA_CMD_HELP, "[<command>]", "this list, or a command's arguments and options"},
      {MAGMA_CMD_UNINSTALL, "", "delete what magma made on this Mac"}}},
    {1, "Settings in a file",
     {{MAGMA_CMD_WIZARD, "[<file>]", "write the server's settings to a file"},
      {MAGMA_CMD_RUN, "<file>", "start what a settings file holds"}}},
    {1, "This Mac and the engine",
     {{MAGMA_CMD_INFO, "", "show the Mac's GPU and memory"},
      {MAGMA_CMD_SELFTEST, "", "run the engine's own tests"}}},
    {1, "Steps of setup, one by one",
     {{MAGMA_CMD_PROFILE, "<gguf>", "measure this Mac"},
      {MAGMA_CMD_REALIGN, "<gguf> <out>", "copy a model aligned to 4 KiB, for less CPU work"},
      {MAGMA_CMD_DRAFTER, "<folder> <out>", "convert a DFlash 2 drafter to GGUF"},
      {MAGMA_CMD_AHEAD, "<gguf>", "fit the read-ahead, for fewer waits on the SSD"},
      {MAGMA_CMD_RECOMMEND, "<gguf> ...", "measure the expert cache a model needs"}}},
    {1, "A model of your own", {{MAGMA_CMD_MIX, "<gguf> ...", "mix the experts of two quantizations"}}},
};

static void help_list(FILE *out, int advanced) {
    char listed[MAGMA_CMD_COUNT] = {0};
    fprintf(out, "usage: magma <command> [arguments] [options]\n");
    for (size_t s = 0; s < sizeof help_sections / sizeof *help_sections; s++) {
        const help_section *h = &help_sections[s];
        if (h->advanced == advanced) fprintf(out, "\n%s\n", h->title);
        for (size_t k = 0; k < sizeof h->c / sizeof *h->c && h->c[k].brief; k++) {
            listed[h->c[k].cmd] = 1;
            if (h->advanced == advanced)
                fprintf(out, "  %-10s %-15s  %s\n", magma_cmds[h->c[k].cmd].name, h->c[k].args, h->c[k].brief);
        }
    }
    if (advanced) {
        // Their own help lines, which keep to 80 columns here (selftest).
        fprintf(out, "\nMeasures and checks of the engine\n");
        for (int c = 0; c < MAGMA_CMD_COUNT; c++)
            if (!listed[c]) fprintf(out, "  %-13s  %s\n", magma_cmds[c].name, magma_cmds[c].help);
    }
    fprintf(out, "\nmagma help <command>: its arguments and options\n");
    if (advanced) fprintf(out, "magma help: the everyday commands\n");
    else fprintf(out, "magma help advanced: settings files, the steps of setup, checks of the engine\n");
}

void magma_help(FILE *out, int cmd) {
    if (cmd < 0 || cmd >= MAGMA_CMD_COUNT) {
        help_list(out, cmd == MAGMA_HELP_ADVANCED);
        return;
    }
    fprintf(out, "usage: magma [options] %s%s%s [options]\n%s\n", magma_cmds[cmd].name,
            *magma_cmds[cmd].args ? " " : "", magma_cmds[cmd].args, magma_cmds[cmd].help);
    for (int before = 1; before >= 0; before--) {
        int n = 0;
        for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
            if (magma_opts[o].before != before || !magma_cmd_takes((magma_cmd)cmd, (magma_opt)o)) continue;
            if (n++ == 0) fprintf(out, before ? "options before the command:\n" : "options:\n");
            print_opt_help(out, (magma_opt)o);
        }
    }
    for (size_t g = 0; g < N_CONFLICTS; g++) {
        const magma_opt *m = conflicts[g].opt;
        if (!magma_cmd_takes((magma_cmd)cmd, m[0]) || !magma_cmd_takes((magma_cmd)cmd, m[1])) continue;
        fprintf(out, "one of");
        for (int x = 0; x < 4 && m[x]; x++) fprintf(out, " %s", magma_opts[m[x]].name);
        fprintf(out, " (%s)\n", conflicts[g].why);
    }
}

magma_opt magma_opt_needed(magma_opt o) {
    for (size_t k = 0; k < N_NEEDS; k++)
        if (needs[k].opt == o) return needs[k].needs;
    return MAGMA_OPT_NONE;
}

// Whether the option o needs is set in a, or o needs none.
static int need_met(const magma_args *a, magma_opt o) {
    const magma_opt need = magma_opt_needed(o);
    return need == MAGMA_OPT_NONE || a->v[need].set;
}

// An option's value as given, else its default, as text; NULL when it has neither. *word is set for
// a text or a word, which JSON quotes, and not for a number, written in num. Not for a flag.
static const char *value_text(const magma_opt_def *d, const magma_optval *v, char num[64], int *word) {
    *word = v->set ? v->word || d->type == MAGMA_T_TEXT : (d->flags & MAGMA_OF_DEFAULT) && d->def_text;
    if (*word) return v->set ? v->text : d->def_text;
    if (!v->set && !(d->flags & MAGMA_OF_DEFAULT)) return NULL;
    format_num(num, 64, d->type, v->set ? v->num : d->def);
    return num;
}

void magma_args_print(FILE *out, const magma_args *a) {
    fprintf(out, "command %s\n", magma_cmds[a->cmd].name);
    for (int p = 0; p < a->n_pos; p++) fprintf(out, "arg %s\n", a->pos[p]);
    for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
        const magma_opt_def *d = &magma_opts[o];
        if (o == MAGMA_OPT_PRINT_SETTINGS || !magma_cmd_takes(a->cmd, (magma_opt)o)) continue;
        const magma_optval *v = &a->v[o];
        char num[64];
        int word;
        const char *shown = d->type == MAGMA_T_FLAG ? (v->set ? "on" : "off") : value_text(d, v, num, &word);
        fprintf(out, "%s %s\n", d->name, shown ? shown : "unset");
    }
}

static int put_string(magma_bytes *b, const char *s) { return magma_json_quote(b, s, strlen(s)); }

int magma_settings_write(const char *path, const magma_args *a, char *err, size_t err_len) {
    magma_bytes b = {0};
    int bad = magma_bytes_puts(&b, "{\n  \"magma\": \"settings\",\n  \"version\": 1,\n  \"command\": ") ||
              put_string(&b, magma_cmds[a->cmd].name) || magma_bytes_puts(&b, ",\n  \"args\": [");
    for (int p = 0; p < a->n_pos && !bad; p++) bad = magma_bytes_puts(&b, p ? ", " : "") || put_string(&b, a->pos[p]);
    bad = bad || magma_bytes_puts(&b, "],\n  \"options\": {");
    int n = 0;
    for (int o = 1; o < MAGMA_OPT_COUNT && !bad; o++) {
        const magma_opt_def *d = &magma_opts[o];
        if (d->state == MAGMA_OPT_DIAGNOSTIC || !magma_cmd_takes(a->cmd, (magma_opt)o)) continue;
        const magma_optval *v = &a->v[o];
        bad = magma_bytes_puts(&b, n++ ? ",\n    \"" : "\n    \"") || magma_bytes_puts(&b, d->name + 2) ||
              magma_bytes_puts(&b, "\": ");
        if (bad) break;
        if (d->type == MAGMA_T_FLAG) {
            bad = magma_bytes_puts(&b, v->set ? "true" : "false");
            continue;
        }
        // A default whose needed option is unset stays null: read back as given, it would be refused.
        char num[64];
        int word = 0;
        const char *t = v->set || need_met(a, (magma_opt)o) ? value_text(d, v, num, &word) : NULL;
        bad = word ? put_string(&b, t) : magma_bytes_puts(&b, t ? t : "null");
    }
    bad = bad || magma_bytes_puts(&b, n ? "\n  }\n}\n" : "}\n}\n");
    if (bad) magma_errf(err, err_len, "out of memory");
    const int rc = bad ? -1 : magma_file_replace(path, b.p, b.n, err, err_len);
    free(b.p);
    return rc;
}

magma_opt magma_opt_by_key(magma_cmd c, const char *key) {
    for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
        const char *name = magma_opts[o].name;
        if (magma_cmd_takes(c, (magma_opt)o) && name[1] == '-' && strcmp(name + 2, key) == 0) return (magma_opt)o;
    }
    return MAGMA_OPT_NONE;
}

int magma_opt_to_json(magma_bytes *b, magma_opt o, const char *text) {
    const magma_opt_def *d = &magma_opts[o];
    magma_optval v;
    char num[64];
    if (d->type == MAGMA_T_FLAG) return magma_bytes_puts(b, "true");
    if (!parse_value(o, text, &v) || v.word || d->type == MAGMA_T_TEXT) return put_string(b, text);
    format_num(num, sizeof num, d->type, v.num);
    return magma_bytes_puts(b, num);
}

static int push(char ***v, int *n, const char *s) {
    char **more = realloc(*v, (size_t)(*n + 2) * sizeof **v);
    if (!more) return -1;
    *v = more;
    if (!(more[*n] = strdup(s))) return -1;
    more[++*n] = NULL;
    return 0;
}

int magma_opt_from_json(magma_opt o, const magma_json *j, char num[64], const char **text, char *err, size_t err_len) {
    const magma_opt_def *d = &magma_opts[o];
    *text = NULL;
    switch (j->type) {
    case MAGMA_J_NULL:
        return 0;
    case MAGMA_J_BOOL:
        if (d->type != MAGMA_T_FLAG) break;
        if (j->b) *text = "true";
        return 0;
    case MAGMA_J_INT:
    case MAGMA_J_FLOAT:
        if (d->type == MAGMA_T_FLAG || d->type == MAGMA_T_TEXT) break;
        if (j->type == MAGMA_J_INT) snprintf(num, 64, "%lld", (long long)j->i);
        else format_num(num, 64, MAGMA_T_REAL, j->f);  // a fraction on a whole option stays, to be refused
        *text = num;
        return 0;
    case MAGMA_J_STRING:
        if (d->type != MAGMA_T_TEXT && !d->word) break;
        if (strlen(j->str.s) != j->str.len) break;
        *text = j->str.s;
        return 0;
    default:
        break;
    }
    magma_errf(err, err_len, "option %s: %s", d->name + 2,
               d->type == MAGMA_T_FLAG   ? "true or false"
               : d->type == MAGMA_T_TEXT ? "a string or null"
               : d->word                 ? "a number, the word, or null"
                                         : "a number or null");
    return -1;
}

// Appends option o's value from the settings file as the command line would carry it; 0, or -1 with
// the reason in err.
static int push_opt(char ***v, int *n, magma_opt o, const magma_json *j, char *err, size_t err_len) {
    char num[64];
    const char *text;
    if (magma_opt_from_json(o, j, num, &text, err, err_len) != 0) return -1;
    if (!text) return 0;
    if (push(v, n, magma_opts[o].name) || (magma_opts[o].type != MAGMA_T_FLAG && push(v, n, text))) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    return 0;
}

int magma_settings_argv(const char *path, const char *argv0, int *argc, char ***argv, char *err, size_t err_len) {
    size_t len;
    char *text = magma_file_read(path, 1u << 20, &len, err, err_len);
    if (!text) return -1;
    char perr[256];
    magma_json_doc *doc = magma_json_parse(text, len, perr, sizeof perr);
    free(text);
    if (!doc) {
        magma_errf(err, err_len, "%s: %s", path, perr);
        return -1;
    }
    const magma_json *r = magma_json_root(doc), *cmd = magma_json_get(r, "command"),
                     *args = magma_json_get(r, "args"), *opts = magma_json_get(r, "options"),
                     *ver = magma_json_get(r, "version");
    char **v = NULL;
    int n = 0, rc = -1, c = 0;
    if (!magma_json_is_string(magma_json_get(r, "magma"), "settings") || !ver || ver->type != MAGMA_J_INT ||
        ver->i != 1 || !cmd || cmd->type != MAGMA_J_STRING || (args && args->type != MAGMA_J_ARRAY) ||
        (opts && opts->type != MAGMA_J_OBJECT)) {
        magma_errf(err, err_len, "%s: not a magma settings file of version 1 (keys magma, version, command, args, "
                   "options)", path);
        goto done;
    }
    for (size_t k = 0; k < r->obj.n; k++) {
        const char *key = r->obj.k[k]->str.s;
        if (strcmp(key, "magma") && strcmp(key, "version") && strcmp(key, "command") && strcmp(key, "args") &&
            strcmp(key, "options")) {
            magma_errf(err, err_len, "%s: unknown key %s", path, key);
            goto done;
        }
    }
    while (c < MAGMA_CMD_COUNT && strcmp(cmd->str.s, magma_cmds[c].name) != 0) c++;
    if (c == MAGMA_CMD_COUNT || c == MAGMA_CMD_RUN || c == MAGMA_CMD_WIZARD || c == MAGMA_CMD_HELP) {
        magma_errf(err, err_len, "%s: command %s cannot be run from settings", path, cmd->str.s);
        goto done;
    }
    // Every key names an option the command takes.
    for (size_t k = 0; opts && k < opts->obj.n; k++) {
        const char *key = opts->obj.k[k]->str.s;
        if (magma_opt_by_key((magma_cmd)c, key) == MAGMA_OPT_NONE) {
            magma_errf(err, err_len, "%s: %s takes no option %s", path, magma_cmds[c].name, key);
            goto done;
        }
    }
    if (push(&v, &n, argv0)) goto oom;
    for (int before = 1; before >= 0; before--) {
        if (!before) {
            if (push(&v, &n, magma_cmds[c].name)) goto oom;
            for (size_t p = 0; args && p < args->arr.n; p++) {
                const magma_json *s = args->arr.v[p];
                if (s->type != MAGMA_J_STRING || strlen(s->str.s) != s->str.len) {
                    magma_errf(err, err_len, "%s: args holds strings only", path);
                    goto done;
                }
                if (push(&v, &n, s->str.s)) goto oom;
            }
        }
        for (int o = 1; o < MAGMA_OPT_COUNT; o++) {
            const magma_opt_def *d = &magma_opts[o];
            if (d->before != before || !magma_cmd_takes((magma_cmd)c, (magma_opt)o)) continue;
            const magma_json *j = magma_json_get(opts, d->name + 2);
            if (j && push_opt(&v, &n, (magma_opt)o, j, err, err_len)) goto done;
        }
    }
    *argc = n;
    *argv = v;
    v = NULL;
    rc = 0;
    goto done;
oom:
    magma_errf(err, err_len, "out of memory");
done:
    for (int k = 0; v && k < n; k++) free(v[k]);
    free(v);
    magma_json_free(doc);
    return rc;
}

void magma_print_command(FILE *out, int argc, char **argv) {
    for (int i = 0; i < argc; i++) {
        const char *s = argv[i];
        int plain = *s != '\0';
        for (const char *p = s; *p && plain; p++)
            plain = (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || (*p >= '0' && *p <= '9') ||
                    strchr("_@%+=:,./-", *p) != NULL;
        fputs(i ? " " : "", out);
        if (plain) {
            fputs(s, out);
            continue;
        }
        fputc('\'', out);
        for (const char *p = s; *p; p++) {
            if (*p == '\'') fputs("'\\''", out);
            else fputc(*p, out);
        }
        fputc('\'', out);
    }
    fputc('\n', out);
}
