// The memory budget: what the engine may hold, chosen at start (auto's expert cache
// then follows the free memory, magma_budget_follow), split into the fixed part (the weights but the routed experts, the forward's KV
// caches, states and buffers, the model's GPU overhead from its cache line in the profile or the
// default without one) and the expert cache, which gets the rest. Three modes: auto (the default), use at most N, keep N of the
// Mac's memory free; and the expert cache's size given directly, for tests.
#ifndef MAGMA_BUDGET_H
#define MAGMA_BUDGET_H

#include <stddef.h>
#include <stdint.h>

#include "profile.h"

// The shares of the decode speed with every expert cached that `magma recommend` prices its two
// caches at: the recommended cache keeps 90% (Ornith measured 91% at 7.7 GB on a conversation about
// code), the minimum 75% (77% at 6 GB, Ornith's minimum).
#define MAGMA_RECOMMEND_SHARE 0.90
#define MAGMA_MINIMUM_SHARE 0.75

// Added to a model's measured GPU overhead when its budget is planned: runs of
// one build went up to 0.127 GB over the measure (Qwen4 at 256K 0.38 GB against 0.253; at 128K
// 0.33; an Ornith run of magma serve 0.47 against 0.395), and down to 0.23 under (Qwen4 at 128K
// run again, 0.02); only the side over the measure can end a run over its budget. The wired count
// is system-wide, so other processes' wiring is part of it. Bytes; the profile keeps the measure.
#define MAGMA_OVERHEAD_SPREAD 150000000ULL
// The GPU overhead counted for a model the profile has no cache line for, as on a Mac's first run:
// the largest measured on an M1 Pro, Ornith's 0.395 GB at its recommended cache (Qwen4 0.253 GB
// there). It changes with the engine's code (0.220 to 0.259 GB between nearby builds), so a cache
// line measured before a change to the engine can fall short. Another Mac's is
// unmeasured until magma recommend runs there. Bytes, Ornith's cache line in engine/profile.txt.
#define MAGMA_DEFAULT_GPU_OVERHEAD 394919936ULL
// What auto leaves of the memory macOS counts as free at start: about 2 to
// 3 GB for macOS and other work, a target, not a floor nor a ceiling. Bytes.
#define MAGMA_AUTO_FREE 2500000000ULL
// What a run takes of that free memory beyond its budget, the compressor's growth among it: 0.60
// to 1.46 GB in four runs of Qwen4 and Ornith,
// each carrying up to 0.34 GB from the whole percents read at both ends. Bytes.
#define MAGMA_AUTO_RUN_EXTRA 1200000000ULL
// An expert cache that follows the memory free during the run (the option
// --follow): it shrinks once the memory macOS counts as free is more than MAGMA_FOLLOW_LOW under
// MAGMA_AUTO_FREE and grows once it is more than MAGMA_FOLLOW_HIGH over it. Either change aims at
// MAGMA_AUTO_FREE plus MAGMA_FOLLOW_REST, between the two, so the reading after it calls for no
// other. The free memory is read in whole percents of the Mac's (0.17 GB each on 16 GB): the gap
// between the two thresholds holds four. Bytes.
#define MAGMA_FOLLOW_LOW 350000000ULL
#define MAGMA_FOLLOW_HIGH 500000000ULL
#define MAGMA_FOLLOW_REST 250000000ULL
// A smaller change is not worth its pools made anew (12 to 15 ms a GiB of pool).
// Bytes.
#define MAGMA_FOLLOW_MIN_STEP 100000000ULL
// The most the cache grows at once: a program at work that the system had just swapped out takes
// its memory back, and a cache grown by all of it at once fell 1.5 GB at the next reading.
// Bytes.
#define MAGMA_FOLLOW_GROW_STEP 500000000ULL

typedef enum {
    MAGMA_BUDGET_AUTO,       // the memory macOS counts as free at start less MAGMA_AUTO_FREE and MAGMA_AUTO_RUN_EXTRA
    MAGMA_BUDGET_AT_MOST,    // bytes: the most the engine holds
    MAGMA_BUDGET_KEEP_FREE,  // bytes: what the engine leaves of the Mac's memory, counted from the total, not
                           // from the memory free now, which macOS moves with its file cache and compressor
    MAGMA_BUDGET_CACHE,      // bytes: the expert cache itself
} magma_budget_mode;

typedef struct {
    magma_budget_mode mode;
    uint64_t bytes;  // per mode above; unused in auto
} magma_budget_opt;

typedef struct {
    uint64_t budget;    // what the engine may hold
    uint64_t cache;     // the expert cache's bytes, at most the experts' total
    uint64_t held;      // with all, the prompt's scratch the forward holds as the cache lends none (lend)
    int all;            // the cache holds every expert: nothing is read from the SSD after the start
    int capped;         // the budget was lowered to the profile's Metal working set
    int below_minimum;  // the cache is under the model's minimum: the engine warns
} magma_budget;

// Plans the budget for a model whose fixed part takes fixed bytes and whose routed experts take
// experts bytes, on the Mac of profile p, with c the model's cache line in p (NULL when it has
// none) and free_percent the share of the Mac's memory macOS counts as free now
// (magma_memory_free_percent, read before the engine takes any; auto's base, taken of the profile's
// memory so a profile lowered by hand stands for a smaller Mac; unused by the other modes). fixed
// holds magma_budget_overhead(c); cache_floor is the smallest expert cache under experts that the
// store accepts (magma_experts_floor); lend the prompt's scratch a streaming cache
// lends each prompt out of its own bytes (magma_fwd_prompt_bytes), which the
// forward holds beside a cache of every expert: every expert takes experts and lend bytes, and a
// cache between the two is experts less one byte, the largest that streams. 0, or -1 with the
// reason in err: auto with a
// share above 100 or with a free memory not above MAGMA_AUTO_FREE and MAGMA_AUTO_RUN_EXTRA, a memory
// to keep free at or above the Mac's, a budget that leaves the expert cache nothing or less than
// cache_floor without caching every expert.
int magma_budget_plan(const magma_budget_opt *o, const magma_profile *p, const magma_profile_cache *c, unsigned free_percent,
                    uint64_t fixed, uint64_t experts, uint64_t cache_floor, uint64_t lend, magma_budget *out,
                    char *err, size_t err_len);

// The expert cache a run holding cache bytes of it should hold with free_bytes counted as free
// now (the MAGMA_FOLLOW_ values above): cache itself between the two thresholds, else cache moved
// by free_bytes's distance from the resting point, up by MAGMA_FOLLOW_GROW_STEP at the most, not
// under floor nor over ceiling; cache again
// when that is a change under MAGMA_FOLLOW_MIN_STEP, or when cache is already past the limit on
// that side.
uint64_t magma_budget_follow(uint64_t cache, uint64_t free_bytes, uint64_t floor, uint64_t ceiling);

// The GPU overhead the fixed part holds for a model whose cache line is c: its measure, or
// MAGMA_DEFAULT_GPU_OVERHEAD when c is NULL, plus MAGMA_OVERHEAD_SPREAD.
uint64_t magma_budget_overhead(const magma_profile_cache *c);

// Prices the n caches of cache[] (bytes, ascending, the last holding every expert) at waits[] waits
// of the GPU on the SSD per token: a token takes token_ms with every expert cached plus wait_ms
// per wait. Gives the smallest cache that keeps MAGMA_RECOMMEND_SHARE of the speed with every expert
// cached and the smallest that keeps MAGMA_MINIMUM_SHARE. 0, or -1 with the reason in err when the
// inputs are not that.
int magma_budget_pick(const uint64_t *cache, const double *waits, int n, double token_ms, double wait_ms,
                    uint64_t *recommended, uint64_t *minimum, char *err, size_t err_len);

#endif
