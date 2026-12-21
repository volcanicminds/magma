#include "budget.h"

#include <math.h>
#include <string.h>

#include "gguf.h"

// GB rounded up to the hundredth, so a figure printed as the least to give is enough when typed back.
static double gb_up(uint64_t bytes) { return ceil((double)bytes / 1e7) / 100; }

int magma_budget_plan(const magma_budget_opt *o, const magma_profile *p, const magma_profile_cache *c, unsigned free_percent,
                    uint64_t fixed, uint64_t experts, uint64_t cache_floor, uint64_t lend, magma_budget *out,
                    char *err, size_t err_len) {
    memset(out, 0, sizeof *out);
    uint64_t budget, free_bytes;
    switch (o->mode) {
        case MAGMA_BUDGET_AUTO:
            if (free_percent > 100) {
                magma_errf(err, err_len, "auto budget: macOS's free memory read as %u%%, not a share", free_percent);
                return -1;
            }
            free_bytes = p->ram_bytes / 100 * free_percent;
            if (free_bytes <= MAGMA_AUTO_FREE + MAGMA_AUTO_RUN_EXTRA) {
                magma_errf(err, err_len,
                         "auto budget: %.2f GB free (%u%% of %.2f GB, as macOS counts it) less %.2f GB left free and "
                         "%.2f GB a run takes beyond its budget leave nothing; close apps or give the budget with "
                         "--memory or --keep-free",
                         free_bytes / 1e9, free_percent, p->ram_bytes / 1e9, MAGMA_AUTO_FREE / 1e9,
                         MAGMA_AUTO_RUN_EXTRA / 1e9);
                return -1;
            }
            budget = free_bytes - MAGMA_AUTO_FREE - MAGMA_AUTO_RUN_EXTRA;
            if (budget > fixed + experts + lend) budget = fixed + experts + lend;
            break;
        case MAGMA_BUDGET_AT_MOST: budget = o->bytes; break;
        case MAGMA_BUDGET_KEEP_FREE:
            if (o->bytes >= p->ram_bytes) {
                magma_errf(err, err_len, "keeping %.2f GB free leaves nothing of %.2f GB", o->bytes / 1e9,
                         p->ram_bytes / 1e9);
                return -1;
            }
            budget = p->ram_bytes - o->bytes;
            break;
        case MAGMA_BUDGET_CACHE: budget = fixed + (o->bytes < experts ? o->bytes : experts + lend); break;
        default:
            magma_errf(err, err_len, "budget mode %d unknown", (int)o->mode);
            return -1;
    }
    // Past Metal's working set the GPU's memory pages: the profile's value is the ceiling.
    if (budget > p->gpu_working_set_bytes) {
        budget = p->gpu_working_set_bytes;
        out->capped = 1;
    }
    if (budget <= fixed) {
        magma_errf(err, err_len,
                 "a budget of %.2f GB is not above the fixed part of %.2f GB (the weights but the routed experts, the "
                 "KV caches, states and buffers, the GPU overhead), so the expert cache gets nothing; give more "
                 "than %.2f GB (%.2f GiB)",
                 budget / 1e9, fixed / 1e9, fixed / 1e9, fixed / 1073741824.0);
        return -1;
    }
    out->budget = budget;
    out->cache = budget - fixed;
    if (out->cache >= experts + lend) {
        // Every expert held, so the forward holds the prompt's scratch the cache would lend.
        out->cache = experts;
        out->held = lend;
        out->all = 1;
    } else if (out->cache >= experts) {
        out->cache = experts - 1;  // streams, the largest cache that does
    }
    if (!out->all && out->cache < cache_floor) {
        // A floor at the experts' total streams nothing: the cache holds them all, the forward the scratch.
        const uint64_t need = cache_floor < experts ? cache_floor : experts + lend;
        magma_errf(err, err_len,
                 "a budget of %.2f GB leaves the expert cache %.2f GB, under the %.2f GB this model's cache needs at "
                 "the least (in each of its expert sizes one step's experts or the two staging sets a batched "
                 "prompt borrows, the more of the two, and the scratch it lends each prompt); give at least %.2f GB, "
                 "or a cache of at least %.2f GB",
                 budget / 1e9, out->cache / 1e9, gb_up(cache_floor), gb_up(fixed + need), gb_up(need));
        memset(out, 0, sizeof *out);
        return -1;
    }
    out->below_minimum = c && !out->all && out->cache < c->minimum;
    return 0;
}

uint64_t magma_budget_follow(uint64_t cache, uint64_t free_bytes, uint64_t floor, uint64_t ceiling) {
    const uint64_t rest = MAGMA_AUTO_FREE + MAGMA_FOLLOW_REST;
    uint64_t want = cache;
    if (free_bytes + MAGMA_FOLLOW_LOW < MAGMA_AUTO_FREE) {
        const uint64_t cut = rest - free_bytes;
        if (cache > floor) want = cache - floor > cut ? cache - cut : floor;
    } else if (free_bytes > MAGMA_AUTO_FREE + MAGMA_FOLLOW_HIGH) {
        const uint64_t add = free_bytes - rest < MAGMA_FOLLOW_GROW_STEP ? free_bytes - rest : MAGMA_FOLLOW_GROW_STEP;
        if (cache < ceiling) want = ceiling - cache > add ? cache + add : ceiling;
    }
    return (want > cache ? want - cache : cache - want) < MAGMA_FOLLOW_MIN_STEP ? cache : want;
}

uint64_t magma_budget_overhead(const magma_profile_cache *c) {
    return (c ? c->gpu_overhead : MAGMA_DEFAULT_GPU_OVERHEAD) + MAGMA_OVERHEAD_SPREAD;
}

int magma_budget_pick(const uint64_t *cache, const double *waits, int n, double token_ms, double wait_ms,
                    uint64_t *recommended, uint64_t *minimum, char *err, size_t err_len) {
    int ok = n > 0 && isfinite(token_ms) && token_ms > 0 && isfinite(wait_ms) && wait_ms >= 0;
    for (int i = 0; ok && i < n; i++) ok = isfinite(waits[i]) && waits[i] >= 0 && (i == 0 || cache[i] > cache[i - 1]);
    if (!ok) {
        magma_errf(err, err_len, "pricing: %d caches, a token of %g ms and a wait of %g ms are not caches ascending "
                 "with waits and times at or above 0", n, token_ms, wait_ms);
        return -1;
    }
    *recommended = *minimum = 0;
    for (int i = 0; i < n; i++) {
        const double share = token_ms / (token_ms + waits[i] * wait_ms);
        if (!*minimum && share >= MAGMA_MINIMUM_SHARE) *minimum = cache[i];
        if (!*recommended && share >= MAGMA_RECOMMEND_SHARE) *recommended = cache[i];
    }
    if (!*recommended) {
        magma_errf(err, err_len, "pricing: no cache keeps %.0f%% of the speed, not even the largest",
                 100 * MAGMA_RECOMMEND_SHARE);
        return -1;
    }
    return 0;
}
