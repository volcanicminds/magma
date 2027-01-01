#ifndef MAGMA_B3_H
#define MAGMA_B3_H

// The experts a file keeps at 3 bits beside their 2 (model.h's b3), ranked by what the better copy is worth. The best
// of them are held in memory beside the expert cache, which then neither reads nor evicts them: their entries in the
// slot table are -2 less their place in the layer's pools here, so neither a slot of the cache (0 and up) nor a miss (-1).
#include <stddef.h>
#include <stdint.h>

#include "budget.h"
#include "gpu.h"
#include "model.h"

typedef struct magma_b3 magma_b3;

// How many m keeps, 0 for most files, and the bytes the best n take in memory.
uint32_t magma_b3_count(const magma_model *m);
uint64_t magma_b3_bytes(const magma_model *m, uint32_t n);

// magma_budget_plan for a model that may have such experts: also gives the number of them to hold, and counts their
// bytes, *held, in the fixed part. Beside a cache that streams, as many of the best as fit in a MAGMA_B3_SHARE-th of its
// bytes without taking it under cache_floor; beside one of every expert, as many as leave it so. later: what the fixed
// part still grows by, past fixed, the cache's until then. Never more than limit. 0, or -1 with the reason in err.
#define MAGMA_B3_SHARE 6
int magma_b3_budget(const magma_model *m, const magma_budget_opt *o, const magma_profile *p, const magma_profile_cache *c,
                  unsigned free_percent, uint64_t fixed, uint64_t later, uint64_t experts, uint64_t cache_floor,
                  uint64_t lend, uint32_t limit, magma_budget *out, uint32_t *n, uint64_t *held, char *err, size_t err_len);

// The best n of m's, read from its file, uncached. m must outlive it. NULL with the reason in err.
magma_b3 *magma_b3_new(magma_gpu *gpu, const magma_model *m, uint32_t n, char *err, size_t err_len);
void magma_b3_free(magma_b3 *b);
// Layer il's pools: its experts' gates, ups and downs, then their scales, [n][gate out, up out, down in, down out] as
// halves. 0 and pool untouched when none of the layer's is held, or with b NULL.
#define MAGMA_B3_POOLS 4
int magma_b3_pools(const magma_b3 *b, uint32_t il, magma_arg pool[MAGMA_B3_POOLS]);
// Writes their entries into a slot table of [n_layer][n_expert], or with on 0 a miss's.
void magma_b3_mark(const magma_b3 *b, int32_t *slot, int on);
// Locks their pages in memory, or unlocks them: the bytes locked, or -1 with the reason in err.
int64_t magma_b3_hold(const magma_b3 *b, int on, char *err, size_t err_len);
// Gives their memory back and returns its bytes; load takes it again and reads them, 0 or -1 with the reason in err.
// No GPU work may read them at the call, nor the slot table name them between the two.
uint64_t magma_b3_drop(magma_b3 *b);
int magma_b3_load(magma_b3 *b, char *err, size_t err_len);

#endif
