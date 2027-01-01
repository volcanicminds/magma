// The expert cache's bookkeeping: which expert of which layer sits in which slot,
// and which slot a miss takes. It owns only its lists; the slot table it keeps up to date is the
// caller's memory, so the engine hands it the GPU buffer the gathered product reads (experts.h) and
// the replay of a route trace (magma cachesim) plain memory.
//
// Layers whose experts have the same gate, up and down sizes form a class. A class has slots of its
// own, each fitting exactly one of its experts, and replaces the least recently used among them:
// one set of slots at the largest size would pad every smaller expert (7.6% of each slot on
// Ornith, whose down slices are 303,104 bytes in 31 layers and 401,408 in 9). A budget below the
// experts' total is split at init in proportion to each class's expert bytes, so every class keeps
// about the same fraction of its experts, and never under min_slots, which a class of one layer
// takes from the others' shares; a resize splits it by the use counts (magma_cache_split),
// so a class whose layers route to few experts lends its room to one whose
// layers spread.
#ifndef MAGMA_CACHE_H
#define MAGMA_CACHE_H

#include <stddef.h>
#include <stdint.h>

#include "model.h"

// A class per layer at most: a file mixing expert types layer by layer (GSQ-RCO's IQ2_S, 17 classes
// in 40 layers) has many. Each class lends its own staging slots to a prompt (experts.h), so it
// keeps a step's slots and theirs.
#define MAGMA_CACHE_MAX_CLASSES MAGMA_MAX_LAYERS
#define MAGMA_CACHE_MAX_STEP 128  // experts one step may name: 16 a token (the reference's most) for 8 tokens
// Tokens one decode step may route (a speculative step, fwd.h's MAGMA_FWD_MAX_STEP): a step names
// at most n_expert_used experts per token.
#define MAGMA_CACHE_STEP_TOKENS 8
#define MAGMA_CACHE_BAD UINT32_MAX

typedef struct {
    uint64_t bytes[MAGMA_N_PROJ];  // one expert's slice of each projection
    uint32_t n_layer;            // layers in the class
    uint32_t n_slot, n_used;     // slots, and those holding an expert (always slots 0 to n_used - 1)
    int32_t *key;                // per slot: layer * n_expert + expert
    int32_t *prev, *next;        // per slot: the recency list, -1 at its ends
    int32_t head, tail;          // the most and the least recently used slot, -1 while none is used
} magma_cache_class;

typedef struct {
    int32_t expert, slot;
    int32_t evicted;  // the key of the expert the slot held, -1 for a free slot
} magma_cache_miss;

typedef struct {
    uint32_t n_layer, n_expert, step_max;
    uint32_t min_slots;  // the least a class is given: step_max, or more for what its owner lends of them
    uint32_t n_class;
    uint8_t class_of[MAGMA_MAX_LAYERS];
    uint32_t rank[MAGMA_MAX_LAYERS];  // the layer's index among its class's layers
    magma_cache_class cls[MAGMA_CACHE_MAX_CLASSES];
    // [n_layer][n_expert]: the expert's slot in its class's pools, -1 when not cached. Below -1 the
    // caller holds the expert itself, beside the cache (b3.h): never a miss, a slot's or counted in
    // uses. The caller writes those entries after the init or the fill, and nothing here changes them.
    int32_t *slot;
    uint32_t lent;  // the slots every class lent (magma_cache_lend) and its n_slot leaves out, 0 when none
    // [n_layer][n_expert], the use profile: the steps of magma_cache_step and the
    // batched prompts' unions of magma_cache_admit that named the expert, 0 at init; a guess
    // (magma_cache_prefetch) is no use. Without the unions a profile names only the generated tokens'
    // experts, too few to fill the slots, and a start's first prompt misses the rest.
    // The caller may set them, as from a saved profile; one call adds at most 1, so a
    // count halved at each start cannot overflow.
    uint32_t *uses;
    // A batched prompt's last group (magma_cache_take): [n_layer][n_expert]
    // the group's routes to each expert, valid for the layers scored since the last
    // magma_cache_return; the experts the last take gave a slot, n_pend of layer pend_il, whose slot
    // table entries wait for magma_cache_settle (room for n_expert); and the take's sort keys,
    // (n_layer + 1) * n_expert.
    uint32_t *routes;
    uint8_t scored[MAGMA_MAX_LAYERS];
    magma_cache_miss *pend;
    uint32_t n_pend, pend_il;
    uint64_t *take_keys;
} magma_cache;

// bytes[il]: one expert's slice of each projection in layer il. A budget (bytes) at or above the
// experts' total caches all of them. slot_table holds n_layer * n_expert int32, all set to -1 here.
// step_max: the most experts one step names (the model's n_expert_used), min_slots too. 0, or -1
// with the reason in err: a shape out of range, more than MAGMA_CACHE_MAX_CLASSES classes, or a
// budget under magma_cache_floor.
int magma_cache_init(magma_cache *c, uint32_t n_layer, uint32_t n_expert, uint32_t step_max,
                   const uint64_t (*bytes)[MAGMA_N_PROJ], uint64_t budget, int32_t *slot_table, char *err,
                   size_t err_len);
// As magma_cache_init with the model's layers, expert count and n_expert_used times
// MAGMA_CACHE_STEP_TOKENS experts per step; min_slots of 0, or under those, stands for them.
int magma_cache_init_model(magma_cache *c, const magma_model *m, uint32_t min_slots, uint64_t budget,
                         int32_t *slot_table, char *err, size_t err_len);
void magma_cache_free(magma_cache *c);
// The smallest budget magma_cache_init accepts for c's shape, whatever c's own budget: min_slots
// slots of every class, or the experts' total when a class has fewer experts than that.
uint64_t magma_cache_floor(const magma_cache *c);

// One expert of class k, and the bytes of all experts and of all slots.
uint64_t magma_cache_class_expert_bytes(const magma_cache_class *k);
uint64_t magma_cache_expert_bytes(const magma_cache *c);
uint64_t magma_cache_slot_bytes(const magma_cache *c);
// 1 when every expert has a slot of its own.
int magma_cache_holds_all(const magma_cache *c);
// Puts every expert in a slot, layer after layer within each class (slot rank * n_expert + expert),
// so that each layer's projection lands in its pool as one contiguous run of slots. 0, or -1 when
// the cache does not hold all.
int magma_cache_fill_all(magma_cache *c);
// Drops every cached expert, the slots and the counts kept. 0, or -1 while slots
// are lent or with a cache that holds every expert.
int magma_cache_empty(magma_cache *c);

// One step of layer il, least recently used first out: the cached experts
// of ids are touched in their order, then each miss takes a free slot, or else the least recently
// used one, which cannot be one of the step's own since a class holds at least step_max slots.
// ids: n distinct expert ids, n at most step_max. Writes the misses to out (room for n), updates
// the slot table and returns their count; MAGMA_CACHE_BAD, changing nothing, on a layer, id or count
// out of range or a repeated id.
uint32_t magma_cache_step(magma_cache *c, uint32_t il, const int32_t *ids, uint32_t n, magma_cache_miss *out);

// A guess of layer il's next step, taken while the GPU may read layer keep_il's step keep.
// Each id of ids not cached takes a free slot, or else the least recently used slot holding
// neither one of ids nor one of keep, and goes to the least recent end, so a wrong guess is the
// first to go at the next miss; the cached ones are not touched. Stops at the first miss with no
// such slot left, and after max_new misses given a slot: ids come most likely first, and a caller
// with time for few reads takes the first few the cache lacks. ids and keep: distinct expert ids
// each, at most step_max. Writes the misses given a slot to out (room for n), updates the slot
// table and returns their count; MAGMA_CACHE_BAD, changing nothing, on a layer, id or count out of
// range or a repeated id.
uint32_t magma_cache_prefetch(magma_cache *c, uint32_t il, const int32_t *ids, uint32_t n, uint32_t max_new,
                            uint32_t keep_il, const int32_t *keep, uint32_t n_keep, magma_cache_miss *out);

// A batched prompt's step of layer il, which replaces only experts no step or
// batch ever named: a batch's union covers most of a layer's experts, and an LRU over it would
// evict each expert just before its next use. The cached experts of ids are touched in their
// order, then each miss takes a free slot while one is left, then the slot of an expert of an
// earlier layer whose count (uses) is 0, as a fill leaves the ones a prompt does not route to
// (magma_cache_fill_marks), lowest slot first: no route named it, so no kernel reads its slot. An
// earlier layer only, since this batch has not named a later layer's experts yet. The misses left
// over go to rest, for the caller to read elsewhere. ids: n
// strictly increasing expert ids. Writes the misses given a slot to out and the others to rest
// (room for n each), updates the slot table, sets *n_rest and returns the count in out;
// MAGMA_CACHE_BAD, changing nothing, on a layer or id out of range or ids not increasing.
uint32_t magma_cache_admit(magma_cache *c, uint32_t il, const int32_t *ids, uint32_t n, magma_cache_miss *out,
                         int32_t *rest, uint32_t *n_rest);

// Layer il of a batched prompt's last group, after its magma_cache_admit:
// routes, n_expert counts, the group's routes to each of the layer's experts, scores the layer, and
// its misses ids, n distinct experts the cache lacks that the caller reads in any case (its staging
// rounds), take slots, most routed first, ties to the lower id: a free slot while one is left,
// else the slot of the expert of an earlier scored layer of the class with the fewest routes,
// ties to the lower slot, while those are fewer than the miss's. The fill leaves a prompt the
// first layers of each class whole and the last ones none, whose experts the decode then reads
// again; taken in every layer, the slots end the prompt holding each
// class's most routed experts of its last group. An earlier layer's products have ended, so its
// slots are free to take, but layer il's may still read its row of the slot table: a taken
// expert's entry stays -1 until magma_cache_settle, which the caller calls once they have ended
// and the taken experts are read into their slots. Writes the taken experts to out (room for n),
// with their slots, and returns their count; MAGMA_CACHE_BAD, changing nothing, on a layer or id out
// of range, a cached or repeated id, or a take not settled.
uint32_t magma_cache_take(magma_cache *c, uint32_t il, const uint32_t *routes, const int32_t *ids, uint32_t n,
                          magma_cache_miss *out);
// The slot table entries of the last take written; nothing without one. magma_cache_return
// settles too.
void magma_cache_settle(magma_cache *c);

// The experts a use profile's counts (uses, [n_layer][n_expert]) give the free slots:
// per class, of the experts not cached with a count above 0, the most used, at most the
// class's free slots; then all classes' picks most used first. Ties go to the lower key, layer *
// n_expert + expert. Writes the keys to keys (room for n_layer * n_expert) and returns their count;
// MAGMA_CACHE_BAD when out of memory.
uint32_t magma_cache_pick(const magma_cache *c, const uint32_t *uses, int32_t *keys);
// The experts a start with no use profile reads: per class, its free slots but its last keep take
// whole layers, the class's layers in order and each layer's experts not cached in id order. Sets
// marks ([n_layer][n_expert]) to 1 on them and 0 elsewhere, so that magma_cache_pick on marks names
// exactly them, and returns their count.
uint32_t magma_cache_fill_marks(const magma_cache *c, uint32_t keep, uint32_t *marks);

typedef struct {
    uint32_t cls;      // the class
    int32_t from, to;  // the expert's slot before and after
} magma_cache_move;

// 1 when every class has n slots to lend, all of them if need be: no step runs while they are lent
// (its caller refuses one, refused_lent in experts.c); 0 for n of 0 and while slots are lent.
int magma_cache_can_lend(const magma_cache *c, uint32_t n);
// Every class lends its last n slots until magma_cache_return: the caller's
// memory behind them serves something else meanwhile, a batched prompt's staging reads. A class
// holding more experts than the slots left loses the least recently used ones, and an expert in a
// lent slot moves to a slot freed below them, so the caller copies its bytes: the moves to out
// (room for n a class), the slot table updated. Returns their count; MAGMA_CACHE_BAD, changing
// nothing, unless magma_cache_can_lend.
uint32_t magma_cache_lend(magma_cache *c, uint32_t n, magma_cache_move *out);
// The lent slots back to their classes, free: whatever the caller wrote in them is no expert's. A
// take is settled and the scored layers forgotten, so the next prompt's takes score afresh.
void magma_cache_return(magma_cache *c);

// The slots magma_cache_init gives class k for a budget: its share in proportion to its bytes,
// rounded down to whole slots, and min_slots when that is fewer, which the other classes' shares
// pay; every expert of the class at or above the experts' total, 0 under magma_cache_floor.
uint32_t magma_cache_class_slots(const magma_cache *c, uint32_t k, uint64_t budget);
// The slots of every class for a budget, to slots (room for n_class), by the use counts uses
// ([n_layer][n_expert]): every class takes min_slots, then the most used experts a
// slot each wherever they sit while the budget lasts (a slot saves its expert's bytes at each use
// and costs as many), the rest going to the unused in proportion to each class's. With no counts
// (uses NULL or all 0), or at or above the experts' total, magma_cache_class_slots' split. 0, or -1
// when a class would hold fewer than min_slots or when out of memory.
int magma_cache_split(const magma_cache *c, const uint32_t *uses, uint64_t budget, uint32_t min_slots,
                      uint32_t *slots);
// The same with no class given more slots than it has now, a share past that left unspent: -1
// too when a class has fewer than min_slots.
int magma_cache_split_within(const magma_cache *c, const uint32_t *uses, uint64_t budget, uint32_t min_slots,
                             uint32_t *slots);
// The cache at another budget, its experts kept: every class takes the slots
// magma_cache_split gives it by the cache's own counts. A class left fewer slots than it has loses
// its last ones as in magma_cache_lend, the least recently used experts dropped and those in a
// lost slot moved below, the moves to out (room for the slots the classes lose); a class given
// more has them free past its own, so the caller's memory must reach them first. Returns the
// moves' count;
// MAGMA_CACHE_BAD, changing nothing, while slots are lent, with a cache that holds every expert,
// with a budget at or above the experts' total, with min_slots under step_max or when
// magma_cache_split refuses. The same budget with new counts may move slots between classes.
uint32_t magma_cache_resize(magma_cache *c, uint64_t budget, uint32_t min_slots, magma_cache_move *out);
// magma_cache_resize by magma_cache_split_within: no class grows, so the slots a class keeps stay
// within the memory it reaches now (an area's lend).
uint32_t magma_cache_shrink(magma_cache *c, uint64_t budget, uint32_t min_slots, magma_cache_move *out);
// Every class back to slots[k] (room for n_class), the slots it had before a shrink: an area's
// return gives the cache its shape before the prompt, not one split by the counts the prompt's
// unions added, which would move slots between classes for the generation after it. The new slots
// are free. 0, or -1 changing nothing while slots are lent or when a class would lose slots.
int magma_cache_grow(magma_cache *c, const uint32_t *slots);

#endif
