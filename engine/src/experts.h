// The expert weights in memory the engine owns, in place of the file mapping: per
// class of the cache (cache.h) three shared GPU buffers, the pools of the gate, up and down slices,
// with one slot per cached expert (some lent to the staging sets while a batched prompt runs), and
// the slot table the gathered product reads
// (magma_k_matvec_id). The pools are filled from the file with uncached reads (F_NOCACHE), so the
// file's pages do not take the same memory a second time: all at once when the cache holds every
// expert, else expert by expert as the forward routes to them (magma_experts_load).
#ifndef MAGMA_EXPERTS_H
#define MAGMA_EXPERTS_H

#include "b3.h"
#include "cache.h"
#include "gpu.h"
#include "model.h"

typedef struct magma_experts magma_experts;

// The size of each read that fills a cache holding every expert; the hardware profile measures
// reads of this size to choose how many threads make them.
#define MAGMA_FILL_CHUNK ((uint64_t)8 << 20)

// An uncached read (F_NOCACHE) goes straight from the SSD to the caller's memory only when its
// file offset and its length are on the device's block grid; off it, the kernel sends the whole
// read through the file cache and copies it, at twice the kernel's CPU time.
// A GGUF aligns its tensors to 32 bytes, so an expert's slice is off the grid:
// magma_read_aligned reads the blocks around it into bounce and copies the slice out. 4 KiB is
// this Mac's APFS block and a multiple of any smaller one; on a larger block the read is correct
// and goes through the file cache as before.
#define MAGMA_READ_BLOCK 4096
#define MAGMA_READ_PAGE 16384
// The bounce buffers a cache keeps, one per thread reading at once; libdispatch runs a step's
// slices on at most one thread a core, and a read finding none free goes unaligned.
#define MAGMA_EXPERTS_BOUNCE 16
// The bytes of bounce a read of len bytes needs, a multiple of MAGMA_READ_BLOCK.
uint64_t magma_read_aligned_bytes(uint64_t len);
// len bytes of fd from off into dst, by one read of the blocks around them into bounce, which is
// aligned to MAGMA_READ_PAGE and of magma_read_aligned_bytes(len) bytes at least; straight into
// dst when off and len are on the grid already. Returns 0, or the errno of the failed read (EIO
// when the file ends before the slice does).
int magma_read_aligned(int fd, uint8_t *dst, uint64_t len, uint64_t off, uint8_t *bounce);

// A cache of `budget` bytes of experts; at or above their total it holds every expert, all read
// here on fill_threads threads (1 to MAGMA_PROFILE_MAX_THREADS); below, it starts empty and
// magma_experts_load reads the experts as they are routed to. m must be opened from
// a file (magma_model_open) and outlive the cache. n_b3 above 0 also holds the n_b3 best of the
// experts the file keeps at 3 bits (b3.h), in memory past the budget: their slot table entries are
// below -1, so the cache never reads or evicts them. NULL with the reason in err.
magma_experts *magma_experts_new(magma_gpu *gpu, const magma_model *m, uint64_t budget, uint32_t n_b3,
                             uint32_t fill_threads, char *err, size_t err_len);
// The smallest budget under the experts' total that magma_experts_new accepts for m:
// one whose every class keeps a step's slots or the staging sets' own, the more of the two, which
// it lends each batched prompt (magma_cache_floor; no step runs while they are lent), and
// with area above 0 room to lend each prompt an area of area bytes (magma_experts_keep_area); the
// experts' total when that is above it. 0, or -1 with the reason in err.
int magma_experts_floor(const magma_model *m, uint64_t area, uint64_t *floor, char *err, size_t err_len);
void magma_experts_free(magma_experts *x);
const magma_cache *magma_experts_cache(const magma_experts *x);
// Layer il's pool of projection proj, one slot every expert_bytes[proj] bytes; its number of slots;
// and its row of the slot table, n_expert int32.
magma_arg magma_experts_pool(const magma_experts *x, uint32_t il, int proj);
uint32_t magma_experts_slots(const magma_experts *x, uint32_t il);
magma_arg magma_experts_table(const magma_experts *x, uint32_t il);
// Layer il's pools of its experts held at 3 bits, as magma_b3_pools gives them; 0 with none.
int magma_experts_b3(const magma_experts *x, uint32_t il, magma_arg pool[MAGMA_B3_POOLS]);
// The reads magma_experts_new made: bytes and seconds.
void magma_experts_fill_stats(const magma_experts *x, uint64_t *bytes, double *seconds);

// One step of layer il (magma_cache_step): the ids[0..n) not cached take slots, evicting the least
// recently used, and their three projections are read from the file into them, in parallel and
// uncached, before the slot table points at them. No GPU work may read the slots meanwhile; the
// slots evicted belong to experts the step does not name. Returns the number of experts read, or
// -1 with the reason in err; after a failed read the slot table may point at a slot not read, so
// every later call is refused.
int magma_experts_load(magma_experts *x, uint32_t il, const int32_t *ids, uint32_t n, char *err, size_t err_len);
// magma_experts_load's two halves, for a caller with work to start between them: the step names the
// misses (room for n) and points the slot table at their slots, not read yet, and returns their count
// or -1; the read fills them, 0 or -1. Between the two nothing may read a miss's slot, on the GPU
// either; the slots of the step's other experts stay as they were.
int magma_experts_step(magma_experts *x, uint32_t il, const int32_t *ids, uint32_t n, magma_cache_miss *miss, char *err,
                       size_t err_len);
int magma_experts_read(magma_experts *x, uint32_t il, const magma_cache_miss *miss, uint32_t n_miss, char *err,
                       size_t err_len);
// Reads ahead the experts of a guess of layer il's next step (magma_cache_prefetch), at most max_new
// of them, while the GPU may read layer keep_il's step keep, whose slots are left alone, as are the
// slots of every other expert the GPU could read: the caller makes sure no other layer runs
// meanwhile. The next magma_experts_load of layer il counts the guessed experts it uses. Returns
// the number read, or -1 with the reason in err; a failed read refuses every later call, as in
// magma_experts_load.
int magma_experts_prefetch(magma_experts *x, uint32_t il, const int32_t *ids, uint32_t n, uint32_t max_new,
                         uint32_t keep_il, const int32_t *keep, uint32_t n_keep, char *err, size_t err_len);

// With a cache that does not hold every expert, a batched prompt reads the experts a layer needs
// and the cache has no room for into staging sets of this many slots a class,
// which the cache lends from its own slots for the prompt and gets back, free, when it ends:
// decode never runs while they are lent, so it has every slot of the budget. Two sets
// of 64 ran Qwen4's prompt 3% to 4% faster than two of 32 at a 6.59 GB cache; the
// larger sets come on need (MAGMA_EXPERTS_LEND).
#define MAGMA_EXPERTS_STAGE 32
// A batched prompt whose layers need a second staging round has this many slots a class more in
// each set, which the cache lends from its own until the prompt ends (magma_experts_lend):
// that prompt reads into sets of 64. Lent to every prompt they cost a large cache the decode
// after the prompt: at 7.97 GB the rounds were the same and decode after the prompt up to 3%
// slower, at 4.75 GB the prompt ran 9% faster. Fewer when a class is too small to lend them all
// (asked at each need), none when the sets hold every expert of a layer already.
#define MAGMA_EXPERTS_LEND 32
// The staging slots come in this many sets, each with a slot table of its own, so the host reads
// into one while the GPU still works from the other. The forward alternates
// between two, and fills both in one round when the GPU reads neither.
#define MAGMA_EXPERTS_STAGE_SETS 2
// At a batched prompt's start, more 0: every class's cache lends its last MAGMA_EXPERTS_STAGE_SETS
// sets of MAGMA_EXPERTS_STAGE slots to the staging sets (magma_cache_lend), its least recently used
// experts dropped, and the experts that moves are copied within the pools, so no GPU work may read
// the pools meanwhile; it fails when slots are lent already. Between two micro-batches, or at the
// start of a prompt run in groups in place of more 0, more 1: the sets take up to
// MAGMA_EXPERTS_LEND slots more each, as many as every class can lend, all its slots if need be;
// nothing when they have grown already or the model needs no more. magma_experts_return gives the slots
// back to the cache, free, and does nothing when none are lent. Both do nothing with a cache that
// holds every expert. Between the two magma_experts_load and magma_experts_prefetch are refused. 0,
// or -1 with the reason in err.
int magma_experts_lend(magma_experts *x, int more, char *err, size_t err_len);
// A batched prompt borrows an area of at least bytes for its scratch and,
// when it runs its micro-batches a group at a time, for the group's rows that
// scratch cannot hold (the first micro-batch's routes, the later ones' streams, routes and expert
// products): the cache's budget lowered for the prompt by
// the area, one expert a class and a page a pool (the least used experts dropped, as by
// magma_experts_resize), and the pools' pages past its slots, which keep their buffers, mapped
// again in a row under a buffer of their own, so the area costs no memory beyond the cache's. 1
// with the buffer in *area; 0 and NULL with a cache that holds every expert or would fall under
// its floor, the prompt then running a micro-batch at a time; -1 with the reason in err. Before
// magma_experts_lend, as a resize is refused while slots are lent; magma_experts_resize,
// magma_experts_rest and the steps are refused while the area is lent.
int magma_experts_lend_area(magma_experts *x, uint64_t bytes, magma_buf **area, char *err, size_t err_len);
// The cache keeps room to lend every prompt an area of bytes: refused now when its slots cannot,
// and from then on resize_range's least, and so magma_experts_resize's, grows to keep it lendable
// (magma_experts_floor with that area). Nothing with a cache that holds every expert or bytes 0. 0,
// or -1 with the reason in err.
int magma_experts_keep_area(magma_experts *x, uint64_t bytes, char *err, size_t err_len);
// The lent slots back to the cache, free, and the area let go, the cache's budget given back with
// the slots it regains free (their pages the area's last). 0, or -1 with the reason in err when the
// cache could not grow back.
int magma_experts_return(magma_experts *x, char *err, size_t err_len);
// The cache at another budget, as magma_experts_new counts it, with its experts kept:
// each pool becomes a buffer over more or less of its mapping, with no copy but of the
// experts that sat in the slots a class loses (magma_cache_resize), and the pages past a shorter
// pool go back to the system. The buffers of magma_experts_pool change, so no GPU work may read the
// pools meanwhile and a caller fetches them again. Returns 1 when the cache changed, 0 when it
// stays as it is: a cache that holds every expert, slots or an area lent to a prompt, the same slots as now,
// or a budget magma_experts_new would refuse or give every expert, or that leaves a class fewer
// slots than a step's or the staging sets' own, or one under magma_experts_resize_range's least;
// -1 with the reason in err, and every later call refused, when Metal or the system refuses a pool.
int magma_experts_resize(magma_experts *x, uint64_t budget, char *err, size_t err_len);
// The smallest and the largest budget magma_experts_resize takes, Metal's largest buffer aside;
// both 0 with a cache that holds every expert, which never changes.
void magma_experts_resize_range(const magma_experts *x, uint64_t *least, uint64_t *most);
// The warm window of magma serve. magma_experts_hold with on locks the pools in
// memory (mlock), so the system neither compresses nor swaps them between requests, until
// magma_experts_hold with 0 or magma_experts_rest; magma_experts_resize keeps a held cache held.
// Returns the bytes locked (0 when unlocking or with nothing to lock), or -1 with the reason in err
// and nothing locked: the caller goes on without the lock. magma_experts_rest empties the cache, the
// use counts kept, and maps its pools afresh, so they are no memory until written again and nothing
// of them reaches the swap; no GPU work may run during it. It returns the bytes given back, 0 with a
// cache that holds every expert or slots lent, -1 with the reason in err (a failed rest refuses every
// later call, as in magma_experts_load). A rested cache refuses the lock until magma_experts_wake,
// which reads nothing of the cache: the next prompt's misses fill the slots, and locking them before
// Metal has wired them for a run costs about 0.45 s a GB against 0.04 after. The experts at 3 bits
// are locked and given back with the cache, and the wake reads them again.
// The wake returns 1 if the cache was rested, else 0; -1 with the reason in err when it was and the
// experts at 3 bits could not be read: the cache then reads them at 2 as the others.
int64_t magma_experts_hold(magma_experts *x, int on, char *err, size_t err_len);
int64_t magma_experts_rest(magma_experts *x, char *err, size_t err_len);
int magma_experts_wake(magma_experts *x, char *err, size_t err_len);
// Fills the free slots from a use profile's counts (magma_cache.uses of an earlier
// start, [n_layer][n_expert]), the experts magma_cache_pick names, most used first, each at the
// least recent end of its class's list, so the most used end up the most recent. Read a window of
// picks at a time, layer by layer within it, with stop(ctx) asked before each layer's read: nonzero
// ends the warm there, the experts read so far kept. Then the cache's counts start at the profile's
// halved, so each start weighs its predecessors half. No GPU work may run meanwhile; the load
// statistics leave the warm out. Returns the experts read, their bytes in *bytes, 0 with a cache
// that holds every expert, or -1 with the reason in err (a failed read refuses every later call,
// as in magma_experts_load).
int64_t magma_experts_warm(magma_experts *x, const uint32_t *uses, int (*stop)(void *ctx), void *ctx, uint64_t *bytes,
                           char *err, size_t err_len);
// A start with no use profile: each class's free slots, but the ones a prompt borrows for its
// staging sets (magma_experts_lend), take whole layers, the class's layers in order and each
// layer's experts the cache lacks in id order, read as magma_experts_warm reads its picks; the
// cache's counts start at 0. A batched prompt's union names most of a layer's experts, so its
// first micro-batch finds the first layers cached instead of reading them with the GPU idle.
// Returns as magma_experts_warm.
int64_t magma_experts_fill(magma_experts *x, int (*stop)(void *ctx), void *ctx, uint64_t *bytes, char *err,
                           size_t err_len);
// A batched prompt's step of layer il (magma_cache_admit): ids, n strictly increasing expert ids, the
// union of the batch's routes at the layer. The cached ones are touched, the others take free slots
// while any are left and are read into them; the rest go to rest (room for n), their count to
// *n_rest, for magma_experts_stage. No GPU work may read the layer's slots meanwhile. Returns the
// number of experts read, or -1 with the reason in err; a failed read refuses every later call, as
// in magma_experts_load.
int magma_experts_admit(magma_experts *x, uint32_t il, const int32_t *ids, uint32_t n, int32_t *rest, uint32_t *n_rest,
                      char *err, size_t err_len);
// Layer il of a batched prompt's last group, after its magma_experts_admit (magma_cache_take):
// routes, n_expert counts, the group's routes to each of the layer's experts, and
// ids, the n experts the layer's staging rounds will read. Those the cache gives a slot are read by
// magma_experts_stage into it instead of a set's, so the prompt leaves the cache its last group's
// most routed experts with no read more; their slot table entries are written at the next
// magma_experts_admit or magma_experts_return, once the layer's products have ended. Returns their
// count, or -1 with the reason in err.
int magma_experts_take(magma_experts *x, uint32_t il, const uint32_t *routes, const int32_t *ids, uint32_t n,
                       char *err, size_t err_len);
// Layer il's staging slots a set at most: MAGMA_EXPERTS_STAGE or n_expert if fewer, plus
// MAGMA_EXPERTS_LEND for a model whose layers have more experts than the sets, 0 when the cache
// holds every expert; the slots a set has now, 0 until magma_experts_lend and after
// magma_experts_return; and the slots of its pools a gathered product may address, the cache's and
// every set's, the same number whether slots are lent or not.
uint32_t magma_experts_stage_slots(const magma_experts *x, uint32_t il);
uint32_t magma_experts_set_slots(const magma_experts *x, uint32_t il);
uint32_t magma_experts_pool_slots(const magma_experts *x, uint32_t il);
// Reads n distinct experts of layer il that the cache lacks into staging set set's slots 0 to
// n - 1, and points the set's table at them and every other expert at -1. Past
// magma_experts_set_slots of them the experts go on into the next set's slots, still through
// set's table, and that set's own table points nowhere: n is at most the slots of the sets from set
// on. Without ahead, the experts the layer's take gave a cache slot (magma_experts_take) are read
// there, the table pointing at it, and take no set's slot. ahead marks a guess, read before the
// layer's routes are known and one set's worth at most, which magma_experts_stage_join then
// matches against them. No GPU work may read the written sets' slots or tables meanwhile; another
// set's and the cache's may be read. 0, or -1 with the reason in err.
int magma_experts_stage(magma_experts *x, uint32_t il, uint32_t set, const int32_t *ids, uint32_t n, int ahead,
                      char *err, size_t err_len);
// After magma_experts_admit of layer il left rest[0..n_rest): when set holds a guess read ahead for
// this layer, its table keeps the guessed experts rest names, takes the layer's cached experts at
// their cache slots and points every other expert at -1, so one gathered product serves the cached
// experts and the guessed ones; rest is reordered, the experts the set lacks first, and their
// count is returned. A set without such a guess is left alone and n_rest is returned: its table is
// not the layer's. No GPU work may read the set's table meanwhile.
uint32_t magma_experts_stage_join(magma_experts *x, uint32_t il, uint32_t set, int32_t *rest, uint32_t n_rest);
// Set's staging table, n_expert int32: a slot table for the experts magma_experts_stage read into
// the set last, with the cached ones after magma_experts_stage_join.
magma_arg magma_experts_stage_table(const magma_experts *x, uint32_t set);
// What magma_experts_load did since the cache was made: steps, the steps that read (each a wait of
// the GPU on the SSD), experts and bytes read, seconds spent in the reads; magma_experts_admit's and
// magma_experts_stage's reads count among experts, bytes and seconds too. rounds and staged count
// magma_experts_stage's calls without ahead and the experts they read; staged_ahead the experts read
// with ahead, in staged_ahead_seconds, and staged_used those magma_experts_stage_join found among a
// layer's. magma_experts_prefetch's reads count among experts, bytes and seconds too, and apart in
// prefetched and prefetch_seconds; used counts the prefetched experts the next step named. lends
// counts magma_experts_lend's calls that lent slots, lend_evicted the experts they dropped from the
// cache and lend_moved those they copied to another slot; resizes, resize_evicted and resize_moved
// the same of the magma_experts_resize calls that changed the cache, in resize_seconds; area_lends
// the areas lent (magma_experts_lend_area), of area_bytes in all, area_evicted and area_moved what
// their resizes dropped and copied, area_seconds the lends and returns. taken counts the experts
// magma_experts_take gave a cache slot, in take_seconds, and taken_late those of them no staging
// round read, read when the take settled.
typedef struct {
    uint64_t steps, waits, experts, bytes;
    double seconds;
    uint64_t lends, lend_evicted, lend_moved;
    uint64_t resizes, resize_evicted, resize_moved;
    double resize_seconds;
    uint64_t area_lends, area_bytes, area_evicted, area_moved;
    double area_seconds;
    uint64_t rounds, staged;
    uint64_t staged_ahead, staged_used;
    double staged_ahead_seconds;
    uint64_t prefetched, used;
    double prefetch_seconds;
    uint64_t taken, taken_late;
    double take_seconds;
} magma_experts_stats;
magma_experts_stats magma_experts_load_stats(const magma_experts *x);

#endif
