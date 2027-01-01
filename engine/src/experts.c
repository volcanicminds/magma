#include "experts.h"

#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "gguf.h"
#include "profile.h"

struct magma_experts {
    const magma_model *m;
    magma_cache cache;
    magma_buf *table;
    magma_buf *pool[MAGMA_CACHE_MAX_CLASSES][MAGMA_N_PROJ];
    // With a cache that does not hold every expert each pool is a buffer over the start of a
    // mapping of the engine's own, long enough for every expert of the class and the staging
    // slots: the pool grows and shrinks in place, a new buffer over more or less of the mapping
    // (magma_experts_resize). NULL with every expert cached, the pools then Metal's own memory.
    uint8_t *reserve[MAGMA_CACHE_MAX_CLASSES][MAGMA_N_PROJ];
    uint64_t reserve_bytes[MAGMA_CACHE_MAX_CLASSES][MAGMA_N_PROJ];
    magma_gpu *gpu;
    magma_cache_move *resize_moves;  // room for magma_cache_resize's, NULL when the pools do not resize
    uint64_t budget;                 // magma_experts_new's or the last magma_experts_resize's that changed the cache
    // The area lent to a prompt (magma_experts_lend_area), NULL when none is: a buffer over a
    // mapping of area_len bytes at area_ptr, the pools' own pages past the cache's last slots.
    magma_buf *area;
    uint8_t *area_ptr;
    uint64_t area_len;
    uint32_t area_slots[MAGMA_CACHE_MAX_CLASSES];  // each class's slots before the area's lend, which its return restores
    uint64_t area_keep;                            // the area every prompt borrows, kept above the floor (magma_experts_keep_area)
    uint32_t stage;           // a set's slots per class, lent by the cache to every prompt; 0 when it holds every expert
    uint32_t lend;            // the slots a set has more on need, 0 when a layer's experts fit the sets without
    magma_cache_move *moves;    // room for magma_cache_lend's, NULL without staging slots
    magma_buf *stage_table;     // a set's n_expert int32 after the other's, NULL without staging slots
    // The layer whose guess each set holds since a magma_experts_stage with ahead, UINT32_MAX
    // without one or once magma_experts_stage_join took it.
    uint32_t set_ahead[MAGMA_EXPERTS_STAGE_SETS];
    magma_cache_miss *miss;     // n_expert: the reads of magma_experts_admit and magma_experts_stage
    // The last magma_experts_take's, of layer take_il (UINT32_MAX once settled): per expert of the
    // layer the cache slot it took and the staging rounds have not read it into yet, -1 elsewhere
    // (n_expert).
    int32_t *take_slot;
    uint32_t take_il;
    uint64_t fill_bytes;
    double fill_s;
    magma_experts_stats load;
    int broken;  // a read of magma_experts_load failed
    // The pools locked in memory (magma_experts_hold); macOS counts mlock calls on a
    // page, so a held cache is never locked twice. rested after magma_experts_rest, until the wake.
    int held, rested;
    magma_b3 *b3;  // the experts held at 3 bits beside the cache, NULL with none
    // The experts the last magma_experts_prefetch read, of layer ahead_il, until its next step.
    uint32_t ahead_il, n_ahead;
    int32_t ahead[MAGMA_CACHE_MAX_STEP];
    // Page-aligned buffers of bounce_bytes the slice reads go through (magma_read_aligned), each
    // made at its first use and held by one reading thread at a time.
    uint8_t *bounce[MAGMA_EXPERTS_BOUNCE];
    atomic_int bounce_busy[MAGMA_EXPERTS_BOUNCE];
    uint64_t bounce_bytes;
};

// Lets go of a lent area: its buffer, then, once Metal no longer holds it, its mapping, which only
// aliases the pools' pages (they stay theirs).
static void area_drop(magma_experts *x) {
    if (!x->area) return;
    magma_buf_free(x->area);
    magma_gpu_settle(x->gpu);
    mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)x->area_ptr, x->area_len);
    x->area = NULL;
    x->area_ptr = NULL;
    x->area_len = 0;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

// One job per layer and projection: its n_expert slices, contiguous in the file, into the run of
// slots magma_cache_fill_all gave the layer.
typedef struct {
    magma_experts *x;
    atomic_uint next;
    atomic_int failed;
    pthread_mutex_t lock;
    uint32_t bad_job;
    int bad_errno;
} fill_state;

static int read_all(int fd, uint8_t *dst, uint64_t len, uint64_t off) {
    while (len > 0) {
        const size_t want = len < MAGMA_FILL_CHUNK ? (size_t)len : (size_t)MAGMA_FILL_CHUNK;
        const ssize_t got = pread(fd, dst, want, (off_t)off);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return got == 0 ? EIO : errno;  // the file ends early, or the read fails
        dst += got;
        off += (uint64_t)got;
        len -= (uint64_t)got;
    }
    return 0;
}

uint64_t magma_read_aligned_bytes(uint64_t len) {
    return (len + 2 * MAGMA_READ_BLOCK + MAGMA_READ_BLOCK - 1) & ~(uint64_t)(MAGMA_READ_BLOCK - 1);
}

int magma_read_aligned(int fd, uint8_t *dst, uint64_t len, uint64_t off, uint8_t *bounce) {
    const uint64_t mask = MAGMA_READ_BLOCK - 1;
    if (((off | len) & mask) == 0) return read_all(fd, dst, len, off);
    const uint64_t a0 = off & ~mask, a1 = (off + len + mask) & ~mask, need = off - a0 + len;
    uint64_t done = 0;
    // The file may end inside the last block: a read short of a1 is whole once the slice is in.
    while (done < need) {
        const ssize_t got = pread(fd, bounce + done, (size_t)(a1 - a0 - done), (off_t)(a0 + done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return got == 0 ? EIO : errno;
        done += (uint64_t)got;
    }
    memcpy(dst, bounce + (off - a0), (size_t)len);
    return 0;
}

// A free bounce buffer, taken until bounce_drop; NULL when every one is held or memory is short,
// and the read then goes unaligned.
static uint8_t *bounce_take(magma_experts *x, uint32_t *held) {
    for (uint32_t i = 0; i < MAGMA_EXPERTS_BOUNCE; i++) {
        int idle = 0;
        if (!atomic_compare_exchange_strong(&x->bounce_busy[i], &idle, 1)) continue;
        void *mem = x->bounce[i];
        if (!mem && posix_memalign(&mem, MAGMA_READ_PAGE, (size_t)x->bounce_bytes) != 0) {
            atomic_store(&x->bounce_busy[i], 0);
            return NULL;
        }
        *held = i;
        return x->bounce[i] = mem;
    }
    return NULL;
}

static void bounce_drop(magma_experts *x, uint32_t held) { atomic_store(&x->bounce_busy[held], 0); }

static void *fill_worker(void *arg) {
    fill_state *st = arg;
    magma_experts *x = st->x;
    const magma_model *m = x->m;
    const uint32_t n_jobs = m->hp.n_layer * MAGMA_N_PROJ;
    for (;;) {
        const uint32_t j = atomic_fetch_add(&st->next, 1);
        if (j >= n_jobs || atomic_load(&st->failed)) break;
        const uint32_t il = j / MAGMA_N_PROJ;
        const int p = (int)(j % MAGMA_N_PROJ);
        const magma_cache_class *K = &x->cache.cls[x->cache.class_of[il]];
        const uint64_t len = (uint64_t)m->hp.n_expert * K->bytes[p];
        uint8_t *dst = (uint8_t *)magma_buf_ptr(x->pool[x->cache.class_of[il]][p]) +
                       (uint64_t)x->cache.rank[il] * m->hp.n_expert * K->bytes[p];
        const int e = read_all(m->gguf.fd, dst, len, magma_expert_offset(m, il, p, 0));
        if (e) {
            pthread_mutex_lock(&st->lock);
            if (!atomic_load(&st->failed)) {
                st->bad_job = j;
                st->bad_errno = e;
                atomic_store(&st->failed, 1);
            }
            pthread_mutex_unlock(&st->lock);
        }
    }
    return NULL;
}

static int fill(magma_experts *x, uint32_t n_threads, char *err, size_t err_len) {
    fill_state st = {.x = x};
    atomic_init(&st.next, 0);
    atomic_init(&st.failed, 0);
    pthread_mutex_init(&st.lock, NULL);
    pthread_t th[MAGMA_PROFILE_MAX_THREADS];
    int started = 0, rc = 0;
    const double t0 = now();
    for (; started < (int)n_threads; started++)
        if (pthread_create(&th[started], NULL, fill_worker, &st) != 0) break;
    if (started == 0) fill_worker(&st);  // no thread: read on this one
    for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
    x->fill_s = now() - t0;
    if (atomic_load(&st.failed)) {
        magma_errf(err, err_len, "expert cache: reading layer %u's %s experts: %s", st.bad_job / MAGMA_N_PROJ,
                 (const char *[]){"gate", "up", "down"}[st.bad_job % MAGMA_N_PROJ], strerror(st.bad_errno));
        rc = -1;
    } else {
        x->fill_bytes = magma_cache_expert_bytes(&x->cache);
    }
    pthread_mutex_destroy(&st.lock);
    return rc;
}

// A set's staging slots a class for n_expert experts a layer: MAGMA_EXPERTS_STAGE, or n_expert if fewer.
static uint32_t stage_of(uint32_t n_expert) { return n_expert < MAGMA_EXPERTS_STAGE ? n_expert : MAGMA_EXPERTS_STAGE; }

// The cache's bookkeeping for m: its classes keep a step's slots and the sets' that every prompt borrows, the more of
// the two, as no step runs while they are lent (refused_lent).
static int cache_init(magma_cache *c, const magma_model *m, uint64_t budget, int32_t *table, char *err, size_t err_len) {
    return magma_cache_init_model(c, m, MAGMA_EXPERTS_STAGE_SETS * stage_of(m->hp.n_expert), budget, table, err, err_len);
}

// The bytes of class k's pool of projection p with n_slot slots, the sets' included while lent,
// up to a whole page, as a buffer over the engine's own memory must be.
static uint64_t pool_bytes(const magma_experts *x, uint32_t k, int p, uint32_t n_slot) {
    const uint64_t page = (uint64_t)getpagesize(), bytes = (uint64_t)n_slot * x->cache.cls[k].bytes[p];
    return (bytes + page - 1) / page * page;
}

// Set's slot table, n_expert int32, in stage_table.
static int32_t *stage_table_of(const magma_experts *x, uint32_t set) {
    return (int32_t *)magma_buf_ptr(x->stage_table) + (size_t)set * x->m->hp.n_expert;
}

// What an area's lend takes beyond its bytes: a class's split rounds down to whole slots and a
// pool's tail starts at a page, so one expert and a page a pool more for every class make the
// tails hold the area whatever the rounding left over before.
static uint64_t area_slack(const magma_cache *c) {
    const uint64_t page = (uint64_t)getpagesize();
    uint64_t slack = 0;
    for (uint32_t k = 0; k < c->n_class; k++) slack += magma_cache_class_expert_bytes(&c->cls[k]) + MAGMA_N_PROJ * page;
    return slack;
}

// The budget that keeps an area of `area` bytes lendable above a cache's least of `least`: the
// slack twice, once for the lend and once for the rounding that leaves the slots under the budget.
static uint64_t area_least(const magma_cache *c, uint64_t least, uint64_t area) {
    return area ? least + area + 2 * area_slack(c) : least;
}

int magma_experts_floor(const magma_model *m, uint64_t area, uint64_t *floor, char *err, size_t err_len) {
    int32_t *table = malloc((size_t)m->hp.n_layer * m->hp.n_expert * sizeof *table);
    if (!table) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    magma_cache c;
    const int rc = cache_init(&c, m, UINT64_MAX, table, err, err_len);
    if (rc == 0) {
        const uint64_t total = magma_cache_expert_bytes(&c), least = area_least(&c, magma_cache_floor(&c), area);
        *floor = least < total ? least : total;
    }
    magma_cache_free(&c);
    free(table);
    return rc;
}

magma_experts *magma_experts_new(magma_gpu *gpu, const magma_model *m, uint64_t budget, uint32_t n_b3,
                             uint32_t fill_threads, char *err, size_t err_len) {
    if (!m->gguf.mapped) {
        magma_errf(err, err_len, "expert cache: the model was not opened from a file");
        return NULL;
    }
    if (fill_threads == 0 || fill_threads > MAGMA_PROFILE_MAX_THREADS) {
        magma_errf(err, err_len, "expert cache: %u fill threads, not 1 to %d", fill_threads, MAGMA_PROFILE_MAX_THREADS);
        return NULL;
    }
    magma_experts *x = calloc(1, sizeof *x);
    if (!x) {
        magma_errf(err, err_len, "out of memory");
        return NULL;
    }
    x->m = m;
    x->gpu = gpu;
    x->budget = budget;
    for (uint32_t s = 0; s < MAGMA_EXPERTS_STAGE_SETS; s++) x->set_ahead[s] = UINT32_MAX;
    const uint64_t n_table = (uint64_t)m->hp.n_layer * m->hp.n_expert;
    if (!(x->table = magma_buf_new(gpu, n_table * sizeof(int32_t)))) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    x->miss = calloc(m->hp.n_expert, sizeof *x->miss);
    x->take_slot = malloc(m->hp.n_expert * sizeof *x->take_slot);
    if (!x->miss || !x->take_slot) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    for (uint32_t e = 0; e < m->hp.n_expert; e++) x->take_slot[e] = -1;
    x->take_il = UINT32_MAX;
    if (cache_init(&x->cache, m, budget, magma_buf_ptr(x->table), err, err_len) != 0) goto fail;
    if (!magma_cache_holds_all(&x->cache)) {
        // The staging slots are the cache's own, lent to each prompt: every class keeps enough to
        // lend them (cache_init).
        const uint32_t stage = stage_of(m->hp.n_expert), base = MAGMA_EXPERTS_STAGE_SETS * stage;
        if (!(x->stage_table =
                  magma_buf_new(gpu, (uint64_t)MAGMA_EXPERTS_STAGE_SETS * m->hp.n_expert * sizeof(int32_t)))) {
            magma_errf(err, err_len, "out of memory");
            goto fail;
        }
        x->stage = stage;
        // More slots on need serve only a layer with more experts than the sets hold on their own;
        // whether a class can lend them is asked at each need, as resizes change its slots.
        if (m->hp.n_expert > base) x->lend = MAGMA_EXPERTS_LEND;
        if (!(x->moves = calloc((size_t)x->cache.n_class * MAGMA_EXPERTS_STAGE_SETS * (stage + x->lend),
                                sizeof *x->moves))) {
            magma_errf(err, err_len, "out of memory");
            goto fail;
        }
    }
    const int resizable = !magma_cache_holds_all(&x->cache);
    if (resizable) {
        uint64_t n_all = 0;
        for (uint32_t k = 0; k < x->cache.n_class; k++) n_all += (uint64_t)x->cache.cls[k].n_layer * m->hp.n_expert;
        if (!(x->resize_moves = calloc(n_all, sizeof *x->resize_moves))) {
            magma_errf(err, err_len, "out of memory");
            goto fail;
        }
    }
    for (uint32_t k = 0; k < x->cache.n_class; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const uint64_t bytes = pool_bytes(x, k, p, x->cache.cls[k].n_slot);
            if (bytes > magma_gpu_max_buffer(gpu)) {
                magma_errf(err, err_len, "expert cache: a pool of %llu bytes, over Metal's largest buffer of %llu",
                         (unsigned long long)bytes, (unsigned long long)magma_gpu_max_buffer(gpu));
                goto fail;
            }
            if (resizable) {
                const uint64_t most = pool_bytes(x, k, p, x->cache.cls[k].n_layer * m->hp.n_expert);
                void *base = mmap(NULL, most, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
                if (base == MAP_FAILED) {
                    magma_errf(err, err_len, "expert cache: mapping %llu bytes for a pool: %s", (unsigned long long)most,
                             strerror(errno));
                    goto fail;
                }
                x->reserve[k][p] = base;
                x->reserve_bytes[k][p] = most;
            }
            if (!(x->pool[k][p] = resizable ? magma_buf_wrap(gpu, x->reserve[k][p], bytes) : magma_buf_new(gpu, bytes))) {
                magma_errf(err, err_len, "expert cache: Metal refused a pool of %llu bytes", (unsigned long long)bytes);
                goto fail;
            }
        }
    for (uint32_t k = 0; k < x->cache.n_class; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const uint64_t need = magma_read_aligned_bytes(x->cache.cls[k].bytes[p]);
            if (need > x->bounce_bytes) x->bounce_bytes = need;
        }
    // Uncached: the reads bypass the file cache, which would otherwise keep a second copy.
    if (fcntl(m->gguf.fd, F_NOCACHE, 1) == -1) {
        magma_errf(err, err_len, "expert cache: F_NOCACHE: %s", strerror(errno));
        goto fail;
    }
    if (magma_cache_holds_all(&x->cache) && (magma_cache_fill_all(&x->cache) != 0 || fill(x, fill_threads, err, err_len) != 0))
        goto fail;
    // After the fill, which writes every entry of the slot table.
    if (n_b3) {
        if (!(x->b3 = magma_b3_new(gpu, m, n_b3, err, err_len))) goto fail;
        magma_b3_mark(x->b3, magma_buf_ptr(x->table), 1);
    }
    return x;
fail:
    magma_experts_free(x);
    return NULL;
}

void magma_experts_free(magma_experts *x) {
    if (!x) return;
    area_drop(x);
    magma_b3_free(x->b3);
    for (uint32_t k = 0; k < MAGMA_CACHE_MAX_CLASSES; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) magma_buf_free(x->pool[k][p]);
    // The buffers over the mappings are let go before the mappings themselves.
    if (x->resize_moves) magma_gpu_settle(x->gpu);
    for (uint32_t k = 0; k < MAGMA_CACHE_MAX_CLASSES; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++)
            if (x->reserve[k][p]) munmap(x->reserve[k][p], x->reserve_bytes[k][p]);
    free(x->resize_moves);
    magma_cache_free(&x->cache);
    magma_buf_free(x->table);
    magma_buf_free(x->stage_table);
    free(x->miss);
    free(x->take_slot);
    free(x->moves);
    for (uint32_t i = 0; i < MAGMA_EXPERTS_BOUNCE; i++) free(x->bounce[i]);
    free(x);
}

const magma_cache *magma_experts_cache(const magma_experts *x) { return &x->cache; }

magma_arg magma_experts_pool(const magma_experts *x, uint32_t il, int proj) {
    return (magma_arg){x->pool[x->cache.class_of[il]][proj], 0};
}

int magma_experts_b3(const magma_experts *x, uint32_t il, magma_arg pool[MAGMA_B3_POOLS]) {
    return magma_b3_pools(x->b3, il, pool);
}

uint32_t magma_experts_slots(const magma_experts *x, uint32_t il) { return x->cache.cls[x->cache.class_of[il]].n_slot; }

magma_arg magma_experts_table(const magma_experts *x, uint32_t il) {
    return (magma_arg){x->table, (uint64_t)il * x->m->hp.n_expert * sizeof(int32_t)};
}

void magma_experts_fill_stats(const magma_experts *x, uint64_t *bytes, double *seconds) {
    *bytes = x->fill_bytes;
    *seconds = x->fill_s;
}

// One read per miss and projection, spread over libdispatch's threads: a step names at most 8
// experts, 24 slices of about 300 KB, too few for the 8 MiB chunks of the fill to matter; a batched
// prompt's layer reads tens of experts, still slice by slice, each slice to a slot of its own.
// The SSD answers a group of reads sent together after about 0.24 ms, then about 0.18 ms an
// expert: standing threads in place of libdispatch's, or a slice cut into smaller reads, change
// neither.
typedef struct {
    magma_experts *x;
    uint32_t il;
    const magma_cache_miss *miss;
    atomic_int err;  // the first read's errno, 0 while none failed
} load_job;

static void load_slice(void *arg, size_t j) {
    load_job *L = arg;
    magma_experts *x = L->x;
    const uint32_t k = x->cache.class_of[L->il];
    const int p = (int)(j % MAGMA_N_PROJ);
    const magma_cache_miss *ms = &L->miss[j / MAGMA_N_PROJ];
    const uint64_t bytes = x->cache.cls[k].bytes[p];
    uint8_t *dst = (uint8_t *)magma_buf_ptr(x->pool[k][p]) + (uint64_t)ms->slot * bytes;
    const uint64_t off = magma_expert_offset(x->m, L->il, p, (uint32_t)ms->expert);
    uint32_t held = 0;
    // A slice on the read grid, as every expert slice of a file realigned to 4 KiB is
    // (realign.h), goes straight into its slot: no bounce buffer is taken.
    uint8_t *bounce = ((off | bytes) & (MAGMA_READ_BLOCK - 1)) == 0 ? NULL : bounce_take(x, &held);
    const int e = bounce ? magma_read_aligned(x->m->gguf.fd, dst, bytes, off, bounce)
                         : read_all(x->m->gguf.fd, dst, bytes, off);
    if (bounce) bounce_drop(x, held);
    int none = 0;
    if (e) atomic_compare_exchange_strong(&L->err, &none, e);
}

// Reads the n misses of layer il into their slots. After a failure the slot table may point at a
// slot not read, so every later load is refused.
static int read_misses(magma_experts *x, uint32_t il, const magma_cache_miss *miss, uint32_t n, char *err,
                       size_t err_len) {
    if (n == 0) return 0;
    load_job L = {.x = x, .il = il, .miss = miss};
    atomic_init(&L.err, 0);
    const double t0 = now();
    dispatch_apply_f(n * MAGMA_N_PROJ, DISPATCH_APPLY_AUTO, &L, load_slice);
    x->load.seconds += now() - t0;
    const int e = atomic_load(&L.err);
    if (e) {
        x->broken = 1;
        magma_errf(err, err_len, "expert cache: reading layer %u's experts: %s", il, strerror(e));
        return -1;
    }
    x->load.experts += n;
    x->load.bytes += n * magma_cache_class_expert_bytes(&x->cache.cls[x->cache.class_of[il]]);
    return 0;
}

static int refused(const magma_experts *x, char *err, size_t err_len) {
    if (x->broken) magma_errf(err, err_len, "expert cache: refused after a failed read");
    return x->broken;
}

// A decode step while the cache's slots are lent would run on a cache 64 slots a class short and
// leave the prompt's sets to the next step: the pairing of magma_experts_lend and
// magma_experts_return is the caller's, and a step in between means it broke.
static int refused_lent(const magma_experts *x, char *err, size_t err_len) {
    if (refused(x, err, err_len)) return 1;
    const int lent = x->cache.lent != 0 || x->area;
    if (lent) magma_errf(err, err_len, "expert cache: a step while its slots or an area are lent to a prompt");
    return lent;
}

// The experts the cache moved to another slot, copied there in every pool.
static void copy_moves(magma_experts *x, const magma_cache_move *moves, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        const magma_cache_move *mv = &moves[i];
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const uint64_t bytes = x->cache.cls[mv->cls].bytes[p];
            uint8_t *pool = magma_buf_ptr(x->pool[mv->cls][p]);
            memcpy(pool + (uint64_t)mv->to * bytes, pool + (uint64_t)mv->from * bytes, bytes);
        }
    }
}

uint32_t magma_experts_set_slots(const magma_experts *x, uint32_t il) {
    (void)il;  // every class keeps the same number
    return x->cache.lent / MAGMA_EXPERTS_STAGE_SETS;
}

int magma_experts_lend(magma_experts *x, int more, char *err, size_t err_len) {
    if (refused(x, err, err_len)) return -1;
    if (x->stage == 0) return 0;
    const uint32_t base = MAGMA_EXPERTS_STAGE_SETS * x->stage, most = base + MAGMA_EXPERTS_STAGE_SETS * x->lend;
    uint32_t want = base;
    if (more) {
        if (x->cache.lent >= most) return 0;
        // The sets' own slots come back free and go out again with the rest, so only the rest
        // costs experts. Every class lends the same, as many as the one with the fewest slots has,
        // in whole slots a set: a small cache's class of one layer may hold no more than the sets'
        // own, the cache's min_slots.
        magma_cache_return(&x->cache);
        uint32_t can = most;
        for (uint32_t k = 0; k < x->cache.n_class; k++)
            if (x->cache.cls[k].n_slot < can) can = x->cache.cls[k].n_slot;  // at least base
        can -= can % MAGMA_EXPERTS_STAGE_SETS;
        if (can > base) want = can;
    } else if (x->cache.lent) {
        magma_errf(err, err_len, "expert cache: its slots are lent to a prompt already");
        return -1;
    }
    uint64_t used = 0;
    for (uint32_t k = 0; k < x->cache.n_class; k++) used += x->cache.cls[k].n_used;
    const uint32_t n = magma_cache_lend(&x->cache, want, x->moves);
    if (n == MAGMA_CACHE_BAD) {
        // Every class keeps the sets' slots (cache_init), so the cache refuses only a bug.
        x->broken = 1;
        magma_errf(err, err_len, "expert cache: a class could not lend a prompt its %u staging slots", want);
        return -1;
    }
    for (uint32_t k = 0; k < x->cache.n_class; k++) used -= x->cache.cls[k].n_used;
    copy_moves(x, x->moves, n);
    // The sets' slots are other ones now, and a prefetched expert may be among those dropped.
    for (uint32_t s = 0; s < MAGMA_EXPERTS_STAGE_SETS; s++) x->set_ahead[s] = UINT32_MAX;
    x->n_ahead = 0;
    x->load.lends++;
    x->load.lend_evicted += used;
    x->load.lend_moved += n;
    return 0;
}

// Locks or unlocks each pool's pages, the length its buffer wraps; on a refused lock unlocks them
// all. The bytes locked (0 when unlocking), or -1 with the reason in err.
static int64_t lock_pools(magma_experts *x, int on, char *err, size_t err_len) {
    int64_t total = 0;
    for (uint32_t k = 0; k < x->cache.n_class; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const size_t len = magma_buf_len(x->pool[k][p]);
            if (!on) {
                (void)magma_mem_lock(x->reserve[k][p], len, 0);
            } else if (magma_mem_lock(x->reserve[k][p], len, 1) != 0) {
                magma_errf(err, err_len, "expert cache: locking %llu bytes of a pool in memory: %s",
                           (unsigned long long)len, strerror(errno));
                for (uint32_t k2 = 0; k2 <= k; k2++)
                    for (int p2 = 0; p2 < MAGMA_N_PROJ && (k2 < k || p2 < p); p2++)
                        (void)magma_mem_lock(x->reserve[k2][p2], magma_buf_len(x->pool[k2][p2]), 0);
                return -1;
            } else {
                total += (int64_t)len;
            }
        }
    return total;
}

// A held cache let go of, its experts at 3 bits too; nothing when it is not held.
static void let_go(magma_experts *x) {
    if (!x->held) return;
    lock_pools(x, 0, NULL, 0);
    if (x->b3) magma_b3_hold(x->b3, 0, NULL, 0);
    x->held = 0;
}

void magma_experts_resize_range(const magma_experts *x, uint64_t *least, uint64_t *most) {
    *least = *most = 0;
    if (!x->resize_moves) return;
    *least = area_least(&x->cache, magma_cache_floor(&x->cache), x->area_keep);
    *most = magma_cache_expert_bytes(&x->cache) - 1;
}

int magma_experts_keep_area(magma_experts *x, uint64_t bytes, char *err, size_t err_len) {
    if (!x->resize_moves || bytes == 0) return 0;
    // The lend's own test (magma_experts_lend_area) on the slots there are now; the budget's least
    // then keeps it true through every resize.
    const uint64_t least = magma_cache_floor(&x->cache), have = magma_cache_slot_bytes(&x->cache);
    if (have < least + bytes + area_slack(&x->cache)) {
        magma_errf(err, err_len, "expert cache: %.2f GB of slots cannot lend a prompt its %.2f GB of scratch above "
                   "the %.2f GB they keep; give the cache at least %.2f GB",
                   have / 1e9, bytes / 1e9, least / 1e9, area_least(&x->cache, least, bytes) / 1e9);
        return -1;
    }
    x->area_keep = bytes;
    return 0;
}

// The change of magma_experts_resize and of an area's lend and return, 1 when the cache changed.
// How resize_to treats the pools and whose stats it counts.
typedef enum {
    RESIZE_OWN,        // a resize of the cache's own (magma_experts_resize)
    RESIZE_AREA_LEND,  // the cache shrinks for an area: the pools keep their buffers and pages, which the area aliases
    RESIZE_AREA_BACK,  // the area is back and the cache grows to its budget again
} resize_mode;

static int resize_to(magma_experts *x, uint64_t budget, resize_mode mode, char *err, size_t err_len) {
    switch (mode) {
    case RESIZE_OWN:
    case RESIZE_AREA_LEND:
    case RESIZE_AREA_BACK:
        break;
    default:
        magma_errf(err, err_len, "expert cache: unknown resize mode %d", (int)mode);
        return -1;
    }
    if (refused(x, err, err_len)) return -1;
    if (!x->resize_moves || x->cache.lent) return 0;
    const uint32_t min_slots = x->cache.min_slots;
    uint32_t slots[MAGMA_CACHE_MAX_CLASSES];
    uint64_t used = 0;
    int same = 1;
    // An area's lend keeps the pools' buffers, so no class may grow past its own; its return gives
    // each class back the slots it had (magma_cache_grow), whatever the budget's split now.
    const int within = mode == RESIZE_AREA_LEND;
    if (mode == RESIZE_AREA_BACK)
        memcpy(slots, x->area_slots, sizeof slots);
    else if ((within ? magma_cache_split_within : magma_cache_split)(&x->cache, x->cache.uses, budget, min_slots,
                                                                     slots) != 0)
        return 0;
    for (uint32_t k = 0; k < x->cache.n_class; k++) {
        const uint32_t n = slots[k];
        used += x->cache.cls[k].n_used;
        if (n != x->cache.cls[k].n_slot) same = 0;
        // Refused before anything changes, as the cache's own limits are.
        for (int p = 0; p < MAGMA_N_PROJ; p++)
            if (pool_bytes(x, k, p, n) > magma_gpu_max_buffer(x->gpu)) return 0;
    }
    if (same) return 0;
    const double t0 = now();
    const uint32_t n =
        mode == RESIZE_AREA_BACK ? (magma_cache_grow(&x->cache, slots) == 0 ? 0 : MAGMA_CACHE_BAD)
                                 : (within ? magma_cache_shrink : magma_cache_resize)(&x->cache, budget, min_slots,
                                                                                      x->resize_moves);
    if (n == MAGMA_CACHE_BAD) return 0;
    for (uint32_t k = 0; k < x->cache.n_class; k++) used -= x->cache.cls[k].n_used;
    // The mappings reach every slot a class can have, so the experts move before the buffers change.
    copy_moves(x, x->resize_moves, n);
    // The pools' lengths before any changes: a pool longer than its slots (an area's, or one the
    // area's return keeps) gives back all it wrapped past them.
    uint64_t had[MAGMA_CACHE_MAX_CLASSES][MAGMA_N_PROJ];
    int changes = 0;
    for (uint32_t k = 0; k < x->cache.n_class; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            had[k][p] = magma_buf_len(x->pool[k][p]);
            changes |= mode != RESIZE_AREA_LEND && pool_bytes(x, k, p, x->cache.cls[k].n_slot) != had[k][p];
        }
    // A held cache whose pools change is let go, its pages past a shorter pool mapped afresh
    // below; the server holds it again once the request is over (magma_experts_hold).
    if (changes) let_go(x);
    for (uint32_t k = 0; k < x->cache.n_class && changes; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const uint64_t want = pool_bytes(x, k, p, x->cache.cls[k].n_slot);
            if (want == had[k][p]) continue;
            magma_buf *b = magma_buf_wrap(x->gpu, x->reserve[k][p], want);
            if (!b) {
                // The cache counts slots the pool does not have.
                x->broken = 1;
                magma_errf(err, err_len, "expert cache: Metal refused a pool of %llu bytes", (unsigned long long)want);
                return -1;
            }
            magma_buf_free(x->pool[k][p]);
            x->pool[k][p] = b;
        }
    // Once Metal no longer holds the longer buffers, the pages past the shorter ones go back to
    // the system: mapped afresh, they are no memory until written again.
    if (changes) magma_gpu_settle(x->gpu);
    for (uint32_t k = 0; k < x->cache.n_class && changes; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const uint64_t have = had[k][p], want = pool_bytes(x, k, p, x->cache.cls[k].n_slot);
            if (want < have && mmap(x->reserve[k][p] + want, have - want, PROT_READ | PROT_WRITE,
                                    MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED) {
                x->broken = 1;
                magma_errf(err, err_len, "expert cache: giving back %llu bytes of a pool: %s",
                         (unsigned long long)(have - want), strerror(errno));
                return -1;
            }
        }
    // The staging slots follow the cache's last one, so the sets hold nothing, and a prefetched
    // expert may be among those dropped.
    for (uint32_t s = 0; s < MAGMA_EXPERTS_STAGE_SETS; s++) x->set_ahead[s] = UINT32_MAX;
    x->n_ahead = 0;
    if (mode == RESIZE_OWN) {
        x->load.resizes++;
        x->load.resize_evicted += used;
        x->load.resize_moved += n;
        x->load.resize_seconds += now() - t0;
    } else {
        x->load.area_evicted += used;
        x->load.area_moved += n;
    }
    return 1;
}

int magma_experts_resize(magma_experts *x, uint64_t budget, char *err, size_t err_len) {
    if (x->area) return 0;  // the prompt's budget, given back by magma_experts_return
    // A budget under the least would leave no room for the area every prompt borrows.
    uint64_t least, most;
    magma_experts_resize_range(x, &least, &most);
    if (budget < least) return 0;
    const int rc = resize_to(x, budget, RESIZE_OWN, err, err_len);
    if (rc == 1) x->budget = budget;
    return rc;
}

int magma_experts_lend_area(magma_experts *x, uint64_t bytes, magma_buf **area, char *err, size_t err_len) {
    *area = NULL;
    if (refused(x, err, err_len)) return -1;
    if (x->area || x->cache.lent) {
        magma_errf(err, err_len, "expert cache: an area asked for while %s lent to a prompt",
                   x->area ? "another is" : "its slots are");
        return -1;
    }
    if (!x->resize_moves || bytes == 0) return 0;
    // The floor without the kept area, which this area is or holds.
    const uint64_t slack = area_slack(&x->cache), least = magma_cache_floor(&x->cache);
    // From the slots' bytes, not the budget, which a split's rounding or a cache sized apart from
    // it (--cache) may leave above them: the classes give up at least bytes and the slack.
    const uint64_t have = magma_cache_slot_bytes(&x->cache);
    if (have < least + bytes + slack) return 0;
    const double t0 = now();
    for (uint32_t k = 0; k < x->cache.n_class; k++) x->area_slots[k] = x->cache.cls[k].n_slot;
    const int rc = resize_to(x, have - bytes - slack, RESIZE_AREA_LEND, err, err_len);
    if (rc <= 0) return rc;
    // The area is the pools' own pages past the cache's slots, the buffers kept over them, mapped
    // again one tail after the other: no memory beyond the cache's, nothing for Metal to wire anew,
    // and the pools' buffers stay as they were.
    const mach_port_t task = mach_task_self();
    uint64_t len = 0;
    int grown = 0;
    for (uint32_t k = 0; k < x->cache.n_class; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            const uint64_t have_k = magma_buf_len(x->pool[k][p]), want_k = pool_bytes(x, k, p, x->cache.cls[k].n_slot);
            grown |= want_k > have_k;
            len += want_k < have_k ? have_k - want_k : 0;
        }
    mach_vm_address_t base = 0;
    volatile uint8_t *first = NULL;
    // Guard: a class past its pool's buffer would put slots on pages Metal does not see
    // (magma_cache_shrink grows none).
    int ok = !grown && len >= bytes;
    if (grown)
        magma_errf(err, err_len, "expert cache: a class grew past its pool for an area");
    else if (!ok)
        magma_errf(err, err_len, "expert cache: its pools' pages past the slots are %llu bytes for an area of %llu",
                   (unsigned long long)len, (unsigned long long)bytes);
    else if (!(ok = mach_vm_allocate(task, &base, len, VM_FLAGS_ANYWHERE) == KERN_SUCCESS)) {
        base = 0;
        magma_errf(err, err_len, "expert cache: no room for an area's mapping of %llu bytes", (unsigned long long)len);
    }
    uint64_t off = 0;
    for (uint32_t k = 0; ok && k < x->cache.n_class; k++)
        for (int p = 0; ok && p < MAGMA_N_PROJ; p++) {
            const uint64_t start = pool_bytes(x, k, p, x->cache.cls[k].n_slot), piece = magma_buf_len(x->pool[k][p]) - start;
            if (piece == 0) continue;
            mach_vm_address_t dst = base + off;
            vm_prot_t cur, max;
            const kern_return_t kr = mach_vm_remap(task, &dst, piece, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, task,
                                                   (mach_vm_address_t)(x->reserve[k][p] + start), FALSE, &cur, &max,
                                                   VM_INHERIT_NONE);
            ok = kr == KERN_SUCCESS;
            if (!ok)
                magma_errf(err, err_len,
                           "expert cache: class %u's pool %d pages from byte %llu, %llu bytes, could not be mapped for "
                           "an area at its byte %llu: %s",
                           k, p, (unsigned long long)start, (unsigned long long)piece, (unsigned long long)off,
                           mach_error_string(kr));
            if (!first) first = x->reserve[k][p] + start;
            off += piece;
        }
    // Guard: a byte written through the area must be the pool's, or the area is memory past the
    // budget (a copy of the pages, not the pages).
    if (ok) {
        volatile uint8_t *const a = (volatile uint8_t *)base;
        const uint8_t was = *first;
        *a = (uint8_t)(was ^ 0xa5);
        ok = *first == (uint8_t)(was ^ 0xa5);
        *a = was;
        if (!ok) magma_errf(err, err_len, "expert cache: an area's mapping does not share the pools' pages");
    }
    if (ok && !(ok = (x->area = magma_buf_wrap(x->gpu, (void *)base, len)) != NULL))
        magma_errf(err, err_len, "expert cache: Metal refused an area of %llu bytes", (unsigned long long)len);
    if (!ok) {
        if (base) mach_vm_deallocate(task, base, len);
        char back_err[256];
        (void)resize_to(x, x->budget, RESIZE_AREA_BACK, back_err, sizeof back_err);
        return -1;
    }
    x->area_ptr = (uint8_t *)base;
    x->area_len = len;
    x->load.area_lends++;
    x->load.area_bytes += len;
    x->load.area_seconds += now() - t0;
    *area = x->area;
    return 1;
}

int64_t magma_experts_hold(magma_experts *x, int on, char *err, size_t err_len) {
    if (refused(x, err, err_len)) return -1;
    // A cache that holds every expert lives in Metal's own memory, which Metal keeps; a rested one
    // would lock empty pages.
    if (!x->resize_moves || !on == !x->held || (on && x->rested)) return 0;
    if (!on) {
        let_go(x);
        return 0;
    }
    const int64_t pools = lock_pools(x, 1, err, err_len), b3 = pools >= 0 && x->b3 ? magma_b3_hold(x->b3, 1, err, err_len) : 0;
    if (pools < 0 || b3 < 0) {
        if (pools >= 0) lock_pools(x, 0, NULL, 0);
        return -1;
    }
    x->held = 1;
    return pools + b3;
}

int64_t magma_experts_rest(magma_experts *x, char *err, size_t err_len) {
    if (refused(x, err, err_len)) return -1;
    magma_cache *c = &x->cache;
    if (!x->resize_moves || c->lent || x->area || x->rested) return 0;
    let_go(x);
    magma_cache_empty(c);
    if (x->b3) magma_b3_mark(x->b3, magma_buf_ptr(x->table), 0);
    // Metal lets go of the buffers before their memory is mapped afresh, as in magma_experts_resize.
    uint64_t len[MAGMA_CACHE_MAX_CLASSES][MAGMA_N_PROJ], given = x->b3 ? magma_b3_drop(x->b3) : 0;
    for (uint32_t k = 0; k < c->n_class; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            len[k][p] = magma_buf_len(x->pool[k][p]);
            magma_buf_free(x->pool[k][p]);
            x->pool[k][p] = NULL;
        }
    magma_gpu_settle(x->gpu);
    for (uint32_t k = 0; k < c->n_class; k++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) {
            if (mmap(x->reserve[k][p], len[k][p], PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) ==
                MAP_FAILED) {
                x->broken = 1;
                magma_errf(err, err_len, "expert cache: giving back %llu bytes of a pool: %s",
                           (unsigned long long)len[k][p], strerror(errno));
                return -1;
            }
            if (!(x->pool[k][p] = magma_buf_wrap(x->gpu, x->reserve[k][p], len[k][p]))) {
                x->broken = 1;
                magma_errf(err, err_len, "expert cache: Metal refused a pool of %llu bytes", (unsigned long long)len[k][p]);
                return -1;
            }
            given += len[k][p];
        }
    for (uint32_t s = 0; s < MAGMA_EXPERTS_STAGE_SETS; s++) x->set_ahead[s] = UINT32_MAX;
    x->n_ahead = 0;
    x->rested = 1;
    return (int64_t)given;
}

int magma_experts_wake(magma_experts *x, char *err, size_t err_len) {
    if (!x->rested) return 0;
    x->rested = 0;
    if (!x->b3) return 1;
    if (magma_b3_load(x->b3, err, err_len) != 0) return -1;
    magma_b3_mark(x->b3, magma_buf_ptr(x->table), 1);
    return 1;
}

// The last take's slot table entries written once its layer's products have ended. A taken expert
// no staging round read, as when a prompt fails between the take and its rounds, is read now, so
// the entry never points at another expert's bytes; take_late counts them.
static int take_settle(magma_experts *x, char *err, size_t err_len) {
    if (x->take_il == UINT32_MAX) return 0;
    const uint32_t il = x->take_il;
    uint32_t n = 0;
    for (uint32_t i = 0; i < x->cache.n_pend; i++) {
        const magma_cache_miss *p = &x->cache.pend[i];
        if (x->take_slot[p->expert] >= 0) x->miss[n++] = (magma_cache_miss){p->expert, p->slot, -1};
        x->take_slot[p->expert] = -1;
    }
    x->take_il = UINT32_MAX;
    x->load.taken_late += n;
    if (read_misses(x, il, x->miss, n, err, err_len)) return -1;
    magma_cache_settle(&x->cache);
    return 0;
}

int magma_experts_return(magma_experts *x, char *err, size_t err_len) {
    if (!x->broken && take_settle(x, err, err_len)) return -1;
    if (x->cache.lent) {
        magma_cache_return(&x->cache);
        for (uint32_t s = 0; s < MAGMA_EXPERTS_STAGE_SETS; s++) x->set_ahead[s] = UINT32_MAX;
    }
    if (!x->area) return 0;
    const double t0 = now();
    area_drop(x);
    // The lend's resize changed the cache, so the same budget changes it back.
    const int rc = resize_to(x, x->budget, RESIZE_AREA_BACK, err, err_len);
    if (rc == 0) magma_errf(err, err_len, "expert cache: it did not grow back to its budget after a prompt's area");
    x->load.area_seconds += now() - t0;
    return rc == 1 ? 0 : -1;
}

int magma_experts_step(magma_experts *x, uint32_t il, const int32_t *ids, uint32_t n, magma_cache_miss *miss, char *err,
                       size_t err_len) {
    if (refused_lent(x, err, err_len)) return -1;
    const uint32_t n_miss = n <= MAGMA_CACHE_MAX_STEP ? magma_cache_step(&x->cache, il, ids, n, miss) : MAGMA_CACHE_BAD;
    if (n_miss == MAGMA_CACHE_BAD) {
        magma_errf(err, err_len, "expert cache: layer %u's step of %u experts is out of range or repeats one", il, n);
        return -1;
    }
    x->load.steps++;
    if (x->n_ahead > 0 && x->ahead_il == il) {
        for (uint32_t i = 0; i < n; i++)
            for (uint32_t j = 0; j < x->n_ahead; j++) x->load.used += ids[i] == x->ahead[j];
    }
    x->n_ahead = 0;
    if (n_miss > 0) x->load.waits++;
    return (int)n_miss;
}

int magma_experts_read(magma_experts *x, uint32_t il, const magma_cache_miss *miss, uint32_t n_miss, char *err,
                       size_t err_len) {
    return read_misses(x, il, miss, n_miss, err, err_len);
}

int magma_experts_load(magma_experts *x, uint32_t il, const int32_t *ids, uint32_t n, char *err, size_t err_len) {
    magma_cache_miss miss[MAGMA_CACHE_MAX_STEP];
    const int n_miss = magma_experts_step(x, il, ids, n, miss, err, err_len);
    if (n_miss <= 0) return n_miss;
    return magma_experts_read(x, il, miss, (uint32_t)n_miss, err, err_len) ? -1 : n_miss;
}

int magma_experts_prefetch(magma_experts *x, uint32_t il, const int32_t *ids, uint32_t n, uint32_t max_new,
                         uint32_t keep_il, const int32_t *keep, uint32_t n_keep, char *err, size_t err_len) {
    if (refused_lent(x, err, err_len)) return -1;
    magma_cache_miss miss[MAGMA_CACHE_MAX_STEP];
    const uint32_t n_miss = n <= MAGMA_CACHE_MAX_STEP && n_keep <= MAGMA_CACHE_MAX_STEP
                                ? magma_cache_prefetch(&x->cache, il, ids, n, max_new, keep_il, keep, n_keep, miss)
                                : MAGMA_CACHE_BAD;
    if (n_miss == MAGMA_CACHE_BAD) {
        magma_errf(err, err_len, "expert cache: layer %u's guess of %u experts is out of range or repeats one", il, n);
        return -1;
    }
    x->ahead_il = il;
    x->n_ahead = n_miss;
    for (uint32_t i = 0; i < n_miss; i++) x->ahead[i] = miss[i].expert;
    if (n_miss == 0) return 0;
    const double t0 = now();
    if (read_misses(x, il, miss, n_miss, err, err_len)) return -1;
    x->load.prefetch_seconds += now() - t0;
    x->load.prefetched += n_miss;
    return (int)n_miss;
}

// Picks a warm reads a layer at a time: about 1 GB of Qwen4's experts, so an early stop still finds
// the most used read first.
#define WARM_WINDOW 1024u

int64_t magma_experts_warm(magma_experts *x, const uint32_t *uses, int (*stop)(void *ctx), void *ctx, uint64_t *bytes,
                           char *err, size_t err_len) {
    *bytes = 0;
    if (refused_lent(x, err, err_len)) return -1;
    magma_cache *c = &x->cache;
    if (magma_cache_holds_all(c)) return 0;
    const uint32_t n_all = c->n_layer * c->n_expert;
    int32_t *keys = malloc((size_t)n_all * sizeof *keys);
    const uint32_t n = keys ? magma_cache_pick(c, uses, keys) : MAGMA_CACHE_BAD;
    if (n == MAGMA_CACHE_BAD) {
        free(keys);
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    const magma_experts_stats before = x->load;
    int64_t read = 0;
    int rc = 0, stopped = 0;
    for (uint32_t w = 0; w < n && !stopped && rc == 0; w += WARM_WINDOW) {
        const uint32_t end = n - w < WARM_WINDOW ? n : w + WARM_WINDOW;
        for (uint32_t il = 0; il < c->n_layer && !stopped && rc == 0; il++) {
            int32_t ids[MAGMA_CACHE_MAX_STEP];
            uint32_t m = 0;
            for (uint32_t i = w; i < end && !stopped && rc == 0; i++) {
                if ((uint32_t)keys[i] / c->n_expert == il) ids[m++] = (int32_t)((uint32_t)keys[i] % c->n_expert);
                if (m == 0 || (m < c->step_max && i + 1 < end)) continue;
                if (stop && stop(ctx)) {
                    stopped = 1;
                    break;
                }
                // The picks fit the free slots, so every one takes a free slot and none is evicted.
                magma_cache_miss miss[MAGMA_CACHE_MAX_STEP];
                const uint32_t got = magma_cache_prefetch(c, il, ids, m, m, il, NULL, 0, miss);
                if (got != m) {
                    magma_errf(err, err_len, "expert cache: the warm's layer %u took %u of its %u picks", il,
                               got == MAGMA_CACHE_BAD ? 0 : got, m);
                    rc = -1;
                } else if (read_misses(x, il, miss, m, err, err_len) != 0) {
                    rc = -1;
                }
                read += m;
                *bytes += m * magma_cache_class_expert_bytes(&c->cls[c->class_of[il]]);
                m = 0;
            }
        }
    }
    free(keys);
    x->load = before;
    for (uint32_t i = 0; i < n_all; i++) c->uses[i] = uses[i] / 2;
    return rc ? -1 : read;
}

int64_t magma_experts_fill(magma_experts *x, int (*stop)(void *ctx), void *ctx, uint64_t *bytes, char *err,
                           size_t err_len) {
    *bytes = 0;
    if (refused_lent(x, err, err_len)) return -1;
    magma_cache *c = &x->cache;
    if (magma_cache_holds_all(c)) return 0;
    uint32_t *uses = malloc((size_t)c->n_layer * c->n_expert * sizeof *uses);
    if (!uses) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    // A prompt lends each class its last slots of the staging sets (magma_experts_lend): filled,
    // they would cost the prompt their experts dropped and the experts in them moved.
    magma_cache_fill_marks(c, MAGMA_EXPERTS_STAGE_SETS * x->stage, uses);
    const int64_t read = magma_experts_warm(x, uses, stop, ctx, bytes, err, err_len);
    free(uses);
    return read;
}

int magma_experts_take(magma_experts *x, uint32_t il, const uint32_t *routes, const int32_t *ids, uint32_t n,
                       char *err, size_t err_len) {
    if (refused(x, err, err_len)) return -1;
    const double t0 = now();
    const uint32_t n_take = x->take_il == UINT32_MAX && n <= x->m->hp.n_expert
                                ? magma_cache_take(&x->cache, il, routes, ids, n, x->miss)
                                : MAGMA_CACHE_BAD;
    if (n_take == MAGMA_CACHE_BAD) {
        magma_errf(err, err_len,
                 "expert cache: layer %u's take of %u experts is out of range, cached, repeated or before the last "
                 "one settled",
                 il, n);
        return -1;
    }
    for (uint32_t i = 0; i < n_take; i++) x->take_slot[x->miss[i].expert] = x->miss[i].slot;
    x->take_il = il;
    x->load.taken += n_take;
    x->load.take_seconds += now() - t0;
    return (int)n_take;
}

int magma_experts_admit(magma_experts *x, uint32_t il, const int32_t *ids, uint32_t n, int32_t *rest, uint32_t *n_rest,
                      char *err, size_t err_len) {
    if (refused(x, err, err_len) || take_settle(x, err, err_len)) return -1;
    const uint32_t n_miss = n <= x->m->hp.n_expert ? magma_cache_admit(&x->cache, il, ids, n, x->miss, rest, n_rest)
                                                   : MAGMA_CACHE_BAD;
    if (n_miss == MAGMA_CACHE_BAD) {
        magma_errf(err, err_len, "expert cache: layer %u's batch of %u experts is out of range or not increasing", il,
                 n);
        return -1;
    }
    return read_misses(x, il, x->miss, n_miss, err, err_len) ? -1 : (int)n_miss;
}

uint32_t magma_experts_stage_slots(const magma_experts *x, uint32_t il) {
    (void)il;  // every class keeps the same number
    return x->stage + x->lend;
}

uint32_t magma_experts_pool_slots(const magma_experts *x, uint32_t il) {
    return magma_experts_slots(x, il) + MAGMA_EXPERTS_STAGE_SETS * magma_experts_set_slots(x, il);
}

int magma_experts_stage(magma_experts *x, uint32_t il, uint32_t set, const int32_t *ids, uint32_t n, int ahead,
                      char *err, size_t err_len) {
    if (refused(x, err, err_len)) return -1;
    const uint32_t n_expert = x->m->hp.n_expert, n_set = magma_experts_set_slots(x, il);
    for (uint32_t i = 0; i < n; i++)
        if (ids[i] < 0 || (uint32_t)ids[i] >= n_expert) {
            magma_errf(err, err_len, "expert cache: staging layer %u's expert %d of %u", il, ids[i], n_expert);
            return -1;
        }
    // An expert the layer's take gave a cache slot is read there, its table entry that slot, and
    // the sets' slots go to the others in their order.
    const int take = !ahead && x->take_il == il && il < x->m->hp.n_layer;
    uint32_t n_took = 0;
    for (uint32_t i = 0; take && i < n; i++) n_took += x->take_slot[ids[i]] >= 0;
    const uint32_t n_staged = n - n_took;
    if (il >= x->m->hp.n_layer || set >= MAGMA_EXPERTS_STAGE_SETS ||
        n_staged > (ahead ? 1 : MAGMA_EXPERTS_STAGE_SETS - set) * n_set) {
        magma_errf(err, err_len, "expert cache: %u experts of layer %u%s from set %u of %u staging slots a set",
                 n_staged, il, ahead ? " read ahead" : "", set, n_set);
        return -1;
    }
    int32_t *table = stage_table_of(x, set);
    const int32_t *row = x->cache.slot + (size_t)il * n_expert;
    // Every set written loses what it held: its table, and a guess not yet joined.
    for (uint32_t s = set; s < MAGMA_EXPERTS_STAGE_SETS && (s == set || n_staged > (s - set) * n_set); s++) {
        int32_t *t = stage_table_of(x, s);
        for (uint32_t e = 0; e < n_expert; e++) t[e] = -1;
        x->set_ahead[s] = UINT32_MAX;
    }
    const int32_t first = (int32_t)(magma_experts_slots(x, il) + set * n_set);
    for (uint32_t i = 0, j = 0; i < n; i++) {
        if (row[ids[i]] != -1 || table[ids[i]] >= 0) {
            magma_errf(err, err_len, "expert cache: staging layer %u's expert %d, cached or repeated", il, ids[i]);
            return -1;
        }
        const int32_t took = take ? x->take_slot[ids[i]] : -1, s = took >= 0 ? took : first + (int32_t)j++;
        table[ids[i]] = s;
        x->miss[i] = (magma_cache_miss){ids[i], s, -1};
    }
    const double t0 = now();
    if (read_misses(x, il, x->miss, n, err, err_len)) return -1;
    // Read, so take_settle has nothing left to read for them.
    for (uint32_t i = 0; n_took && i < n; i++)
        if (x->take_slot[ids[i]] == x->miss[i].slot) x->take_slot[ids[i]] = -1;
    if (ahead) {
        x->load.staged_ahead += n;
        x->load.staged_ahead_seconds += now() - t0;
        x->set_ahead[set] = il;
    } else {
        x->load.rounds++;
        x->load.staged += n;
    }
    return 0;
}

uint32_t magma_experts_stage_join(magma_experts *x, uint32_t il, uint32_t set, int32_t *rest, uint32_t n_rest) {
    if (set >= MAGMA_EXPERTS_STAGE_SETS || il >= x->m->hp.n_layer || x->set_ahead[set] != il) return n_rest;
    x->set_ahead[set] = UINT32_MAX;
    const uint32_t n_expert = x->m->hp.n_expert;
    int32_t *table = stage_table_of(x, set);
    const int32_t *row = x->cache.slot + (size_t)il * n_expert;
    // The experts the set lacks to rest's front in their order, the held ones behind with their
    // slots kept aside in miss; then the table is written again from the cache's row and those.
    uint32_t n_miss = 0, n_hit = 0;
    for (uint32_t i = 0; i < n_rest; i++) {
        const int32_t e = rest[i], s = table[e];
        if (s < 0) {
            rest[i] = rest[n_miss];
            rest[n_miss++] = e;
        } else {
            x->miss[n_hit++] = (magma_cache_miss){e, s, -1};
        }
    }
    for (uint32_t e = 0; e < n_expert; e++) table[e] = row[e];
    for (uint32_t i = 0; i < n_hit; i++) table[x->miss[i].expert] = x->miss[i].slot;
    x->load.staged_used += n_hit;
    return n_miss;
}

magma_arg magma_experts_stage_table(const magma_experts *x, uint32_t set) {
    return (magma_arg){x->stage_table, (uint64_t)set * x->m->hp.n_expert * sizeof(int32_t)};
}

magma_experts_stats magma_experts_load_stats(const magma_experts *x) { return x->load; }
