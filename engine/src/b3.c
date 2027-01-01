#include "b3.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "gguf.h"

// Where the experts held sit: each layer's count, then its parts, each from a page of its own as the file's tensors do.
typedef struct {
    uint32_t n[MAGMA_MAX_LAYERS];
    uint64_t at[MAGMA_MAX_LAYERS][MAGMA_B3_POOLS];
    uint64_t bytes;  // whole pages
} b3_layout;

struct magma_b3 {
    magma_gpu *gpu;
    const magma_model *m;
    b3_layout l;
    void *base;  // the mapping under buf, NULL while dropped
    magma_buf *buf;
};

uint32_t magma_b3_count(const magma_model *m) {
    uint32_t n = 0;
    for (uint32_t il = 0; il < m->hp.n_layer; il++)
        if (m->layers[il].b3[MAGMA_B3_IDS]) n += (uint32_t)m->layers[il].b3[MAGMA_B3_IDS]->ne[1];
    return n;
}

// Layer il's list, [n][expert, rank], best first, and its length.
static const int32_t *list_of(const magma_model *m, uint32_t il, uint32_t *n) {
    const magma_tensor *t = m->layers[il].b3[MAGMA_B3_IDS];
    *n = t ? (uint32_t)t->ne[1] : 0;
    return t ? (const int32_t *)(const void *)magma_tensor_data(m, t) : NULL;
}

// The layer's experts of a rank under cut: the first of its list.
static uint32_t under(const int32_t *list, uint32_t n, int64_t cut) {
    uint32_t k = 0;
    while (k < n && list[2 * k + 1] < cut) k++;
    return k;
}

static uint32_t all_under(const magma_model *m, int64_t cut) {
    uint32_t total = 0;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        uint32_t n;
        const int32_t *list = list_of(m, il, &n);
        total += under(list, n, cut);
    }
    return total;
}

// One expert's slice of pool p: a tensor's row run over its experts.
static uint64_t slice(const magma_model *m, uint32_t il, int p) {
    const magma_tensor *t = m->layers[il].b3[MAGMA_B3_GATE + p];
    return t->size / m->layers[il].b3[MAGMA_B3_IDS]->ne[1];
}

static b3_layout layout(const magma_model *m, uint32_t n) {
    // The ranks may have holes, as in a file some of whose layers were replaced: the highest cut with n or fewer under it.
    int64_t lo = 0, hi = (int64_t)INT32_MAX + 1;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (all_under(m, mid) <= n) lo = mid;
        else hi = mid - 1;
    }
    const uint64_t page = (uint64_t)getpagesize();
    b3_layout l = {0};
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        uint32_t has;
        const int32_t *list = list_of(m, il, &has);
        l.n[il] = under(list, has, lo);
        for (int p = 0; p < MAGMA_B3_POOLS && l.n[il]; p++) {
            l.at[il][p] = l.bytes;
            l.bytes += (l.n[il] * slice(m, il, p) + page - 1) / page * page;
        }
    }
    return l;
}

uint64_t magma_b3_bytes(const magma_model *m, uint32_t n) { return n ? layout(m, n).bytes : 0; }

int magma_b3_budget(const magma_model *m, const magma_budget_opt *o, const magma_profile *p, const magma_profile_cache *c,
                  unsigned free_percent, uint64_t fixed, uint64_t later, uint64_t experts, uint64_t cache_floor,
                  uint64_t lend, uint32_t limit, magma_budget *out, uint32_t *n, uint64_t *held, char *err, size_t err_len) {
    *n = 0;
    *held = 0;
    if (magma_budget_plan(o, p, c, free_percent, fixed + later, experts, cache_floor, lend, out, err, err_len) != 0) return -1;
    const uint32_t count = magma_b3_count(m), most = limit < count ? limit : count;
    if (!most) return 0;
    if (out->all) {
        for (uint32_t k = most; k; k /= 2) {
            magma_budget b;
            char why[256];
            const uint64_t bytes = magma_b3_bytes(m, k);
            if (magma_budget_plan(o, p, c, free_percent, fixed + later + bytes, experts, cache_floor, lend, &b, why,
                                sizeof why) != 0 || !b.all)
                continue;
            *out = b;
            *n = k;
            *held = bytes;
            break;
        }
        return 0;
    }
    const uint64_t share = (out->cache + later) / MAGMA_B3_SHARE,
                   spare = out->cache > cache_floor ? out->cache - cache_floor : 0, room = share < spare ? share : spare;
    // Every expert takes as much, so the count is a proportion but for the pages' rounding.
    const uint64_t whole = magma_b3_bytes(m, most);
    uint32_t k = room >= whole ? most : (uint32_t)((unsigned __int128)most * room / whole);
    while (k && magma_b3_bytes(m, k) > room) k--;
    if (!k) return 0;
    *n = k;
    *held = magma_b3_bytes(m, k);
    return magma_budget_plan(o, p, c, free_percent, fixed + later + *held, experts, cache_floor, lend, out, err, err_len);
}

// Every list names its layer's experts once each, best first.
static int check_lists(const magma_model *m, char *err, size_t err_len) {
    uint8_t *seen = malloc(m->hp.n_expert);
    if (!seen) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    int rc = 0;
    for (uint32_t il = 0; il < m->hp.n_layer && rc == 0; il++) {
        uint32_t n;
        const int32_t *list = list_of(m, il, &n);
        memset(seen, 0, m->hp.n_expert);
        for (uint32_t k = 0; k < n && rc == 0; k++) {
            const int32_t e = list[2 * k], rank = list[2 * k + 1];
            if (e < 0 || (uint32_t)e >= m->hp.n_expert || seen[e] || rank < 0 || (k && rank <= list[2 * k - 1])) {
                magma_errf(err, err_len, "blk.%u: its list of experts at 3 bits names expert %d at rank %d out of place", il,
                         e, rank);
                rc = -1;
            } else {
                seen[e] = 1;
            }
        }
    }
    free(seen);
    return rc;
}

magma_b3 *magma_b3_new(magma_gpu *gpu, const magma_model *m, uint32_t n, char *err, size_t err_len) {
    if (check_lists(m, err, err_len) != 0) return NULL;
    magma_b3 *b = calloc(1, sizeof *b);
    if (!b) {
        magma_errf(err, err_len, "out of memory");
        return NULL;
    }
    b->gpu = gpu;
    b->m = m;
    b->l = layout(m, n);
    if (b->l.bytes == 0 || b->l.bytes > magma_gpu_max_buffer(gpu)) {
        magma_errf(err, err_len, "%u experts at 3 bits: a buffer of %llu bytes", n, (unsigned long long)b->l.bytes);
        free(b);
        return NULL;
    }
    if (magma_b3_load(b, err, err_len) != 0) {
        magma_b3_free(b);
        return NULL;
    }
    return b;
}

int magma_b3_load(magma_b3 *b, char *err, size_t err_len) {
    if (b->base) return 0;
    const magma_model *m = b->m;
    void *base = mmap(NULL, b->l.bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (base == MAP_FAILED) {
        magma_errf(err, err_len, "experts at 3 bits: mapping %llu bytes: %s", (unsigned long long)b->l.bytes, strerror(errno));
        return -1;
    }
    b->base = base;
    // As the cache's reads: past the file cache, which would keep a second copy.
    if (fcntl(m->gguf.fd, F_NOCACHE, 1) == -1) {
        magma_errf(err, err_len, "experts at 3 bits: F_NOCACHE: %s", strerror(errno));
        goto fail;
    }
    for (uint32_t il = 0; il < m->hp.n_layer; il++)
        for (int p = 0; p < MAGMA_B3_POOLS && b->l.n[il]; p++) {
            const uint64_t len = b->l.n[il] * slice(m, il, p),
                           off = m->gguf.data_start + m->layers[il].b3[MAGMA_B3_GATE + p]->offset;
            for (uint64_t done = 0; done < len;) {
                const ssize_t got = pread(m->gguf.fd, (uint8_t *)base + b->l.at[il][p] + done, len - done, (off_t)(off + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) {
                    magma_errf(err, err_len, "blk.%u: reading its experts at 3 bits: %s", il,
                             got < 0 ? strerror(errno) : "the file ends before them");
                    goto fail;
                }
                done += (uint64_t)got;
            }
        }
    if (!(b->buf = magma_buf_wrap(b->gpu, base, b->l.bytes))) {
        magma_errf(err, err_len, "experts at 3 bits: Metal refused %llu bytes", (unsigned long long)b->l.bytes);
        goto fail;
    }
    return 0;
fail:
    magma_b3_drop(b);
    return -1;
}

uint64_t magma_b3_drop(magma_b3 *b) {
    if (!b->base) return 0;
    // Metal lets go of the buffer before its memory goes.
    if (b->buf) {
        magma_buf_free(b->buf);
        magma_gpu_settle(b->gpu);
    }
    munmap(b->base, b->l.bytes);
    b->buf = NULL;
    b->base = NULL;
    return b->l.bytes;
}

void magma_b3_free(magma_b3 *b) {
    if (!b) return;
    magma_b3_drop(b);
    free(b);
}

int magma_b3_pools(const magma_b3 *b, uint32_t il, magma_arg pool[MAGMA_B3_POOLS]) {
    if (!b || !b->buf || il >= b->m->hp.n_layer || !b->l.n[il]) return 0;
    for (int p = 0; p < MAGMA_B3_POOLS; p++) pool[p] = (magma_arg){b->buf, b->l.at[il][p]};
    return 1;
}

void magma_b3_mark(const magma_b3 *b, int32_t *slot, int on) {
    for (uint32_t il = 0; il < b->m->hp.n_layer; il++) {
        uint32_t has;
        const int32_t *list = list_of(b->m, il, &has);
        for (uint32_t k = 0; k < b->l.n[il]; k++)
            slot[(size_t)il * b->m->hp.n_expert + (uint32_t)list[2 * k]] = on ? -2 - (int32_t)k : -1;
    }
}

int64_t magma_b3_hold(const magma_b3 *b, int on, char *err, size_t err_len) {
    if (!b->base) return 0;
    if (magma_mem_lock(b->base, b->l.bytes, on) != 0 && on) {
        magma_errf(err, err_len, "experts at 3 bits: locking %llu bytes in memory: %s", (unsigned long long)b->l.bytes,
                 strerror(errno));
        return -1;
    }
    return on ? (int64_t)b->l.bytes : 0;
}
