#include "cache.h"

#include <stdlib.h>
#include <string.h>

#include "gguf.h"

uint64_t magma_cache_class_expert_bytes(const magma_cache_class *k) {
    return k->bytes[MAGMA_PROJ_GATE] + k->bytes[MAGMA_PROJ_UP] + k->bytes[MAGMA_PROJ_DOWN];
}

uint64_t magma_cache_expert_bytes(const magma_cache *c) {
    uint64_t total = 0;
    for (uint32_t k = 0; k < c->n_class; k++)
        total += (uint64_t)c->cls[k].n_layer * c->n_expert * magma_cache_class_expert_bytes(&c->cls[k]);
    return total;
}

uint64_t magma_cache_slot_bytes(const magma_cache *c) {
    uint64_t total = 0;
    for (uint32_t k = 0; k < c->n_class; k++)
        total += (uint64_t)c->cls[k].n_slot * magma_cache_class_expert_bytes(&c->cls[k]);
    return total;
}

uint64_t magma_cache_floor(const magma_cache *c) {
    uint64_t floor = 0;
    for (uint32_t k = 0; k < c->n_class; k++) {
        // A class of fewer experts than min_slots is served only whole, and a cache holds every class whole or none.
        if ((uint64_t)c->cls[k].n_layer * c->n_expert < c->min_slots) return magma_cache_expert_bytes(c);
        floor += c->min_slots * magma_cache_class_expert_bytes(&c->cls[k]);
    }
    return floor;
}

int magma_cache_holds_all(const magma_cache *c) {
    for (uint32_t k = 0; k < c->n_class; k++)
        if (c->cls[k].n_slot != c->cls[k].n_layer * c->n_expert) return 0;
    return 1;
}

uint32_t magma_cache_class_slots(const magma_cache *c, uint32_t k, uint64_t budget) {
    uint64_t rest = magma_cache_expert_bytes(c), left = budget;
    const uint32_t n_k = c->cls[k].n_layer * c->n_expert;
    if (budget >= rest) return n_k;
    if (budget < magma_cache_floor(c)) return 0;
    // A class whose share is under min_slots takes those, and the others share what it leaves, until every share is
    // enough: a class of one layer does not set the floor of them all. Each pass only lowers the others' shares, and
    // k's own bytes stay in rest, as k returns when its turn comes.
    int held[MAGMA_CACHE_MAX_CLASSES] = {0};
    for (int again = 1; again;) {
        again = 0;
        for (uint32_t j = 0; j < c->n_class; j++) {
            const uint64_t n_all = (uint64_t)c->cls[j].n_layer * c->n_expert, e = magma_cache_class_expert_bytes(&c->cls[j]);
            if (held[j] || (unsigned __int128)left * n_all / rest >= c->min_slots) continue;
            if (j == k) return c->min_slots;
            held[j] = again = 1;
            left -= c->min_slots * e;
            rest -= n_all * e;
        }
    }
    return (uint32_t)((unsigned __int128)left * n_k / rest);
}

static int by_rank(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// magma_cache_split, with within every class's slots capped at those it has now: a share past a
// cap is not spent.
static int split_by(const magma_cache *c, const uint32_t *uses, uint64_t budget, uint32_t min_slots, int within,
                    uint32_t *slots) {
    const uint32_t n_all = c->n_layer * c->n_expert;
    uint32_t n_used = 0;
    if (uses)
        for (uint32_t key = 0; key < n_all; key++) n_used += uses[key] > 0 && c->slot[key] >= -1;
    if (budget >= magma_cache_expert_bytes(c) || n_used == 0) {
        for (uint32_t k = 0; k < c->n_class; k++) {
            slots[k] = magma_cache_class_slots(c, k, budget);
            if (within && slots[k] > c->cls[k].n_slot) slots[k] = c->cls[k].n_slot;
            if (slots[k] < min_slots) return -1;
        }
        return 0;
    }
    uint64_t left = budget;
    uint32_t taken[MAGMA_CACHE_MAX_CLASSES];
    for (uint32_t k = 0; k < c->n_class; k++) {
        const uint64_t e = magma_cache_class_expert_bytes(&c->cls[k]);
        if (min_slots > c->cls[k].n_layer * c->n_expert || (within && min_slots > c->cls[k].n_slot) ||
            (uint64_t)min_slots * e > left)
            return -1;
        slots[k] = min_slots;
        taken[k] = 0;
        left -= (uint64_t)min_slots * e;
    }
    uint64_t *v = malloc((size_t)n_used * sizeof *v);
    if (!v) return -1;
    uint32_t n = 0;
    for (uint32_t key = 0; key < n_all; key++)
        if (uses[key] > 0 && c->slot[key] >= -1) v[n++] = (uint64_t)(UINT32_MAX - uses[key]) << 32 | key;
    qsort(v, n, sizeof *v, by_rank);
    // A slot saves its expert's bytes at each use and costs as many of the budget: the most used
    // take one wherever they sit, each class's first min_slots already paid. An expert too large
    // for what is left is passed over, so a smaller class's may still fit.
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t k = c->class_of[(uint32_t)v[i] / c->n_expert];
        const uint64_t e = magma_cache_class_expert_bytes(&c->cls[k]);
        if (taken[k] < slots[k]) {
            taken[k]++;
        } else if (e <= left && (!within || slots[k] < c->cls[k].n_slot)) {
            slots[k]++;
            taken[k]++;
            left -= e;
        }
    }
    free(v);
    // What the used experts leave goes to the unused in proportion to each class's: none is known
    // to be worth more. Below the experts' total, left is under their bytes, so none overflows.
    uint64_t rest = 0;
    for (uint32_t k = 0; k < c->n_class; k++)
        rest += (uint64_t)(c->cls[k].n_layer * c->n_expert - slots[k]) * magma_cache_class_expert_bytes(&c->cls[k]);
    for (uint32_t k = 0; k < c->n_class && rest > 0; k++) {
        slots[k] += (uint32_t)((unsigned __int128)left * (c->cls[k].n_layer * c->n_expert - slots[k]) / rest);
        if (within && slots[k] > c->cls[k].n_slot) slots[k] = c->cls[k].n_slot;
    }
    return 0;
}

int magma_cache_split(const magma_cache *c, const uint32_t *uses, uint64_t budget, uint32_t min_slots,
                      uint32_t *slots) {
    return split_by(c, uses, budget, min_slots, 0, slots);
}

int magma_cache_split_within(const magma_cache *c, const uint32_t *uses, uint64_t budget, uint32_t min_slots,
                             uint32_t *slots) {
    return split_by(c, uses, budget, min_slots, 1, slots);
}

// magma_cache_init with min_slots slots at the least in every class, step_max or more.
static int init_min(magma_cache *c, uint32_t n_layer, uint32_t n_expert, uint32_t step_max, uint32_t min_slots,
                    const uint64_t (*bytes)[MAGMA_N_PROJ], uint64_t budget, int32_t *slot_table, char *err,
                    size_t err_len) {
    memset(c, 0, sizeof *c);
    // Keys (layer * n_expert + expert) and slots are int32.
    if (n_layer == 0 || n_layer > MAGMA_MAX_LAYERS || n_expert == 0 || n_expert > (1u << 16) || step_max == 0 ||
        step_max > MAGMA_CACHE_MAX_STEP || step_max > n_expert) {
        magma_errf(err, err_len, "expert cache: %u layers of %u experts, %u per step", n_layer, n_expert, step_max);
        return -1;
    }
    c->n_layer = n_layer;
    c->n_expert = n_expert;
    c->step_max = step_max;
    c->min_slots = min_slots;
    c->slot = slot_table;
    for (uint32_t il = 0; il < n_layer; il++) {
        uint32_t k = 0;
        while (k < c->n_class && memcmp(c->cls[k].bytes, bytes[il], sizeof c->cls[k].bytes) != 0) k++;
        if (k == c->n_class) {
            if (k == MAGMA_CACHE_MAX_CLASSES) {
                magma_errf(err, err_len, "expert cache: more than %d expert sizes", MAGMA_CACHE_MAX_CLASSES);
                return -1;
            }
            for (int p = 0; p < MAGMA_N_PROJ; p++) {
                if (bytes[il][p] == 0) {
                    magma_errf(err, err_len, "expert cache: layer %u has an empty projection", il);
                    return -1;
                }
                c->cls[k].bytes[p] = bytes[il][p];
            }
            c->n_class++;
        }
        c->class_of[il] = (uint8_t)k;
        c->rank[il] = c->cls[k].n_layer++;
    }
    c->uses = calloc((size_t)n_layer * n_expert, sizeof *c->uses);
    c->routes = calloc((size_t)n_layer * n_expert, sizeof *c->routes);
    c->pend = calloc(n_expert, sizeof *c->pend);
    c->take_keys = calloc((size_t)(n_layer + 1) * n_expert, sizeof *c->take_keys);
    if (!c->uses || !c->routes || !c->pend || !c->take_keys) {
        magma_errf(err, err_len, "out of memory");
        magma_cache_free(c);
        return -1;
    }
    for (uint32_t k = 0; k < c->n_class; k++) {
        magma_cache_class *K = &c->cls[k];
        const uint64_t n_all = (uint64_t)K->n_layer * n_expert;
        K->n_slot = magma_cache_class_slots(c, k, budget);
        if (K->n_slot < min_slots && K->n_slot < n_all) {
            magma_errf(err, err_len,
                     "expert cache of %llu bytes: under the %llu that give every size of expert its %u slots",
                     (unsigned long long)budget, (unsigned long long)magma_cache_floor(c), min_slots);
            magma_cache_free(c);
            return -1;
        }
        // Room for every expert of the class: magma_cache_resize gives it more slots than it starts with.
        K->key = malloc(n_all * sizeof *K->key);
        K->prev = malloc(n_all * sizeof *K->prev);
        K->next = malloc(n_all * sizeof *K->next);
        if (!K->key || !K->prev || !K->next) {
            magma_errf(err, err_len, "out of memory");
            magma_cache_free(c);
            return -1;
        }
        K->head = K->tail = -1;
    }
    for (uint64_t i = 0; i < (uint64_t)n_layer * n_expert; i++) slot_table[i] = -1;
    return 0;
}

int magma_cache_init(magma_cache *c, uint32_t n_layer, uint32_t n_expert, uint32_t step_max,
                   const uint64_t (*bytes)[MAGMA_N_PROJ], uint64_t budget, int32_t *slot_table, char *err,
                   size_t err_len) {
    return init_min(c, n_layer, n_expert, step_max, step_max, bytes, budget, slot_table, err, err_len);
}

int magma_cache_init_model(magma_cache *c, const magma_model *m, uint32_t min_slots, uint64_t budget,
                         int32_t *slot_table, char *err, size_t err_len) {
    uint64_t bytes[MAGMA_MAX_LAYERS][MAGMA_N_PROJ];
    const uint32_t n_layer = m->hp.n_layer <= MAGMA_MAX_LAYERS ? m->hp.n_layer : 0;  // refused by init
    for (uint32_t il = 0; il < n_layer; il++)
        for (int p = 0; p < MAGMA_N_PROJ; p++) bytes[il][p] = m->layers[il].expert_bytes[p];
    // A step names each of a layer's experts once at most, however many tokens route to it.
    const uint32_t step_used = m->hp.n_expert_used * MAGMA_CACHE_STEP_TOKENS,
                   step_max = step_used < m->hp.n_expert ? step_used : m->hp.n_expert;
    return init_min(c, n_layer, m->hp.n_expert, step_max, min_slots > step_max ? min_slots : step_max,
                    (const uint64_t(*)[MAGMA_N_PROJ])bytes, budget, slot_table, err, err_len);
}

void magma_cache_free(magma_cache *c) {
    for (uint32_t k = 0; k < MAGMA_CACHE_MAX_CLASSES; k++) {
        free(c->cls[k].key);
        free(c->cls[k].prev);
        free(c->cls[k].next);
    }
    free(c->uses);
    free(c->routes);
    free(c->pend);
    free(c->take_keys);
    memset(c, 0, sizeof *c);
}

static void unlink_slot(magma_cache_class *k, int32_t s) {
    if (k->prev[s] >= 0) k->next[k->prev[s]] = k->next[s];
    else k->head = k->next[s];
    if (k->next[s] >= 0) k->prev[k->next[s]] = k->prev[s];
    else k->tail = k->prev[s];
}

static void push_front(magma_cache_class *k, int32_t s) {
    k->prev[s] = -1;
    k->next[s] = k->head;
    if (k->head >= 0) k->prev[k->head] = s;
    k->head = s;
    if (k->tail < 0) k->tail = s;
}

int magma_cache_fill_all(magma_cache *c) {
    if (!magma_cache_holds_all(c)) return -1;
    for (uint32_t k = 0; k < c->n_class; k++) {
        c->cls[k].n_used = 0;
        c->cls[k].head = c->cls[k].tail = -1;
    }
    for (uint32_t il = 0; il < c->n_layer; il++) {
        magma_cache_class *K = &c->cls[c->class_of[il]];
        for (uint32_t e = 0; e < c->n_expert; e++) {
            const int32_t s = (int32_t)(c->rank[il] * c->n_expert + e);
            K->key[s] = (int32_t)(il * c->n_expert + e);
            push_front(K, s);
            c->slot[il * c->n_expert + e] = s;
        }
        K->n_used += c->n_expert;
    }
    return 0;
}

int magma_cache_empty(magma_cache *c) {
    if (c->lent || magma_cache_holds_all(c)) return -1;
    for (uint32_t k = 0; k < c->n_class; k++) {
        c->cls[k].n_used = 0;
        c->cls[k].head = c->cls[k].tail = -1;
    }
    for (uint64_t i = 0; i < (uint64_t)c->n_layer * c->n_expert; i++)
        if (c->slot[i] >= 0) c->slot[i] = -1;
    return 0;
}

static void push_back(magma_cache_class *k, int32_t s) {
    k->next[s] = -1;
    k->prev[s] = k->tail;
    if (k->tail >= 0) k->next[k->tail] = s;
    k->tail = s;
    if (k->head < 0) k->head = s;
}

// n distinct expert ids, n at most step_max.
static int step_ids(const magma_cache *c, const int32_t *ids, uint32_t n) {
    if (n > c->step_max) return 0;
    for (uint32_t i = 0; i < n; i++) {
        if (ids[i] < 0 || (uint32_t)ids[i] >= c->n_expert) return 0;
        for (uint32_t j = 0; j < i; j++)
            if (ids[j] == ids[i]) return 0;
    }
    return 1;
}

uint32_t magma_cache_step(magma_cache *c, uint32_t il, const int32_t *ids, uint32_t n, magma_cache_miss *out) {
    if (il >= c->n_layer || !step_ids(c, ids, n)) return MAGMA_CACHE_BAD;
    magma_cache_class *K = &c->cls[c->class_of[il]];
    int32_t *row = c->slot + (size_t)il * c->n_expert;
    int32_t miss[MAGMA_CACHE_MAX_STEP];
    uint32_t n_miss = 0;
    for (uint32_t i = 0; i < n; i++) {
        const int32_t s = row[ids[i]];
        if (s < -1) continue;  // held beside the cache
        c->uses[(size_t)il * c->n_expert + (uint32_t)ids[i]]++;
        if (s < 0) {
            miss[n_miss++] = ids[i];
        } else {
            unlink_slot(K, s);
            push_front(K, s);
        }
    }
    for (uint32_t i = 0; i < n_miss; i++) {
        int32_t s, evicted = -1;
        if (K->n_used < K->n_slot) {
            s = (int32_t)K->n_used++;
        } else {
            s = K->tail;
            evicted = K->key[s];
            unlink_slot(K, s);
            c->slot[evicted] = -1;
        }
        K->key[s] = (int32_t)(il * c->n_expert) + miss[i];
        push_front(K, s);
        row[miss[i]] = s;
        out[i] = (magma_cache_miss){miss[i], s, evicted};
    }
    return n_miss;
}

// A pick ordered as one integer: the count inverted above, so the most used come first, the key below.
uint32_t magma_cache_pick(const magma_cache *c, const uint32_t *uses, int32_t *keys) {
    const uint32_t n_all = c->n_layer * c->n_expert;
    uint64_t *v = malloc((size_t)n_all * sizeof *v);
    if (!v) return MAGMA_CACHE_BAD;
    uint32_t n_out = 0;
    for (uint32_t k = 0; k < c->n_class; k++) {
        uint32_t n = 0;
        for (uint32_t key = 0; key < n_all; key++)
            if (c->class_of[key / c->n_expert] == k && uses[key] > 0 && c->slot[key] == -1)
                v[n_out + n++] = (uint64_t)(UINT32_MAX - uses[key]) << 32 | key;
        qsort(v + n_out, n, sizeof *v, by_rank);
        const uint32_t room = c->cls[k].n_slot - c->cls[k].n_used;
        n_out += n < room ? n : room;
    }
    qsort(v, n_out, sizeof *v, by_rank);
    for (uint32_t i = 0; i < n_out; i++) keys[i] = (int32_t)(uint32_t)v[i];
    free(v);
    return n_out;
}

uint32_t magma_cache_prefetch(magma_cache *c, uint32_t il, const int32_t *ids, uint32_t n, uint32_t max_new,
                            uint32_t keep_il, const int32_t *keep, uint32_t n_keep, magma_cache_miss *out) {
    if (il >= c->n_layer || keep_il >= c->n_layer || !step_ids(c, ids, n) || !step_ids(c, keep, n_keep))
        return MAGMA_CACHE_BAD;
    magma_cache_class *K = &c->cls[c->class_of[il]];
    int32_t *row = c->slot + (size_t)il * c->n_expert;
    int32_t guard[2 * MAGMA_CACHE_MAX_STEP];  // the keys no slot taken here may hold
    uint32_t n_guard = 0, n_out = 0;
    for (uint32_t i = 0; i < n; i++) guard[n_guard++] = (int32_t)(il * c->n_expert) + ids[i];
    for (uint32_t i = 0; i < n_keep; i++) guard[n_guard++] = (int32_t)(keep_il * c->n_expert) + keep[i];
    for (uint32_t i = 0; i < n && n_out < max_new; i++) {
        if (row[ids[i]] != -1) continue;  // cached: left where it is in the recency list
        int32_t s, evicted = -1;
        if (K->n_used < K->n_slot) {
            s = (int32_t)K->n_used++;
        } else {
            for (s = K->tail; s >= 0; s = K->prev[s]) {
                uint32_t g = 0;
                while (g < n_guard && guard[g] != K->key[s]) g++;
                if (g == n_guard) break;
            }
            if (s < 0) break;  // every slot of the class holds a guarded key
            evicted = K->key[s];
            unlink_slot(K, s);
            c->slot[evicted] = -1;
        }
        K->key[s] = (int32_t)(il * c->n_expert) + ids[i];
        push_back(K, s);
        row[ids[i]] = s;
        out[n_out++] = (magma_cache_miss){ids[i], s, evicted};
    }
    return n_out;
}

uint32_t magma_cache_admit(magma_cache *c, uint32_t il, const int32_t *ids, uint32_t n, magma_cache_miss *out,
                         int32_t *rest, uint32_t *n_rest) {
    if (il >= c->n_layer) return MAGMA_CACHE_BAD;
    for (uint32_t i = 0; i < n; i++)
        if (ids[i] < 0 || (uint32_t)ids[i] >= c->n_expert || (i > 0 && ids[i] <= ids[i - 1])) return MAGMA_CACHE_BAD;
    magma_cache_class *K = &c->cls[c->class_of[il]];
    int32_t *row = c->slot + (size_t)il * c->n_expert;
    uint32_t *row_uses = c->uses + (size_t)il * c->n_expert;
    for (uint32_t i = 0; i < n; i++) {
        const int32_t s = row[ids[i]];
        if (s < -1) continue;  // held beside the cache
        row_uses[ids[i]]++;
        if (s < 0) continue;
        unlink_slot(K, s);
        push_front(K, s);
    }
    uint32_t n_out = 0, scan = 0;  // scan: the next slot to try for an unnamed expert of an earlier layer
    const uint32_t below = il * c->n_expert;
    *n_rest = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (row[ids[i]] != -1) continue;  // cached; a miss placed below sets only its own entry
        int32_t s = -1, evicted = -1;
        if (K->n_used < K->n_slot) {
            s = (int32_t)K->n_used++;
        } else {
            for (; scan < K->n_slot && s < 0; scan++) {
                const int32_t key = K->key[scan];
                if ((uint32_t)key < below && c->uses[key] == 0) s = (int32_t)scan;
            }
            if (s < 0) {
                rest[(*n_rest)++] = ids[i];
                continue;
            }
            evicted = K->key[s];
            unlink_slot(K, s);
            c->slot[evicted] = -1;
        }
        K->key[s] = (int32_t)below + ids[i];
        push_front(K, s);
        row[ids[i]] = s;
        out[n_out++] = (magma_cache_miss){ids[i], s, evicted};
    }
    return n_out;
}

static int key_up(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static int key_down(const void *a, const void *b) { return key_up(b, a); }

static void sift_down(uint64_t *a, uint32_t n, uint32_t i) {
    for (;;) {
        const uint32_t l = 2 * i + 1, r = l + 1;
        uint32_t m = i;
        if (l < n && a[l] > a[m]) m = l;
        if (r < n && a[r] > a[m]) m = r;
        if (m == i) return;
        const uint64_t t = a[i];
        a[i] = a[m];
        a[m] = t;
        i = m;
    }
}

// The k smallest of a[0..n), k at most n, to a[0..k) in increasing order: a max-heap over the
// first k keeps the smallest seen, so a layer's few misses do not sort a class's every slot.
static void smallest(uint64_t *a, uint32_t n, uint32_t k) {
    if (k == 0) return;
    for (uint32_t i = k / 2; i-- > 0;) sift_down(a, k, i);
    for (uint32_t i = k; i < n; i++)
        if (a[i] < a[0]) {
            a[0] = a[i];
            sift_down(a, k, 0);
        }
    qsort(a, k, sizeof *a, key_up);
}

uint32_t magma_cache_take(magma_cache *c, uint32_t il, const uint32_t *routes, const int32_t *ids, uint32_t n,
                          magma_cache_miss *out) {
    if (il >= c->n_layer || c->n_pend || n > c->n_expert) return MAGMA_CACHE_BAD;
    const uint32_t ne = c->n_expert, below = il * ne;
    const int32_t *row = c->slot + below;
    // Each miss's key: its routes above, the complement of its id below, so the most routed sort
    // first and a tie to the lower id; a repeated id sorts beside itself.
    uint64_t *want = c->take_keys, *give = c->take_keys + ne;
    for (uint32_t i = 0; i < n; i++) {
        if (ids[i] < 0 || (uint32_t)ids[i] >= ne || row[ids[i]] != -1) return MAGMA_CACHE_BAD;
        want[i] = (uint64_t)routes[ids[i]] << 32 | (UINT32_MAX - (uint32_t)ids[i]);
    }
    qsort(want, n, sizeof *want, key_down);
    for (uint32_t i = 1; i < n; i++)
        if ((uint32_t)want[i] == (uint32_t)want[i - 1]) return MAGMA_CACHE_BAD;
    memcpy(c->routes + below, routes, ne * sizeof *routes);
    c->scored[il] = 1;
    magma_cache_class *K = &c->cls[c->class_of[il]];
    // Past the free slots, the fewest routed of the earlier scored layers' experts with fewer routes
    // than the most routed miss, as many as the misses left: key routes above, slot below.
    const uint32_t n_free = K->n_slot - K->n_used;
    uint32_t n_give = 0;
    if (n > n_free) {
        const uint32_t most = (uint32_t)(want[0] >> 32);
        for (uint32_t s = 0; s < K->n_used; s++) {
            const uint32_t key = (uint32_t)K->key[s], l = key / ne;
            if (l < il && c->scored[l] && c->routes[key] < most) give[n_give++] = (uint64_t)c->routes[key] << 32 | s;
        }
        const uint32_t k = n - n_free < n_give ? n - n_free : n_give;
        smallest(give, n_give, k);
        n_give = k;
    }
    uint32_t n_out = 0, g = 0;
    for (uint32_t i = 0; i < n; i++) {
        const int32_t e = (int32_t)(UINT32_MAX - (uint32_t)want[i]);
        int32_t s, evicted = -1;
        if (K->n_used < K->n_slot) {
            s = (int32_t)K->n_used++;
        } else {
            if (g == n_give || (uint32_t)(give[g] >> 32) >= (uint32_t)(want[i] >> 32)) break;
            s = (int32_t)(uint32_t)give[g++];
            evicted = K->key[s];
            unlink_slot(K, s);
            c->slot[evicted] = -1;
        }
        K->key[s] = (int32_t)(below + (uint32_t)e);
        push_front(K, s);
        out[n_out] = c->pend[n_out] = (magma_cache_miss){e, s, evicted};
        n_out++;
    }
    c->n_pend = n_out;
    c->pend_il = il;
    return n_out;
}

void magma_cache_settle(magma_cache *c) {
    int32_t *row = c->slot + (size_t)c->pend_il * c->n_expert;
    for (uint32_t i = 0; i < c->n_pend; i++) row[c->pend[i].expert] = c->pend[i].slot;
    c->n_pend = 0;
}

uint32_t magma_cache_fill_marks(const magma_cache *c, uint32_t keep, uint32_t *marks) {
    uint32_t room[MAGMA_CACHE_MAX_CLASSES], n = 0;
    for (uint32_t k = 0; k < c->n_class; k++) {
        const magma_cache_class *K = &c->cls[k];
        room[k] = K->n_slot > K->n_used + keep ? K->n_slot - K->n_used - keep : 0;
    }
    memset(marks, 0, (size_t)c->n_layer * c->n_expert * sizeof *marks);
    for (uint32_t il = 0; il < c->n_layer; il++) {
        uint32_t *left = &room[c->class_of[il]];
        const int32_t *row = c->slot + (size_t)il * c->n_expert;
        for (uint32_t e = 0; e < c->n_expert && *left; e++)
            if (row[e] == -1) {
                marks[(size_t)il * c->n_expert + e] = 1;
                (*left)--;
                n++;
            }
    }
    return n;
}

int magma_cache_can_lend(const magma_cache *c, uint32_t n) {
    if (n == 0 || c->lent) return 0;
    for (uint32_t k = 0; k < c->n_class; k++)
        if (c->cls[k].n_slot < n) return 0;
    return 1;
}

// Class k down to its first keep slots. A class holding more experts than that loses the least
// recently used ones, and an expert in a slot past them moves to a slot freed below: the moves to
// out, the slot table updated. Returns their count.
static uint32_t shrink_class(magma_cache *c, uint32_t k, uint32_t keep, magma_cache_move *out) {
    magma_cache_class *K = &c->cls[k];
    const uint32_t used = K->n_used;
    uint32_t n_out = 0;
    // The least recently used go, wherever they sit; a key of -1 marks the slot they leave.
    for (uint32_t i = keep; i < used; i++) {
        const int32_t s = K->tail;
        unlink_slot(K, s);
        c->slot[K->key[s]] = -1;
        K->key[s] = -1;
    }
    // As many experts are left in the slots past keep as slots were freed below: each takes the
    // next one, and its slot's place in the recency list.
    int32_t to = 0;
    for (uint32_t s = keep; s < used; s++) {
        if (K->key[s] < 0) continue;
        while (K->key[to] >= 0) to++;
        K->key[to] = K->key[s];
        K->prev[to] = K->prev[s];
        K->next[to] = K->next[s];
        if (K->prev[to] >= 0) K->next[K->prev[to]] = to;
        else K->head = to;
        if (K->next[to] >= 0) K->prev[K->next[to]] = to;
        else K->tail = to;
        c->slot[K->key[to]] = to;
        out[n_out++] = (magma_cache_move){k, (int32_t)s, to};
    }
    if (used > keep) K->n_used = keep;
    K->n_slot = keep;
    return n_out;
}

uint32_t magma_cache_lend(magma_cache *c, uint32_t n, magma_cache_move *out) {
    if (!magma_cache_can_lend(c, n)) return MAGMA_CACHE_BAD;
    uint32_t n_out = 0;
    for (uint32_t k = 0; k < c->n_class; k++) n_out += shrink_class(c, k, c->cls[k].n_slot - n, out + n_out);
    c->lent = n;
    return n_out;
}

static uint32_t resize_by(magma_cache *c, uint64_t budget, uint32_t min_slots, int within, magma_cache_move *out) {
    uint32_t slots[MAGMA_CACHE_MAX_CLASSES];
    if (c->lent || magma_cache_holds_all(c) || budget >= magma_cache_expert_bytes(c) || min_slots < c->step_max ||
        split_by(c, c->uses, budget, min_slots, within, slots) != 0)
        return MAGMA_CACHE_BAD;
    uint32_t n_out = 0;
    for (uint32_t k = 0; k < c->n_class; k++) {
        const uint32_t n = slots[k];
        if (n < c->cls[k].n_slot) n_out += shrink_class(c, k, n, out + n_out);
        else c->cls[k].n_slot = n;  // the new slots are free: slots 0 to n_used - 1 hold the experts
    }
    return n_out;
}

uint32_t magma_cache_resize(magma_cache *c, uint64_t budget, uint32_t min_slots, magma_cache_move *out) {
    return resize_by(c, budget, min_slots, 0, out);
}

uint32_t magma_cache_shrink(magma_cache *c, uint64_t budget, uint32_t min_slots, magma_cache_move *out) {
    return resize_by(c, budget, min_slots, 1, out);
}

int magma_cache_grow(magma_cache *c, const uint32_t *slots) {
    if (c->lent) return -1;
    for (uint32_t k = 0; k < c->n_class; k++)
        if (slots[k] < c->cls[k].n_slot) return -1;
    for (uint32_t k = 0; k < c->n_class; k++) c->cls[k].n_slot = slots[k];  // slots 0 to n_used - 1 hold the experts
    return 0;
}

void magma_cache_return(magma_cache *c) {
    for (uint32_t k = 0; k < c->n_class; k++) c->cls[k].n_slot += c->lent;
    c->lent = 0;
    magma_cache_settle(c);
    memset(c->scored, 0, sizeof c->scored);
}
