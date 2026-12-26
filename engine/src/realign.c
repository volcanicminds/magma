#include "realign.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <unistd.h>

#include "bytes.h"
#include "fileio.h"
#include "gguf.h"
#include "model.h"

#define GRID MAGMA_REALIGN_GRID
#define CHUNK (64ull << 20)  // bytes a read or write moves, a multiple of GRID
#define FIXED_HEADER 24ull   // magic, version, tensor count, metadata count

static uint64_t up(uint64_t v) { return (v + GRID - 1) / GRID * GRID; }

static uint8_t *new_chunk(void) {
    void *p;
    return posix_memalign(&p, GRID, CHUNK + 2 * GRID) ? NULL : p;
}

// len bytes of fd from off into buf, whole; 0 or -1.
static int read_all(int fd, void *buf, uint64_t len, uint64_t off) {
    for (uint64_t got = 0; got < len;) {
        const ssize_t n = pread(fd, (char *)buf + got, len - got, (off_t)(off + got));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        got += (uint64_t)n;
    }
    return 0;
}

static int write_all(int fd, const void *buf, uint64_t len, uint64_t off) {
    for (uint64_t put = 0; put < len;) {
        const ssize_t n = pwrite(fd, (const char *)buf + put, len - put, (off_t)(off + put));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        put += (uint64_t)n;
    }
    return 0;
}

// len bytes at file offset off into buf (GRID-aligned, len + 2 * GRID long): read from the block
// holding off to the block holding the end, so an uncached read stays on the direct path, then
// moved to buf's start. A file shorter than the last block is read to its end.
static int read_span(int fd, uint64_t file_len, uint8_t *buf, uint64_t len, uint64_t off) {
    const uint64_t a0 = off / GRID * GRID, shift = off - a0;
    uint64_t want = up(shift + len);
    if (a0 + want > file_len) want = file_len - a0;
    if (want < shift + len || read_all(fd, buf, want, a0)) return -1;
    if (shift) memmove(buf, buf + shift, len);
    return 0;
}

// The raw bytes of metadata entry i's value: from after its key to the next entry's key length,
// or to the first tensor info after the last entry.
static void kv_value_span(const magma_gguf *g, uint64_t i, const uint8_t **p, uint64_t *len) {
    const magma_kv *kv = &g->kv[i];
    const uint8_t *start = (const uint8_t *)kv->key.ptr + kv->key.len;
    const uint8_t *end = i + 1 < g->n_kv ? (const uint8_t *)g->kv[i + 1].key.ptr - 8
                                         : (const uint8_t *)g->tensors[0].name.ptr - 8;
    *p = start;
    *len = (uint64_t)(end - start);
}

static const magma_kv *find_alignment(const magma_gguf *g, uint64_t *index) {
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (magma_str_eq(g->kv[i].key, "general.alignment")) {
            *index = i;
            return &g->kv[i];
        }
    return NULL;
}

// What a copy is made from: the original g, whose metadata, names and shapes it has, and for a mix a
// second file. from[i] holds the type and the bytes of the copy's tensor i: g's own, or donor's.
typedef struct {
    magma_gguf g, donor;
    const magma_tensor **from;
    uint32_t n_mixed;             // blocks whose experts are donor's
    uint64_t mixed_bytes, own_bytes;  // those experts' bytes, donor's and g's
} source;

static const magma_gguf *file_of(const source *s, uint64_t i) {
    return s->from[i] == &s->g.tensors[i] ? &s->g : &s->donor;
}

static void source_close(source *s) {
    free(s->from);
    magma_gguf_close(&s->g);
    magma_gguf_close(&s->donor);
}

// Block il's experts from donor.
static int mix_block(source *s, unsigned long il, char *err, size_t err_len) {
    static const char *const proj[] = {"gate", "up", "down"};
    for (size_t p = 0; p < sizeof proj / sizeof *proj; p++) {
        char name[64];
        snprintf(name, sizeof name, "blk.%lu.ffn_%s_exps.weight", il, proj[p]);
        const magma_tensor *own = magma_gguf_tensor(&s->g, name), *t = magma_gguf_tensor(&s->donor, name);
        if (!own || !t) {
            magma_errf(err, err_len, "%s is not in the %s file", name, own ? "second" : "first");
            return -1;
        }
        if (own->n_dims != t->n_dims || memcmp(own->ne, t->ne, sizeof own->ne) || !magma_weight_type_ok(t->type)) {
            magma_errf(err, err_len, "%s has another shape in the second file, or a type magma does not read", name);
            return -1;
        }
        const magma_tensor **from = &s->from[own - s->g.tensors];
        if (*from == t) return 0;  // a block named twice
        *from = t;
        s->mixed_bytes += t->size;
        s->own_bytes += own->size;
    }
    s->n_mixed++;
    return 0;
}

// The blocks of layers, numbers and ranges as "0-9,11", take donor's experts.
static int mix_blocks(source *s, const char *layers, char *err, size_t err_len) {
    for (const char *p = layers;;) {
        char *end = NULL;
        const int from_digit = *p >= '0' && *p <= '9';
        const unsigned long a = strtoul(p, &end, 10);
        unsigned long z = a;
        int ok = from_digit;
        if (ok && *end == '-') {
            p = end + 1;
            ok = *p >= '0' && *p <= '9';
            z = strtoul(p, &end, 10);
        }
        if (!ok || z < a || (*end && *end != ',')) {
            magma_errf(err, err_len, "layers \"%s\": numbers and ranges are read, as 0-9,11", layers);
            return -1;
        }
        // A block past the model's last ends the loop: its experts are in neither file.
        for (unsigned long il = a;; il++) {
            if (mix_block(s, il, err, err_len)) return -1;
            if (il == z) break;
        }
        if (!*end) return 0;
        p = end + 1;
    }
}

// Opens in and, for a mix, donor (else NULL). 0, or -1 with the reason in err and nothing left open.
static int source_open(source *s, const char *in, const char *donor, const char *layers, char *err, size_t err_len) {
    memset(s, 0, sizeof *s);
    if (magma_gguf_open(&s->g, in, NULL, err, err_len)) return -1;
    if (!(s->from = malloc((s->g.n_tensors + 1) * sizeof *s->from))) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    if (s->g.n_tensors == 0) {
        magma_errf(err, err_len, "%s: a file with no tensors", in);
        goto fail;
    }
    for (uint64_t i = 0; i < s->g.n_tensors; i++) s->from[i] = &s->g.tensors[i];
    if (donor) {
        if (magma_gguf_open(&s->donor, donor, NULL, err, err_len)) goto fail;
        const magma_kv *a = magma_gguf_find(&s->g, "general.architecture"),
                       *b = magma_gguf_find(&s->donor, "general.architecture");
        if (!a || !b || a->type != MAGMA_V_STRING || b->type != MAGMA_V_STRING || a->str.len != b->str.len ||
            memcmp(a->str.ptr, b->str.ptr, a->str.len)) {
            magma_errf(err, err_len, "%s and %s are not of one architecture", in, donor);
            goto fail;
        }
        if (mix_blocks(s, layers, err, err_len)) goto fail;
    }
    // Uncached: tens of GB do not pass through the file cache.
    if (fcntl(s->g.fd, F_NOCACHE, 1) || (donor && fcntl(s->donor.fd, F_NOCACHE, 1))) {
        magma_errf(err, err_len, "uncached reads refused: %s", strerror(errno));
        goto fail;
    }
    return 0;
fail:
    source_close(s);
    return -1;
}

// The copy's header, padded to the grid, and each tensor's offset in it (off, n_tensors long); *data_len
// is the data section's length. 0, or -1 with the reason in err.
static int new_header(const source *s, magma_bytes *h, uint64_t *off, uint64_t *data_len, char *err, size_t err_len) {
    const magma_gguf *g = &s->g;
    static const char key[] = "general.alignment";
    static const uint8_t zeros[GRID];
    const uint64_t key_len = sizeof key - 1, grid64 = GRID;
    const uint32_t grid32 = (uint32_t)GRID, u32_type = MAGMA_V_U32;
    // The original's metadata bytes, then the alignment: patched in place, or a new u32 entry.
    const uint8_t *kv_start = g->base + FIXED_HEADER, *kv_end = (const uint8_t *)g->tensors[0].name.ptr - 8;
    uint64_t ai = 0;
    const magma_kv *a = find_alignment(g, &ai);
    if (a && a->type != MAGMA_V_U32 && a->type != MAGMA_V_U64) {
        magma_errf(err, err_len, "general.alignment is of a type that holds no alignment");
        return -1;
    }
    const uint64_t n_kv = g->n_kv + (a ? 0 : 1);
    int bad = magma_bytes_put(h, g->base, FIXED_HEADER) || magma_bytes_put(h, kv_start, (size_t)(kv_end - kv_start));
    if (!bad) {
        memcpy(h->p + 16, &n_kv, 8);
        if (a) {  // the value follows the key and its 4-byte type
            char *v = h->p + ((const uint8_t *)a->key.ptr + a->key.len + 4 - g->base);
            if (a->type == MAGMA_V_U32) memcpy(v, &grid32, 4);
            else memcpy(v, &grid64, 8);
        } else {
            bad = magma_bytes_put(h, &key_len, 8) || magma_bytes_put(h, key, key_len) ||
                  magma_bytes_put(h, &u32_type, 4) || magma_bytes_put(h, &grid32, 4);
        }
    }
    // The tensor infos in the original's order, each tensor on the grid after the one before.
    uint64_t next = 0;
    for (uint64_t i = 0; !bad && i < g->n_tensors; i++) {
        const magma_tensor *t = &g->tensors[i];
        off[i] = next;
        next = up(next + s->from[i]->size);
        bad = magma_bytes_put(h, &t->name.len, 8) || magma_bytes_put(h, t->name.ptr, t->name.len) ||
              magma_bytes_put(h, &t->n_dims, 4) || magma_bytes_put(h, t->ne, 8ull * t->n_dims) ||
              magma_bytes_put(h, &s->from[i]->type, 4) || magma_bytes_put(h, &off[i], 8);
    }
    if (bad || magma_bytes_put(h, zeros, up(h->n) - h->n)) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    *data_len = next;
    return 0;
}

// magma_realign, or with donor magma_mix.
static int write_copy(const char *in, const char *donor, const char *layers, const char *out, FILE *show, char *err,
                      size_t err_len) {
    source s;
    if (source_open(&s, in, donor, layers, err, err_len)) return -1;
    const uint64_t n_tensors = s.g.n_tensors;
    magma_bytes h = {0};
    char part[PATH_MAX];
    FILE *f = NULL;
    uint8_t *buf = new_chunk();
    uint64_t *off = malloc((n_tensors + 1) * sizeof *off), data_len, slices, on_grid;
    int rc = -1;
    if (!buf || !off) {
        magma_errf(err, err_len, "out of memory");
        goto end;
    }
    if (new_header(&s, &h, off, &data_len, err, err_len)) goto end;
    if (!(f = magma_part_open(out, s.g.fd, donor ? s.donor.fd : -1, part, err, err_len))) goto end;
    const int fd = fileno(f);
    struct statfs fs;
    const uint64_t need = h.n + data_len, room = fstatfs(fd, &fs) == 0 ? (uint64_t)fs.f_bavail * fs.f_bsize : UINT64_MAX;
    if (need > room) {
        magma_errf(err, err_len, "%s: the copy takes %.1f GB and the disk has %.1f free", out, (double)need / 1e9,
                   (double)room / 1e9);
        goto end;
    }
    if (fcntl(fd, F_NOCACHE, 1)) {
        magma_errf(err, err_len, "uncached writes refused: %s", strerror(errno));
        goto end;
    }
    int bad = write_all(fd, h.p, h.n, 0);
    for (uint64_t i = 0; !bad && i < n_tensors; i++) {
        const magma_tensor *t = s.from[i];
        const magma_gguf *g = file_of(&s, i);
        for (uint64_t done = 0; !bad && done < t->size; done += CHUNK) {
            const uint64_t n = t->size - done < CHUNK ? t->size - done : CHUNK;
            if (read_span(g->fd, g->len, buf, n, g->data_start + t->offset + done)) {
                magma_errf(err, err_len, "%s: reading %.*s failed", g == &s.g ? in : donor, (int)t->name.len, t->name.ptr);
                goto end;
            }
            memset(buf + n, 0, up(n) - n);  // the padding to the next tensor's block
            bad = write_all(fd, buf, up(n), h.n + off[i] + done);
        }
    }
    if (bad || fsync(fd) != 0) {
        magma_errf(err, err_len, "%s: %s", part, strerror(errno));
        goto end;
    }
    if (magma_mix_check(in, donor, layers, part, &slices, &on_grid, err, err_len)) goto end;
    FILE *done = f;
    f = NULL;
    if (magma_part_keep(done, part, out, err, err_len)) goto end;
    if (donor)
        fprintf(show, "the experts of %u layers from %s, %.2f GB in place of %.2f\n", s.n_mixed, donor,
                (double)s.mixed_bytes / 1e9, (double)s.own_bytes / 1e9);
    fprintf(show, "%s: %llu tensors on the 4 KiB grid, %llu bytes, read back equal to the original%s; expert slices on "
            "the grid %llu of %llu\n", out, (unsigned long long)n_tensors, (unsigned long long)need, donor ? "s'" : "'s",
            (unsigned long long)on_grid, (unsigned long long)slices);
    rc = 0;
end:
    if (f) magma_part_drop(f, part);
    free(buf);
    free(off);
    magma_bytes_free(&h);
    source_close(&s);
    return rc;
}

int magma_realign(const char *in, const char *out, FILE *show, char *err, size_t err_len) {
    return write_copy(in, NULL, NULL, out, show, err, err_len);
}

int magma_mix(const char *in, const char *donor, const char *layers, const char *out, FILE *show, char *err,
              size_t err_len) {
    return write_copy(in, donor, layers, out, show, err, err_len);
}

static int same_metadata(const magma_gguf *a, const magma_gguf *b, char *err, size_t err_len) {
    if (b->alignment != GRID || a->version != b->version || a->n_tensors != b->n_tensors || a->n_tensors == 0) {
        magma_errf(err, err_len, "the copy's alignment, version or tensor count is not the expected one");
        return -1;
    }
    // The same entries in the same order, an alignment entry added at the end if a had none.
    uint64_t ai = UINT64_MAX, bi = UINT64_MAX;
    const int a_has = find_alignment(a, &ai) != NULL, b_has = find_alignment(b, &bi) != NULL;
    if (!b_has || b->n_kv != a->n_kv + (a_has ? 0 : 1) || (a_has ? bi != ai : bi != a->n_kv)) {
        magma_errf(err, err_len, "the copy's metadata count, or the alignment's place in it, differs");
        return -1;
    }
    for (uint64_t i = 0; i < a->n_kv; i++) {
        const uint8_t *pa, *pb;
        uint64_t la, lb;
        kv_value_span(a, i, &pa, &la);
        kv_value_span(b, i, &pb, &lb);
        const magma_str ka = a->kv[i].key, kb = b->kv[i].key;
        if (ka.len != kb.len || memcmp(ka.ptr, kb.ptr, ka.len) || (i != ai && (la != lb || memcmp(pa, pb, la)))) {
            magma_errf(err, err_len, "metadata entry %llu (%.*s) differs", (unsigned long long)i, (int)ka.len, ka.ptr);
            return -1;
        }
    }
    return 0;
}

int magma_realign_check(const char *in, const char *copy, uint64_t *slices, uint64_t *on_grid, char *err,
                        size_t err_len) {
    return magma_mix_check(in, NULL, NULL, copy, slices, on_grid, err, err_len);
}

int magma_mix_check(const char *in, const char *donor, const char *layers, const char *copy, uint64_t *slices,
                    uint64_t *on_grid, char *err, size_t err_len) {
    source s;
    magma_gguf b;
    if (source_open(&s, in, donor, layers, err, err_len)) return -1;
    if (magma_gguf_open(&b, copy, NULL, err, err_len)) {
        source_close(&s);
        return -1;
    }
    uint64_t n_slices = 0, n_on_grid = 0;
    int rc = -1;
    uint8_t *ba = new_chunk(), *bb = new_chunk();
    if (!ba || !bb) {
        magma_errf(err, err_len, "out of memory");
        goto end;
    }
    if (fcntl(b.fd, F_NOCACHE, 1)) {
        magma_errf(err, err_len, "uncached reads refused: %s", strerror(errno));
        goto end;
    }
    if (same_metadata(&s.g, &b, err, err_len)) goto end;
    for (uint64_t i = 0; i < s.g.n_tensors; i++) {
        const magma_tensor *ta = s.from[i], *tb = &b.tensors[i];
        const magma_gguf *a = file_of(&s, i);
        const int name_len = (int)ta->name.len;
        if (ta->name.len != tb->name.len || memcmp(ta->name.ptr, tb->name.ptr, ta->name.len) || ta->n_dims != tb->n_dims ||
            ta->type != tb->type || ta->size != tb->size || memcmp(ta->ne, tb->ne, sizeof ta->ne)) {
            magma_errf(err, err_len, "tensor %llu (%.*s): name, type or shape differs", (unsigned long long)i, name_len,
                       ta->name.ptr);
            goto end;
        }
        const uint64_t at = b.data_start + tb->offset;
        if (at % GRID) {
            magma_errf(err, err_len, "tensor %.*s is off the 4 KiB grid", name_len, ta->name.ptr);
            goto end;
        }
        if (tb->n_dims == 3 && memmem(tb->name.ptr, tb->name.len, "_exps", 5)) {  // ne[2] slices, one an expert
            n_slices += tb->ne[2];
            if (tb->size / tb->ne[2] % GRID == 0) n_on_grid += tb->ne[2];
        }
        for (uint64_t done = 0; done < ta->size; done += CHUNK) {
            const uint64_t n = ta->size - done < CHUNK ? ta->size - done : CHUNK;
            if (read_span(a->fd, a->len, ba, n, a->data_start + ta->offset + done) || read_span(b.fd, b.len, bb, n, at + done)) {
                magma_errf(err, err_len, "tensor %.*s: reading it failed", name_len, ta->name.ptr);
                goto end;
            }
            if (memcmp(ba, bb, n)) {
                magma_errf(err, err_len, "tensor %.*s: its bytes differ", name_len, ta->name.ptr);
                goto end;
            }
        }
    }
    if (slices) *slices = n_slices;
    if (on_grid) *on_grid = n_on_grid;
    rc = 0;
end:
    free(ba);
    free(bb);
    source_close(&s);
    magma_gguf_close(&b);
    return rc;
}
