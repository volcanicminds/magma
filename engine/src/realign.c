#include "realign.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bytes.h"
#include "exl3.h"
#include "fileio.h"
#include "gguf.h"
#include "kernels.h"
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

// A tensor made from EXL3's files: tensor k (MAGMA_EXL3_*) of block il.
typedef struct {
    magma_tensor t;
    char name[64];
    magma_exl3_dims dims;
    uint32_t il;
    int k;
} made;

// What a copy is made from: the original g, whose metadata, names and shapes it has, and for a mix a
// second file or a folder of EXL3's. from[i] holds the type and the bytes of the copy's tensor i of n:
// g's own, donor's or one of made, in g's order and then the tensors g does not have.
typedef struct {
    magma_gguf g, donor;
    magma_exl3 *exl3;
    made *made;
    uint64_t n, n_made;
    const magma_tensor **from;
    uint32_t n_mixed;             // blocks whose experts are donor's
    uint64_t mixed_bytes, own_bytes;  // those experts' bytes, donor's and g's
} source;

// Whether t, one of from, is g's own.
static int is_own(const source *s, const magma_tensor *t) {
    const uintptr_t at = (uintptr_t)t, first = (uintptr_t)s->g.tensors;
    return at >= first && at < first + s->g.n_tensors * sizeof *t;
}

// Bytes [done, done + n) of the copy's tensor i into buf (as read_span's). 0 or -1.
static int read_source(const source *s, uint64_t i, uint64_t done, uint64_t n, uint8_t *buf) {
    const magma_tensor *t = s->from[i];
    if (is_own(s, t))
        return read_span(s->g.fd, s->g.len, buf, n, s->g.data_start + t->offset + done);
    if (!s->exl3) return read_span(s->donor.fd, s->donor.len, buf, n, s->donor.data_start + t->offset + done);
    const made *m = (const made *)((const char *)t - offsetof(made, t));
    return magma_exl3_read(s->exl3, m->il, &m->dims, m->k, done, n, buf);
}

static void source_close(source *s) {
    free(s->from);
    free(s->made);
    magma_exl3_close(s->exl3);
    magma_gguf_close(&s->g);
    magma_gguf_close(&s->donor);
}

// The experts block il keeps at 3 bits too (b3.h) go with its own: their from entries become NULL, which source_open
// closes up.
static void drop_b3(source *s, unsigned long il) {
    for (int k = 0; k < MAGMA_B3_N; k++) {
        char name[64];
        snprintf(name, sizeof name, "blk.%lu.%s", il, magma_b3_suffix[k]);
        const magma_tensor *t = magma_gguf_tensor(&s->g, name);
        if (!t) continue;
        s->from[t - s->g.tensors] = NULL;
        s->own_bytes += t->size;
    }
}

// Block il's experts from donor. Over an EXL3 block of g's the block's scales go too: its from entries
// become NULL, which source_open closes up.
static int mix_block(source *s, unsigned long il, char *err, size_t err_len) {
    static const char *const proj[] = {"gate", "up", "down"};
    int n_exl3 = 0;
    for (size_t p = 0; p < sizeof proj / sizeof *proj; p++) {
        char name[64];
        snprintf(name, sizeof name, "blk.%lu.ffn_%s_exps.weight", il, proj[p]);
        const magma_tensor *own = magma_gguf_tensor(&s->g, name), *t = magma_gguf_tensor(&s->donor, name);
        if (!own || !t) {
            magma_errf(err, err_len, "%s is not in the %s file", name, own ? "second" : "first");
            return -1;
        }
        // An EXL3 block's scales are tensors of its own, which are read from EXL3's files alone.
        if (magma_exl3_bits(t->type)) {
            magma_errf(err, err_len, "%s is already EXL3's in the second file: name EXL3's own folder", name);
            return -1;
        }
        n_exl3 += magma_exl3_bits(own->type) != 0;
        if (own->n_dims != t->n_dims || memcmp(own->ne, t->ne, sizeof own->ne)) {
            magma_errf(err, err_len, "%s has another shape in the second file", name);
            return -1;
        }
        if (!magma_k_matvec_id_has(t->type)) {
            magma_errf(err, err_len, "%s is %s in the second file: magma runs routed experts of 4 bits or fewer", name,
                       magma_type_name(t->type));
            return -1;
        }
        const magma_tensor **from = &s->from[own - s->g.tensors];
        if (*from == t) return 0;  // a block named twice
        *from = t;
        s->mixed_bytes += t->size;
        s->own_bytes += own->size;
    }
    for (int k = MAGMA_EXL3_DOWN + 1; n_exl3 && k < MAGMA_EXL3_N; k++) {
        char name[64];
        snprintf(name, sizeof name, "blk.%lu.%s", il, magma_exl3_suffix[k]);
        const magma_tensor *scales = magma_gguf_tensor(&s->g, name);
        if (!scales) {
            magma_errf(err, err_len, "%s is not in the first file", name);
            return -1;
        }
        s->from[scales - s->g.tensors] = NULL;
        s->own_bytes += scales->size;
    }
    drop_b3(s, il);
    s->n_mixed++;
    return 0;
}

// Block il's experts from EXL3's files, their scales as tensors of their own, over the block's if it has them.
static int exl3_block(source *s, uint32_t il, char *err, size_t err_len) {
    const magma_tensor *own[MAGMA_EXL3_N] = {0};
    made *m = &s->made[s->n_made];
    memset(m, 0, MAGMA_EXL3_N * sizeof *m);
    for (int k = 0; k < MAGMA_EXL3_N; k++) {
        snprintf(m[k].name, sizeof m[k].name, "blk.%u.%s", il, magma_exl3_suffix[k]);
        own[k] = magma_gguf_tensor(&s->g, m[k].name);
        if (k <= MAGMA_EXL3_SU ? k < MAGMA_EXL3_SU && !own[k] : !own[k] != !own[MAGMA_EXL3_SU]) {
            magma_errf(err, err_len, "%s is not in the first file, or without the block's others", m[k].name);
            return -1;
        }
    }
    const uint64_t *ne = own[MAGMA_EXL3_GATE]->ne;
    if (s->from[own[MAGMA_EXL3_GATE] - s->g.tensors] != own[MAGMA_EXL3_GATE]) return 0;  // a block named twice
    if (ne[0] > UINT32_MAX || ne[1] > UINT32_MAX || ne[2] > UINT32_MAX) {
        magma_errf(err, err_len, "%s is too large", m->name);
        return -1;
    }
    const magma_exl3_dims dims = {(uint32_t)ne[0], (uint32_t)ne[1], (uint32_t)ne[2]};
    const int bits = magma_exl3_check(s->exl3, il, &dims, err, err_len);
    if (bits < 0) return -1;
    for (int k = 0; k < MAGMA_EXL3_N; k++) {
        magma_tensor *t = &m[k].t;
        uint32_t block, bytes;
        t->n_dims = magma_exl3_shape(&dims, k, t->ne);
        t->type = k <= MAGMA_EXL3_DOWN ? magma_exl3_type((uint32_t)bits) : MAGMA_T_F16;
        if (own[k] && (own[k]->n_dims != t->n_dims || memcmp(own[k]->ne, t->ne, sizeof t->ne))) {
            magma_errf(err, err_len, "%s is not of the gate's shape", m[k].name);
            return -1;
        }
        magma_type_block(t->type, &block, &bytes);
        t->size = t->ne[0] / block * bytes * t->ne[1] * t->ne[2];
        t->name = (magma_str){m[k].name, strlen(m[k].name)};
        m[k].dims = dims;
        m[k].il = il;
        m[k].k = k;
        s->from[own[k] ? (uint64_t)(own[k] - s->g.tensors) : s->n++] = t;
        s->mixed_bytes += t->size;
        if (own[k]) s->own_bytes += own[k]->size;
    }
    s->n_made += MAGMA_EXL3_N;
    drop_b3(s, il);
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
            if (s->exl3 && il > UINT32_MAX) {
                magma_errf(err, err_len, "layers \"%s\": no layer %lu", layers, il);
                return -1;
            }
            if (s->exl3 ? exl3_block(s, (uint32_t)il, err, err_len) : mix_block(s, il, err, err_len)) return -1;
            if (il == z) break;
        }
        if (!*end) return 0;
        p = end + 1;
    }
}

// Opens in and, for a mix, donor (else NULL), a GGUF or a folder with EXL3's files. 0, or -1 with the reason in err and nothing left open.
static int source_open(source *s, const char *in, const char *donor, const char *layers, char *err, size_t err_len) {
    memset(s, 0, sizeof *s);
    if (magma_gguf_open(&s->g, in, NULL, err, err_len)) return -1;
    // Each block with experts has three tensors of g's: room for every block's as EXL3.
    const uint64_t blocks = s->g.n_tensors / 3 + 1;
    struct stat st;
    const int folder = donor && stat(donor, &st) == 0 && S_ISDIR(st.st_mode);
    s->from = malloc((s->g.n_tensors + blocks * MAGMA_EXL3_N) * sizeof *s->from);
    s->made = folder ? malloc(blocks * MAGMA_EXL3_N * sizeof *s->made) : NULL;
    if (!s->from || (folder && !s->made)) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    if (s->g.n_tensors == 0) {
        magma_errf(err, err_len, "%s: a file with no tensors", in);
        goto fail;
    }
    s->n = s->g.n_tensors;
    for (uint64_t i = 0; i < s->n; i++) s->from[i] = &s->g.tensors[i];
    if (folder) {
        if (!(s->exl3 = magma_exl3_open(donor, err, err_len)) || mix_blocks(s, layers, err, err_len)) goto fail;
    } else if (donor) {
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
    uint64_t kept = 0;
    for (uint64_t i = 0; i < s->n; i++)
        if (s->from[i]) s->from[kept++] = s->from[i];
    s->n = kept;
    // Uncached: tens of GB do not pass through the file cache.
    if (fcntl(s->g.fd, F_NOCACHE, 1) || (donor && !folder && fcntl(s->donor.fd, F_NOCACHE, 1))) {
        magma_errf(err, err_len, "uncached reads refused: %s", strerror(errno));
        goto fail;
    }
    return 0;
fail:
    source_close(s);
    return -1;
}

// Whether the copy's metadata gets MAGMA_MIX_KEY.
static int marks(const source *s) { return s->n_mixed > 0 && !magma_gguf_find(&s->g, MAGMA_MIX_KEY); }

// The copy's header, padded to the grid, and each tensor's offset in it (off, s->n long); *data_len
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
    const int mark = marks(s);
    const uint64_t n_kv = g->n_kv + (a ? 0 : 1) + (mark ? 1 : 0);
    int bad = magma_bytes_put(h, g->base, FIXED_HEADER) || magma_bytes_put(h, kv_start, (size_t)(kv_end - kv_start));
    if (!bad) {
        memcpy(h->p + 8, &s->n, 8);
        memcpy(h->p + 16, &n_kv, 8);
        if (a) {  // the value follows the key and its 4-byte type
            char *v = h->p + ((const uint8_t *)a->key.ptr + a->key.len + 4 - g->base);
            if (a->type == MAGMA_V_U32) memcpy(v, &grid32, 4);
            else memcpy(v, &grid64, 8);
        } else {
            bad = magma_bytes_put(h, &key_len, 8) || magma_bytes_put(h, key, key_len) ||
                  magma_bytes_put(h, &u32_type, 4) || magma_bytes_put(h, &grid32, 4);
        }
        static const char mix[] = MAGMA_MIX_KEY;
        const uint64_t mix_len = sizeof mix - 1;
        const uint32_t one = 1;
        if (mark)
            bad = bad || magma_bytes_put(h, &mix_len, 8) || magma_bytes_put(h, mix, mix_len) ||
                  magma_bytes_put(h, &u32_type, 4) || magma_bytes_put(h, &one, 4);
    }
    // The tensor infos in the original's order, then the ones it does not have, each tensor on the grid
    // after the one before.
    uint64_t next = 0;
    for (uint64_t i = 0; !bad && i < s->n; i++) {
        const magma_tensor *t = s->from[i];
        off[i] = next;
        next = up(next + t->size);
        bad = magma_bytes_put(h, &t->name.len, 8) || magma_bytes_put(h, t->name.ptr, t->name.len) ||
              magma_bytes_put(h, &t->n_dims, 4) || magma_bytes_put(h, t->ne, 8ull * t->n_dims) ||
              magma_bytes_put(h, &t->type, 4) || magma_bytes_put(h, &off[i], 8);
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
    const uint64_t n_tensors = s.n;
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
    if (!(f = magma_part_open(out, s.g.fd, donor && !s.exl3 ? s.donor.fd : -1, part, err, err_len))) goto end;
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
        for (uint64_t done = 0; !bad && done < t->size; done += CHUNK) {
            const uint64_t n = t->size - done < CHUNK ? t->size - done : CHUNK;
            if (read_source(&s, i, done, n, buf)) {
                magma_errf(err, err_len, "%s: reading %.*s failed", is_own(&s, t) ? in : donor,
                           (int)t->name.len, t->name.ptr);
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

// b against a, the n tensors it should hold and, with mark, a mix's entry at the end.
static int same_metadata(const magma_gguf *a, uint64_t n, int mark, const magma_gguf *b, char *err, size_t err_len) {
    if (b->alignment != GRID || a->version != b->version || b->n_tensors != n || n == 0) {
        magma_errf(err, err_len, "the copy's alignment, version or tensor count is not the expected one");
        return -1;
    }
    // The same entries in the same order, an alignment entry added after them if a had none.
    uint64_t ai = UINT64_MAX, bi = UINT64_MAX;
    const int a_has = find_alignment(a, &ai) != NULL, b_has = find_alignment(b, &bi) != NULL;
    const uint64_t n_kv = a->n_kv + (a_has ? 0 : 1);
    if (mark && (b->n_kv == 0 || !magma_str_eq(b->kv[b->n_kv - 1].key, MAGMA_MIX_KEY))) {
        magma_errf(err, err_len, "the copy's metadata does not end with " MAGMA_MIX_KEY);
        return -1;
    }
    if (!b_has || b->n_kv != n_kv + (mark ? 1 : 0) || (a_has ? bi != ai : bi != a->n_kv)) {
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
    if (same_metadata(&s.g, s.n, marks(&s), &b, err, err_len)) goto end;
    for (uint64_t i = 0; i < s.n; i++) {
        const magma_tensor *ta = s.from[i], *tb = &b.tensors[i];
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
            if (read_source(&s, i, done, n, ba) || read_span(b.fd, b.len, bb, n, at + done)) {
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
