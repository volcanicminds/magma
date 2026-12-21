// A copy of a GGUF file with general.alignment 4096: every tensor then starts on the 4 KiB grid,
// and so does every expert slice whose size is a multiple of 4 KiB, which the engine's uncached
// reads then take straight into their slots, with no bounce copy nor edge blocks. The metadata and
// the tensors' bytes are the original's; only the offsets, the padding and the one key change.
//
//   realign_gguf copy <in.gguf> <out.gguf>    writes out, refusing to overwrite it
//   realign_gguf check <in.gguf> <out.gguf>   exit 0 when out is in realigned: every metadata
//                                             value's bytes equal but the alignment's, every tensor's
//                                             name, type, shape and bytes equal, every offset on the
//                                             grid; prints the expert slices on the grid
//
// Both read and write uncached (F_NOCACHE), so 25 GB do not pass through the file cache.
// Build: make -C engine build/realign_gguf
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gguf.h"

#define GRID 4096ull
#define CHUNK (64ull << 20)  // bytes a read or write moves, a multiple of GRID
#define FIXED_HEADER 24ull   // magic, version, tensor count, metadata count

static uint64_t up(uint64_t v) { return (v + GRID - 1) / GRID * GRID; }

static int die(const char *what) {
    fprintf(stderr, "realign_gguf: %s\n", what);
    return 1;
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

static void put_u32(uint8_t **p, uint32_t v) {
    memcpy(*p, &v, 4);
    *p += 4;
}
static void put_u64(uint8_t **p, uint64_t v) {
    memcpy(*p, &v, 8);
    *p += 8;
}

static int copy(const char *in_path, const char *out_path) {
    char err[512];
    magma_gguf g;
    if (magma_gguf_open(&g, in_path, NULL, err, sizeof err)) return die(err);
    if (g.n_tensors == 0) return die("a file with no tensors");
    // The original's metadata bytes, then the alignment: patched in place, or a new u32 entry.
    const uint8_t *kv_start = g.base + FIXED_HEADER, *kv_end = (const uint8_t *)g.tensors[0].name.ptr - 8;
    uint64_t ai = 0;
    const magma_kv *a = find_alignment(&g, &ai);
    if (a && a->type != MAGMA_V_U32 && a->type != MAGMA_V_U64) return die("general.alignment of an unknown type");
    static const char key[] = "general.alignment";
    const uint64_t added = a ? 0 : 8 + sizeof key - 1 + 4 + 4;
    uint64_t infos = 0;
    for (uint64_t i = 0; i < g.n_tensors; i++) infos += 8 + g.tensors[i].name.len + 4 + 8ull * g.tensors[i].n_dims + 4 + 8;
    const uint64_t header = FIXED_HEADER + (uint64_t)(kv_end - kv_start) + added + infos, data_start = up(header);
    uint8_t *h = calloc(1, data_start);
    if (!h) return die("out of memory");
    uint8_t *p = h;
    memcpy(p, g.base, FIXED_HEADER);
    const uint64_t n_kv = g.n_kv + (a ? 0 : 1);
    memcpy(p + 16, &n_kv, 8);
    p += FIXED_HEADER;
    memcpy(p, kv_start, (size_t)(kv_end - kv_start));
    if (a) {  // the value follows the key and its 4-byte type
        uint8_t *v = p + ((const uint8_t *)a->key.ptr + a->key.len + 4 - kv_start);
        if (a->type == MAGMA_V_U32)
            memcpy(v, &(uint32_t){GRID}, 4);
        else
            memcpy(v, &(uint64_t){GRID}, 8);
    }
    p += kv_end - kv_start;
    if (!a) {
        put_u64(&p, sizeof key - 1);
        memcpy(p, key, sizeof key - 1);
        p += sizeof key - 1;
        put_u32(&p, MAGMA_V_U32);
        put_u32(&p, (uint32_t)GRID);
    }
    // The tensor infos in the original's order, each tensor on the grid after the one before.
    uint64_t *off = malloc(g.n_tensors * sizeof *off), next = 0;
    if (!off) return die("out of memory");
    for (uint64_t i = 0; i < g.n_tensors; i++) {
        const magma_tensor *t = &g.tensors[i];
        off[i] = next;
        next = up(next + t->size);
        put_u64(&p, t->name.len);
        memcpy(p, t->name.ptr, t->name.len);
        p += t->name.len;
        put_u32(&p, t->n_dims);
        for (uint32_t d = 0; d < t->n_dims; d++) put_u64(&p, t->ne[d]);
        put_u32(&p, t->type);
        put_u64(&p, off[i]);
    }
    if ((uint64_t)(p - h) != header) return die("header size mismatch");

    const int in = g.fd, out = open(out_path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (out < 0) {
        snprintf(err, sizeof err, "%s: %s", out_path, strerror(errno));
        return die(err);
    }
    if (fcntl(in, F_NOCACHE, 1) || fcntl(out, F_NOCACHE, 1)) return die("F_NOCACHE refused");
    uint8_t *buf;
    if (posix_memalign((void **)&buf, GRID, CHUNK + 2 * GRID)) return die("out of memory");
    if (write_all(out, h, data_start, 0)) return die("writing the header failed");
    uint64_t moved = 0;
    for (uint64_t i = 0; i < g.n_tensors; i++) {
        const magma_tensor *t = &g.tensors[i];
        for (uint64_t done = 0; done < t->size; done += CHUNK) {
            const uint64_t n = t->size - done < CHUNK ? t->size - done : CHUNK;
            if (read_span(in, g.len, buf, n, g.data_start + t->offset + done)) return die("reading a tensor failed");
            memset(buf + n, 0, up(n) - n);  // the padding to the next tensor's block
            if (write_all(out, buf, up(n), data_start + off[i] + done)) return die("writing a tensor failed");
            moved += n;
        }
    }
    if (fsync(out) || close(out)) return die("closing the copy failed");
    printf("copy: %llu tensors, %llu bytes, data from %llu (was %llu), file %llu bytes (was %zu)\n",
           (unsigned long long)g.n_tensors, (unsigned long long)moved, (unsigned long long)data_start,
           (unsigned long long)g.data_start, (unsigned long long)(data_start + next), g.len);
    free(buf);
    free(off);
    free(h);
    magma_gguf_close(&g);
    return 0;
}

static int check(const char *in_path, const char *out_path) {
    char err[512];
    magma_gguf a, b;
    if (magma_gguf_open(&a, in_path, NULL, err, sizeof err) || magma_gguf_open(&b, out_path, NULL, err, sizeof err))
        return die(err);
    int bad = 0;
    if (b.alignment != GRID) printf("FAIL alignment %llu\n", (unsigned long long)b.alignment), bad++;
    if (a.version != b.version || a.n_tensors != b.n_tensors) printf("FAIL version or tensor count\n"), bad++;
    // Metadata: the same entries in the same order, an alignment entry added at the end if a had none.
    uint64_t ai = UINT64_MAX, bi = UINT64_MAX;
    const int a_has = find_alignment(&a, &ai) != NULL, b_has = find_alignment(&b, &bi) != NULL;
    if (!b_has || b.n_kv != a.n_kv + (a_has ? 0 : 1) || (a_has ? bi != ai : bi != a.n_kv))
        printf("FAIL metadata count or the alignment's place\n"), bad++;
    for (uint64_t i = 0; !bad && i < a.n_kv; i++) {
        const uint8_t *pa, *pb;
        uint64_t la, lb;
        kv_value_span(&a, i, &pa, &la);
        kv_value_span(&b, i, &pb, &lb);
        if (a.kv[i].key.len != b.kv[i].key.len || memcmp(a.kv[i].key.ptr, b.kv[i].key.ptr, a.kv[i].key.len) ||
            (i != ai && (la != lb || memcmp(pa, pb, la)))) {
            printf("FAIL metadata entry %llu (%.*s)\n", (unsigned long long)i, (int)a.kv[i].key.len, a.kv[i].key.ptr);
            bad++;
        }
    }
    uint64_t slices = 0, on_grid = 0, bytes = 0;
    uint8_t *ba, *bb;
    if (posix_memalign((void **)&ba, GRID, CHUNK + 2 * GRID) || posix_memalign((void **)&bb, GRID, CHUNK + 2 * GRID))
        return die("out of memory");
    if (fcntl(a.fd, F_NOCACHE, 1) || fcntl(b.fd, F_NOCACHE, 1)) return die("F_NOCACHE refused");
    for (uint64_t i = 0; !bad && i < a.n_tensors; i++) {
        const magma_tensor *ta = &a.tensors[i], *tb = &b.tensors[i];
        if (ta->name.len != tb->name.len || memcmp(ta->name.ptr, tb->name.ptr, ta->name.len) || ta->n_dims != tb->n_dims ||
            ta->type != tb->type || ta->size != tb->size || memcmp(ta->ne, tb->ne, sizeof ta->ne)) {
            printf("FAIL tensor %llu (%.*s): name, type or shape\n", (unsigned long long)i, (int)ta->name.len, ta->name.ptr);
            bad++;
            break;
        }
        const uint64_t at = b.data_start + tb->offset;
        if (at % GRID) printf("FAIL tensor %.*s off the grid\n", (int)tb->name.len, tb->name.ptr), bad++;
        if (ta->n_dims == 3 && memmem(tb->name.ptr, tb->name.len, "_exps", 5)) {  // ne[2] slices of size / ne[2] bytes
            const uint64_t slice = tb->size / tb->ne[2];
            slices += tb->ne[2];
            if (at % GRID == 0 && slice % GRID == 0) on_grid += tb->ne[2];
        }
        for (uint64_t done = 0; !bad && done < ta->size; done += CHUNK) {
            const uint64_t n = ta->size - done < CHUNK ? ta->size - done : CHUNK;
            if (read_span(a.fd, a.len, ba, n, a.data_start + ta->offset + done) ||
                read_span(b.fd, b.len, bb, n, b.data_start + tb->offset + done))
                return die("reading a tensor failed");
            if (memcmp(ba, bb, n)) printf("FAIL tensor %.*s: bytes differ\n", (int)ta->name.len, ta->name.ptr), bad++;
        }
        bytes += ta->size;
    }
    printf("check: %s; %llu tensors, %llu bytes compared; expert slices on the 4 KiB grid: %llu of %llu; data from "
           "%llu (was %llu)\n",
           bad ? "FAIL" : "ok", (unsigned long long)a.n_tensors, (unsigned long long)bytes, (unsigned long long)on_grid,
           (unsigned long long)slices, (unsigned long long)b.data_start, (unsigned long long)a.data_start);
    magma_gguf_close(&a);
    magma_gguf_close(&b);
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "copy")) return copy(argv[2], argv[3]);
    if (argc == 4 && !strcmp(argv[1], "check")) return check(argv[2], argv[3]);
    fprintf(stderr, "usage: realign_gguf copy|check <in.gguf> <out.gguf>\n");
    return 2;
}
