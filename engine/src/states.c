#include "states.h"

#include <arm_acle.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "bytes.h"
#include "gguf.h"

_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the files are little endian, written as the host lays out");

#define MAGIC "MAGMASTA"
#define F_SYSTEM 1u
#define F_MTP 2u
#define F_MTP_H 4u
#define F_KV_V4 8u  // the 8-bit cache's values at q4_0's 16 levels (magma_fwd_state_format)
#define IO_CHUNK (16u << 20)        // the most bytes one read or write call moves
#define DISK_MARGIN (256ull << 20)  // left free on the disk after a write
#define HASH_HEX 16
#define HEADER_BYTES 64  // the header's fields, the first bytes of its page
#define SUFFIX ".state"
#define TMP_SUFFIX ".tmp"

typedef struct {
    char name[NAME_MAX + 1];
    uint32_t n_pos, n_parts;
    uint32_t *ids;
    uint64_t *sums;  // the parts' checksums
    uint64_t bytes;  // the file's
    int system;
    int foreign;  // another model's or format's: counted in the space and removed for it, never read
    int going;    // continued by the state being written, which removes it: outside the caps
    double used;  // the last write or read, seconds since the epoch: the file's mtime across restarts
} entry;

struct magma_states {
    char *dir;
    uint32_t max_convs;
    uint64_t max_bytes;
    uint64_t key;
    uint32_t kv_f16;
    int v4, mtp;
    char prefix[64];  // <key>-<format>-
    entry *e;
    int n, cap;
};

uint32_t magma_crc32c(uint32_t crc, const void *p, uint64_t n) {
    const uint8_t *s = p;
    crc = ~crc;
    for (; n && ((uintptr_t)s & 7); n--) crc = __crc32cb(crc, *s++);
    for (; n >= 8; n -= 8, s += 8) {
        uint64_t v;
        memcpy(&v, s, sizeof v);
        crc = __crc32cd(crc, v);
    }
    for (; n; n--) crc = __crc32cb(crc, *s++);
    return ~crc;
}

static double wall_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void pack(const magma_states_head *h, uint8_t out[HEADER_BYTES]) {
    memset(out, 0, HEADER_BYTES);
    memcpy(out, MAGIC, 8);
    memcpy(out + 8, &h->version, 4);
    memcpy(out + 12, &h->flags, 4);
    memcpy(out + 16, &h->key, 8);
    memcpy(out + 24, &h->kv_f16, 4);
    memcpy(out + 28, &h->n_pos, 4);
    memcpy(out + 32, &h->mtp_done, 4);
    memcpy(out + 36, &h->crc, 4);
    memcpy(out + 40, &h->span, 8);
    memcpy(out + 48, &h->n_parts, 4);
}

static magma_fwd_state_pos pos_of(const magma_states_head *h) {
    return (magma_fwd_state_pos){.n_pos = h->n_pos, .mtp_done = h->mtp_done, .mtp_has_h = (h->flags & F_MTP_H) != 0};
}

static void path_of(const magma_states *s, const char *name, const char *suffix, char out[PATH_MAX]) {
    snprintf(out, PATH_MAX, "%s/%s%s", s->dir, name, suffix);
}

// Why a header cannot be this server's, NULL when it can: another model, version or format.
static const char *foreign(const magma_states *s, const magma_states_head *h, int system) {
    if (h->version != MAGMA_FWD_STATE_VERSION) return "another engine version's";
    if (h->key != s->key) return "another model's";
    if (h->kv_f16 != s->kv_f16 || ((h->flags & F_KV_V4) != 0) != s->v4) return "another KV cache format's";
    if (((h->flags & F_MTP) != 0) != s->mtp) return h->flags & F_MTP ? "a server's with the MTP draft" : "a server's without the MTP draft";
    if (((h->flags & F_SYSTEM) != 0) != system) return "of another kind than its name";
    return NULL;
}

// Whether a header's positions agree with its flags and its parts with this forward's.
static int consistent(const magma_states *s, const magma_fwd *f, const magma_states_head *h) {
    const magma_fwd_state_pos p = pos_of(h);
    if (p.n_pos == 0 || p.mtp_done > p.n_pos || (!s->mtp && (p.mtp_done || p.mtp_has_h))) return 0;
    return h->n_parts == magma_fwd_state_parts(&p) && h->span == magma_fwd_state_bytes(f, &p);
}

static int read_all(int fd, void *p, uint64_t n) {
    uint8_t *d = p;
    while (n) {
        const ssize_t r = read(fd, d, n < IO_CHUNK ? (size_t)n : IO_CHUNK);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        d += r;
        n -= (uint64_t)r;
    }
    return 0;
}

static int write_all(int fd, const void *p, uint64_t n) {
    const uint8_t *s = p;
    while (n) {
        const ssize_t w = write(fd, s, n < IO_CHUNK ? (size_t)n : IO_CHUNK);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return -1;
        s += w;
        n -= (uint64_t)w;
    }
    return 0;
}

// ---------------------------------------------------------------- one file

// A part's checksum, two CRC-32C side by side in the low and the high half: over the pieces' even and
// odd 8-byte words, a piece's last bytes filled to 16 with zeros, then over their length. One serial
// CRC waits on itself; two run together. 64 bits because equal checksums stand for equal parts.
static uint64_t part_sum(const magma_fwd_state_part *p) {
    uint32_t a = ~0u, b = ~0u;
    uint64_t bytes = 0, w[2];
    for (int k = 0; k < p->n; k++) {
        const uint8_t *s = p->v[k].iov_base;
        size_t n = p->v[k].iov_len;
        bytes += n;
        for (; n >= sizeof w; n -= sizeof w, s += sizeof w) {
            memcpy(w, s, sizeof w);
            a = __crc32cd(a, w[0]);
            b = __crc32cd(b, w[1]);
        }
        if (!n) continue;
        memset(w, 0, sizeof w);
        memcpy(w, s, n);
        a = __crc32cd(a, w[0]);
        b = __crc32cd(b, w[1]);
    }
    return (uint64_t)__crc32cd(b, bytes) << 32 | __crc32cd(a, bytes);
}

// Moves a part's pieces between memory and the file at `at`, IO_CHUNK a call where a piece is no more.
static int part_move(int fd, const magma_fwd_state_part *p, uint64_t at, int out) {
    struct iovec v[256];
    size_t done = 0;  // of piece k
    for (int k = 0; k < p->n;) {
        int m = 0;
        uint64_t bytes = 0;
        for (; k + m < p->n && m < (int)(sizeof v / sizeof v[0]); m++) {
            const struct iovec *from = &p->v[k + m];
            const size_t skip = m ? 0 : done;
            if (m && bytes + from->iov_len > IO_CHUNK) break;
            v[m] = (struct iovec){(uint8_t *)from->iov_base + skip, from->iov_len - skip};
            bytes += v[m].iov_len;
        }
        const ssize_t r = out ? pwritev(fd, v, m, (off_t)at) : preadv(fd, v, m, (off_t)at);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        at += (uint64_t)r;
        for (size_t left = (size_t)r; left;) {
            const size_t rest = p->v[k].iov_len - done;
            if (left < rest) {
                done += left;
                break;
            }
            left -= rest;
            done = 0;
            k++;
        }
    }
    return 0;
}

typedef struct {
    int fd;
    uint64_t at, bytes;  // where the part handed next lies; the bytes to write
    uint64_t *sums;
    magma_states_base base;  // the file's own parts: n_parts 0 for none
    int damaged;
} part_io;

static int kept(const part_io *c, uint32_t i) { return i < c->base.n_parts && c->base.sums[i] == c->sums[i]; }

static int io_sum(void *ctx, const magma_fwd_state_part *p) {
    part_io *c = ctx;
    c->sums[p->i] = part_sum(p);
    for (int k = 0; !kept(c, p->i) && k < p->n; k++) c->bytes += p->v[k].iov_len;
    return 0;
}

static int io_put(void *ctx, const magma_fwd_state_part *p) {
    part_io *c = ctx;
    const uint64_t at = c->at;
    c->at += p->room;
    return kept(c, p->i) ? 0 : part_move(c->fd, p, at, 1);
}

static int io_get(void *ctx, const magma_fwd_state_part *p) {
    part_io *c = ctx;
    const uint64_t at = c->at;
    c->at += p->room;
    if (part_move(c->fd, p, at, 0) != 0) return -1;
    c->damaged = part_sum(p) != c->sums[p->i];
    return c->damaged ? -1 : 0;
}

static uint64_t disk_free(int fd) {
    struct statfs fs;
    return fstatfs(fd, &fs) == 0 ? (uint64_t)fs.f_bavail * fs.f_bsize : 0;
}

static uint64_t tail_at(const magma_states_head *h) { return MAGMA_FWD_STATE_PAGE + h->span; }

uint64_t magma_states_file_size(const magma_states_head *h) {
    return tail_at(h) + h->n_parts * sizeof(uint64_t) + h->n_pos * (uint64_t)sizeof(uint32_t);
}

// The header's CRC-32C with the checksums and ids after the parts.
static uint32_t head_crc(const magma_states_head *h, const uint64_t *sums, const uint32_t *ids) {
    uint8_t raw[HEADER_BYTES];
    magma_states_head z = *h;
    z.crc = 0;
    pack(&z, raw);
    return magma_crc32c(magma_crc32c(magma_crc32c(0, raw, sizeof raw), sums, h->n_parts * sizeof *sums), ids,
                        h->n_pos * (uint64_t)sizeof *ids);
}

int magma_states_file_write(const char *path, const magma_states_base *base, const magma_states_head *head,
                            const uint32_t *ids, magma_states_hand hand, void *src, uint64_t *sums, uint64_t *wrote,
                            char *err, size_t err_len) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s" TMP_SUFFIX, path);
    unlink(tmp);
    const int cloned = base->path && clonefile(base->path, tmp, 0) == 0;
    const int fd = open(tmp, cloned ? O_WRONLY : O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        magma_errf(err, err_len, "%s: %s", tmp, strerror(errno));
        if (cloned) unlink(tmp);
        return -1;
    }
    fcntl(fd, F_NOCACHE, 1);
    part_io c = {.fd = fd, .at = MAGMA_FWD_STATE_PAGE, .sums = sums};
    if (cloned) c.base = *base;
    magma_states_head h = *head;
    uint8_t page[MAGMA_FWD_STATE_PAGE] = {0};
    const uint64_t ns = h.n_parts * sizeof *sums, ni = h.n_pos * (uint64_t)sizeof *ids;
    errno = 0;
    int rc = hand(src, io_sum, &c);
    if (rc == 0) {
        const uint64_t avail = disk_free(fd);
        *wrote = sizeof page + c.bytes + ns + ni;
        if (avail < *wrote + DISK_MARGIN) {
            magma_errf(err, err_len, "%.2f GB free on its disk, short of the %.2f GB to write", avail / 1e9, *wrote / 1e9);
            close(fd);
            unlink(tmp);
            return MAGMA_STATES_SHORT;
        }
        h.crc = head_crc(&h, sums, ids);
        pack(&h, page);
        // The clone may be longer than the new state: the file ends with the ids.
        rc = hand(src, io_put, &c) == 0 && lseek(fd, (off_t)tail_at(&h), SEEK_SET) >= 0 && write_all(fd, sums, ns) == 0 &&
             write_all(fd, ids, ni) == 0 && ftruncate(fd, (off_t)magma_states_file_size(&h)) == 0 &&
             pwrite(fd, page, sizeof page, 0) == (ssize_t)sizeof page ? 0 : -1;
    }
    int why = errno;
    if (close(fd) != 0 && rc == 0) rc = -1, why = errno;
    if (rc == 0 && rename(tmp, path) != 0) rc = -1, why = errno;
    if (rc != 0) {
        magma_errf(err, err_len, "%s", why ? strerror(why) : "stopped");
        unlink(tmp);
    }
    return rc;
}

const char *magma_states_file_head(int fd, magma_states_head *h) {
    uint8_t in[HEADER_BYTES];
    if (lseek(fd, 0, SEEK_SET) != 0 || read_all(fd, in, sizeof in) != 0 || memcmp(in, MAGIC, 8) != 0) return "no state header";
    memcpy(&h->version, in + 8, 4);
    memcpy(&h->flags, in + 12, 4);
    memcpy(&h->key, in + 16, 8);
    memcpy(&h->kv_f16, in + 24, 4);
    memcpy(&h->n_pos, in + 28, 4);
    memcpy(&h->mtp_done, in + 32, 4);
    memcpy(&h->crc, in + 36, 4);
    memcpy(&h->span, in + 40, 8);
    memcpy(&h->n_parts, in + 48, 4);
    return NULL;
}

const char *magma_states_file_tail(int fd, const magma_states_head *h, uint64_t **sums, uint32_t **ids, int *damaged) {
    struct stat st;
    const uint64_t ns = h->n_parts * sizeof **sums, ni = h->n_pos * (uint64_t)sizeof **ids;
    *sums = NULL, *ids = NULL, *damaged = 1;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size != magma_states_file_size(h)) return "a size other than its header's";
    *sums = malloc(ns);
    *ids = malloc(ni);
    const char *why = NULL;
    if (!*sums || !*ids) {
        why = "out of memory", *damaged = 0;
    } else if (lseek(fd, (off_t)tail_at(h), SEEK_SET) < 0 || read_all(fd, *sums, ns) != 0 || read_all(fd, *ids, ni) != 0) {
        why = "its head unreadable", *damaged = 0;
    } else if (head_crc(h, *sums, *ids) != h->crc) {
        why = "its head's checksum does not match";
    } else {
        *damaged = 0;
        return NULL;
    }
    free(*sums);
    free(*ids);
    *sums = NULL, *ids = NULL;
    return why;
}

const char *magma_states_file_parts(int fd, const uint64_t *sums, magma_states_hand hand, void *src) {
    part_io c = {.fd = fd, .at = MAGMA_FWD_STATE_PAGE, .sums = (uint64_t *)sums};  // io_get only reads them
    if (hand(src, io_get, &c) == 0) return NULL;
    return c.damaged ? "a part's checksum does not match" : "shorter than its header says";
}

// ---------------------------------------------------------------- the directory

// Drops entry i from the index, and with unlink_file its file.
static void drop(magma_states *s, int i, int unlink_file) {
    if (unlink_file) {
        char path[PATH_MAX];
        path_of(s, s->e[i].name, "", path);
        if (unlink(path) != 0 && errno != ENOENT) fprintf(stderr, "states: cannot remove %s: %s\n", path, strerror(errno));
    }
    free(s->e[i].ids);
    free(s->e[i].sums);
    s->e[i] = s->e[--s->n];
}

static uint64_t held(const magma_states *s) {
    uint64_t b = 0;
    for (int i = 0; i < s->n; i++) b += s->e[i].going ? 0 : s->e[i].bytes;
    return b;
}

static int is_conv(const entry *e) { return !e->system && !e->foreign && !e->going; }

static uint32_t convs(const magma_states *s) {
    uint32_t c = 0;
    for (int i = 0; i < s->n; i++) c += is_conv(&s->e[i]);
    return c;
}

// The least recently used entry, among this server's conversations with convs_only; -1 for none.
static int lru(const magma_states *s, int convs_only) {
    int best = -1;
    for (int i = 0; i < s->n; i++)
        if (!s->e[i].going && (!convs_only || is_conv(&s->e[i])) && (best < 0 || s->e[i].used < s->e[best].used)) best = i;
    return best;
}

// Removes the least recently used states until `bytes` more and, with conv, one more conversation
// fit the caps.
static void make_room(magma_states *s, uint64_t bytes, int conv) {
    for (;;) {
        const int over_convs = conv && convs(s) + 1 > s->max_convs, over_bytes = held(s) + bytes > s->max_bytes;
        if (!over_convs && !over_bytes) return;
        const int i = lru(s, over_convs && !over_bytes);
        if (i < 0) return;
        fprintf(stderr, "states: removed %s, the least recently used (%s)\n", s->e[i].name,
                over_convs ? "conversations at their cap" : "space at its cap");
        drop(s, i, 1);
    }
}

static int add(magma_states *s, const entry *e) {
    if (s->n == s->cap) {
        const int cap = s->cap ? 2 * s->cap : 8;
        entry *more = realloc(s->e, (size_t)cap * sizeof *more);
        if (!more) return -1;
        s->e = more;
        s->cap = cap;
    }
    s->e[s->n++] = *e;
    return 0;
}

// The kind a file's name gives for this model and format: 0 a conversation's, 1 a system
// message's, -1 not a state of this server's (another model or format, a temporary file).
static int name_kind(const magma_states *s, const char *name) {
    const size_t np = strlen(s->prefix);
    if (strncmp(name, s->prefix, np) != 0) return -1;
    const char *rest = name + np;
    int system;
    if (strncmp(rest, "conv-", 5) == 0) system = 0, rest += 5;
    else if (strncmp(rest, "sys-", 4) == 0) system = 1, rest += 4;
    else return -1;
    for (int k = 0; k < HASH_HEX; k++)
        if (!((rest[k] >= '0' && rest[k] <= '9') || (rest[k] >= 'a' && rest[k] <= 'f'))) return -1;
    return strcmp(rest + HASH_HEX, SUFFIX) == 0 ? system : -1;
}

// Reads a state file into the index: this server's (kind 0 a conversation's, 1 a system
// message's) with its header and head, or reported in one line why not; another's (kind -1) by
// its size and time alone.
static void scan(magma_states *s, const magma_fwd *f, const char *name, int kind) {
    char path[PATH_MAX];
    path_of(s, name, "", path);
    const int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        fprintf(stderr, "states: %s refused: %s\n", name, fd < 0 ? strerror(errno) : "not a regular file");
        if (fd >= 0) close(fd);
        return;
    }
    magma_states_head h;
    entry e = {.system = kind == 1, .foreign = kind < 0};
    const char *why = NULL;
    int remove = 0;
    if (e.foreign) {
    } else if ((why = magma_states_file_head(fd, &h)) != NULL) {
    } else if ((why = foreign(s, &h, e.system)) != NULL) {
        fprintf(stderr, "states: %s is %s, held as another server's\n", name, why);
        why = NULL, e.foreign = 1;
    } else if (!consistent(s, f, &h)) {
        why = "a header that does not add up", remove = 1;
    } else {
        why = magma_states_file_tail(fd, &h, &e.sums, &e.ids, &remove);
    }
    close(fd);
    if (why) {
        fprintf(stderr, "states: %s refused: %s%s\n", name, why, remove ? "; removed" : "; left on disk");
        if (remove && unlink(path) != 0) fprintf(stderr, "states: cannot remove %s: %s\n", path, strerror(errno));
        return;
    }
    snprintf(e.name, sizeof e.name, "%s", name);
    if (!e.foreign) e.n_pos = h.n_pos, e.n_parts = h.n_parts;
    e.bytes = (uint64_t)st.st_size;
    e.used = (double)st.st_mtimespec.tv_sec + st.st_mtimespec.tv_nsec * 1e-9;
    if (add(s, &e) != 0) {
        free(e.ids);
        free(e.sums);
        fprintf(stderr, "states: %s refused: out of memory\n", name);
    }
}

void magma_states_close(magma_states *s) {
    if (!s) return;
    for (int i = 0; i < s->n; i++) {
        free(s->e[i].ids);
        free(s->e[i].sums);
    }
    free(s->e);
    free(s->dir);
    free(s);
}

magma_states *magma_states_open(const magma_states_opt *o, const magma_fwd *f, char *err, size_t err_len) {
    if (!o->dir || !*o->dir || o->max_convs == 0 || o->max_bytes == 0) {
        magma_errf(err, err_len, "states: a directory, at least one conversation and some space are needed");
        return NULL;
    }
    struct stat st;
    if (stat(o->dir, &st) != 0) {
        if (errno != ENOENT || mkdir(o->dir, 0700) != 0) {
            magma_errf(err, err_len, "states: %s: %s", o->dir, strerror(errno));
            return NULL;
        }
    } else if (!S_ISDIR(st.st_mode)) {
        magma_errf(err, err_len, "states: %s is not a directory", o->dir);
        return NULL;
    }
    magma_states *s = calloc(1, sizeof *s);
    if (!s || !(s->dir = strdup(o->dir))) {
        free(s);
        magma_errf(err, err_len, "states: out of memory");
        return NULL;
    }
    s->max_convs = o->max_convs;
    s->max_bytes = o->max_bytes;
    s->key = magma_fwd_states_key(f);
    magma_fwd_state_format(f, &s->kv_f16, &s->v4, &s->mtp);
    snprintf(s->prefix, sizeof s->prefix, "%016llx-%s%s-", (unsigned long long)s->key,
             s->v4 ? "q8v4" : s->kv_f16 ? "q8" : "f16",
             s->mtp ? "-mtp" : "");
    DIR *d = opendir(s->dir);
    if (!d) {
        magma_errf(err, err_len, "states: %s: %s", s->dir, strerror(errno));
        magma_states_close(s);
        return NULL;
    }
    const size_t np = strlen(s->prefix), ns = strlen(SUFFIX TMP_SUFFIX), nf = strlen(SUFFIX);
    for (struct dirent *de; (de = readdir(d)) != NULL;) {
        const size_t n = strlen(de->d_name);
        if (n > nf && strcmp(de->d_name + n - nf, SUFFIX) == 0) {
            scan(s, f, de->d_name, name_kind(s, de->d_name));
        } else if (n > np + ns && strncmp(de->d_name, s->prefix, np) == 0 && strcmp(de->d_name + n - ns, SUFFIX TMP_SUFFIX) == 0) {
            char path[PATH_MAX];  // a write of this server's that a stop cut short
            path_of(s, de->d_name, "", path);
            fprintf(stderr, "states: removed %s, an unfinished write\n", de->d_name);
            unlink(path);
        }
    }
    const uint64_t have = held(s), avail = disk_free(dirfd(d));
    closedir(d);
    if (s->max_bytes > avail + have) {
        magma_errf(err, err_len, "states: a cap of %.2f GB does not fit: %.2f GB free on %s and %.2f GB of states held",
                   s->max_bytes / 1e9, avail / 1e9, s->dir, have / 1e9);
        magma_states_close(s);
        return NULL;
    }
    make_room(s, 0, 0);
    while (convs(s) > s->max_convs) {
        const int i = lru(s, 1);
        fprintf(stderr, "states: removed %s, the least recently used (conversations at their cap)\n", s->e[i].name);
        drop(s, i, 1);
    }
    int sys = 0, other = 0;
    for (int i = 0; i < s->n; i++) sys += s->e[i].system && !s->e[i].foreign, other += s->e[i].foreign;
    fprintf(stderr, "states: %s, files %s*; %u conversations, %d system messages' states and %d of other servers in "
            "%.2f GB; caps %u conversations, %.2f GB\n", s->dir, s->prefix, convs(s), sys, other, held(s) / 1e9,
            s->max_convs, s->max_bytes / 1e9);
    return s;
}

uint32_t magma_states_match(const magma_states *s, const uint32_t *ids, size_t n, int *entry) {
    uint32_t best = 0;
    *entry = -1;
    for (int i = 0; i < s->n; i++) {
        const uint32_t k = s->e[i].n_pos;  // 0 for another server's
        if (k >= n || k <= best || memcmp(s->e[i].ids, ids, (size_t)k * sizeof *ids) != 0) continue;
        best = k;
        *entry = i;
    }
    return best;
}

int magma_states_has(const magma_states *s, const uint32_t *ids, uint32_t n) {
    for (int i = 0; i < s->n; i++)
        if (!s->e[i].foreign && s->e[i].n_pos == n && memcmp(s->e[i].ids, ids, (size_t)n * sizeof *ids) == 0) return 1;
    return 0;
}

// The forward's parts as a file's: a checkpoint's to write, a state's to read.
typedef struct {
    magma_fwd *f;
    magma_fwd_state_pos p;
    char err[256];
} read_src;

static int hand_read(void *src, magma_fwd_state_io io, void *ctx) {
    read_src *r = src;
    return magma_fwd_state_read(r->f, &r->p, io, ctx, r->err, sizeof r->err);
}

typedef struct {
    const magma_fwd *f;
    const magma_fwd_checkpoint *c;
    char err[256];
} write_src;

static int hand_write(void *src, magma_fwd_state_io io, void *ctx) {
    write_src *w = src;
    return magma_fwd_state_write(w->f, w->c, io, ctx, w->err, sizeof w->err);
}

int magma_states_load(magma_states *s, int i, magma_fwd *f, char *err, size_t err_len) {
    entry *e = &s->e[i];
    char path[PATH_MAX], why[256] = "";
    path_of(s, e->name, "", path);
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        magma_errf(err, err_len, "%s: %s; dropped", e->name, strerror(errno));
        drop(s, i, 0);
        return -1;
    }
    fcntl(fd, F_NOCACHE, 1);  // read once: kept out of the file cache, which competes with the experts'
    magma_states_head h;
    uint32_t *ids = NULL;
    uint64_t *sums = NULL;
    int damaged = 1;
    const char *no = magma_states_file_head(fd, &h);
    if (no || foreign(s, &h, e->system) || h.n_pos != e->n_pos || !consistent(s, f, &h)) {
        snprintf(why, sizeof why, "its header changed since the server read it");
    } else if ((no = magma_states_file_tail(fd, &h, &sums, &ids, &damaged)) != NULL) {
        snprintf(why, sizeof why, "%s", no);
    } else if (memcmp(ids, e->ids, (size_t)h.n_pos * sizeof *ids) != 0) {
        snprintf(why, sizeof why, "its head changed since the server read it"), damaged = 1;
    } else {
        read_src src = {.f = f, .p = pos_of(&h)};
        damaged = 0;
        if ((no = magma_states_file_parts(fd, sums, hand_read, &src)) != NULL) {
            snprintf(why, sizeof why, "%s", strcmp(src.err, "stopped") == 0 ? no : src.err);
            damaged = 1;
        }
    }
    free(ids);
    free(sums);
    if (!why[0]) {
        e->used = wall_s();
        futimes(fd, NULL);  // the recency order survives a restart
        close(fd);
        return 0;
    }
    close(fd);
    magma_fwd_reset(f);
    magma_errf(err, err_len, "%s refused: %s%s", e->name, why, damaged ? "; removed" : "");
    if (damaged) drop(s, i, 1);
    return -1;
}

// The entry whose head has the longest common beginning with ids, of at least one part of rows: the
// file a new state starts from. -1 for none.
static int nearest(const magma_states *s, const uint32_t *ids, uint32_t n) {
    uint32_t best = MAGMA_FWD_STATE_ROWS - 1;
    int at = -1;
    for (int i = 0; i < s->n; i++) {
        const uint32_t most = s->e[i].n_pos < n ? s->e[i].n_pos : n;  // 0 for another server's
        uint32_t k = 0;
        while (k < most && s->e[i].ids[k] == ids[k]) k++;
        if (k > best) best = k, at = i;
    }
    return at;
}

// Removes the states the one written continues; with `to` NULL they stay.
static void settle(magma_states *s, const char *to) {
    for (int i = s->n - 1; i >= 0; i--) {
        entry *o = &s->e[i];
        if (!o->going) continue;
        o->going = 0;
        if (!to) continue;
        const int same = strcmp(o->name, to) == 0;  // its file is the new one
        if (!same) fprintf(stderr, "states: removed %s, which %s continues\n", o->name, to);
        drop(s, i, !same);
    }
}

int magma_states_save(magma_states *s, const magma_fwd *f, const magma_fwd_checkpoint *c, const uint32_t *ids,
                      int system, uint64_t *size, uint64_t *wrote, char *err, size_t err_len) {
    magma_fwd_state_pos p;
    if (magma_fwd_state_of(f, c, &p, err, err_len) != 0) return -1;
    const uint64_t head = (uint64_t)p.n_pos * sizeof *ids;
    const magma_states_head h = {.version = MAGMA_FWD_STATE_VERSION,
                                 .flags = (system ? F_SYSTEM : 0) | (s->mtp ? F_MTP : 0) | (p.mtp_has_h ? F_MTP_H : 0) |
                                          (s->v4 ? F_KV_V4 : 0),
                                 .key = s->key,
                                 .kv_f16 = s->kv_f16,
                                 .n_pos = p.n_pos,
                                 .mtp_done = p.mtp_done,
                                 .n_parts = magma_fwd_state_parts(&p),
                                 .span = magma_fwd_state_bytes(f, &p)};
    *size = magma_states_file_size(&h);
    if (*size > s->max_bytes) {
        magma_errf(err, err_len, "a state of %.2f GB is more than the %.2f GB allowed", *size / 1e9, s->max_bytes / 1e9);
        return -1;
    }
    entry e = {.n_pos = p.n_pos, .n_parts = h.n_parts, .bytes = *size, .system = system};
    snprintf(e.name, sizeof e.name, "%s%s%016llx%s", s->prefix, system ? "sys-" : "conv-",
             (unsigned long long)magma_fnv64(ids, (size_t)head), SUFFIX);
    // The same head held already is replaced; a conversation's earlier states, which this one
    // continues, go once it is written.
    for (int i = 0; i < s->n; i++) {
        entry *o = &s->e[i];
        o->going = strcmp(o->name, e.name) == 0 ||
                   (!system && is_conv(o) && o->n_pos <= p.n_pos && memcmp(o->ids, ids, (size_t)o->n_pos * sizeof *ids) == 0);
    }
    make_room(s, *size, !system);
    e.ids = malloc((size_t)head);
    e.sums = malloc(h.n_parts * sizeof *e.sums);
    int rc = -1;
    if (!e.ids || !e.sums) {
        magma_errf(err, err_len, "out of memory");
    } else {
        memcpy(e.ids, ids, (size_t)head);
        char path[PATH_MAX], from[PATH_MAX], why[512];
        path_of(s, e.name, "", path);
        const int near = nearest(s, ids, p.n_pos);
        magma_states_base base = {0};
        if (near >= 0) {
            path_of(s, s->e[near].name, "", from);
            base = (magma_states_base){.path = from, .sums = s->e[near].sums, .n_parts = s->e[near].n_parts};
        }
        write_src src = {.f = f, .c = c};
        rc = magma_states_file_write(path, &base, &h, e.ids, hand_write, &src, e.sums, wrote, why, sizeof why);
        if (rc == MAGMA_STATES_SHORT) {  // with the space of the states this one continues, whole
            settle(s, e.name);
            base = (magma_states_base){0};
            rc = magma_states_file_write(path, &base, &h, e.ids, hand_write, &src, e.sums, wrote, why, sizeof why);
        }
        if (rc != 0) magma_errf(err, err_len, "%s: %s", e.name, src.err[0] && strcmp(src.err, "stopped") != 0 ? src.err : why);
    }
    settle(s, rc == 0 ? e.name : NULL);
    e.used = wall_s();
    if (rc == 0 && add(s, &e) != 0) {  // on disk but not in the index: a restart finds it
        magma_errf(err, err_len, "out of memory");
        rc = -1;
    }
    if (rc != 0) {
        free(e.ids);
        free(e.sums);
        return -1;
    }
    return 0;
}

// ---------------------------------------------------------------- the use profile

#define USES_MAGIC "MAGMAUSE"
#define USES_SUFFIX ".uses"

static void uses_path(const char *dir, uint64_t key, const char *suffix, char out[PATH_MAX]) {
    snprintf(out, PATH_MAX, "%s/%016llx" USES_SUFFIX "%s", dir, (unsigned long long)key, suffix);
}

static void uses_pack(uint8_t out[MAGMA_STATES_USES_HEADER], uint32_t version, uint32_t n_layer, uint32_t n_expert,
                      uint32_t crc, uint64_t key) {
    memcpy(out, USES_MAGIC, 8);
    memcpy(out + 8, &version, 4);
    memcpy(out + 12, &n_layer, 4);
    memcpy(out + 16, &n_expert, 4);
    memcpy(out + 20, &crc, 4);
    memcpy(out + 24, &key, 8);
}

int magma_states_uses_read(const char *dir, uint64_t model_key, uint32_t n_layer, uint32_t n_expert, uint32_t *uses,
                           char *err, size_t err_len) {
    char path[PATH_MAX];
    uses_path(dir, model_key, "", path);
    const char *name = strrchr(path, '/') + 1;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return 0;
        magma_errf(err, err_len, "states: %s: %s", name, strerror(errno));
        return -1;
    }
    const uint64_t counts = (uint64_t)n_layer * n_expert * sizeof *uses;
    uint8_t raw[MAGMA_STATES_USES_HEADER];
    uint32_t version = 0, layers = 0, experts = 0, crc = 0;
    uint64_t key = 0;
    struct stat st;
    int rc = -1;
    if (fstat(fd, &st) != 0 || read_all(fd, raw, sizeof raw) != 0) {
        magma_errf(err, err_len, "states: %s: unreadable or shorter than its header", name);
    } else if (memcmp(raw, USES_MAGIC, 8) != 0) {
        magma_errf(err, err_len, "states: %s: not a use profile", name);
    } else if (memcpy(&version, raw + 8, 4), memcpy(&layers, raw + 12, 4), memcpy(&experts, raw + 16, 4),
               memcpy(&crc, raw + 20, 4), memcpy(&key, raw + 24, 8), version != MAGMA_STATES_USES_VERSION) {
        magma_errf(err, err_len, "states: %s: a use profile of version %u, not %u", name, version,
                   MAGMA_STATES_USES_VERSION);
    } else if (key != model_key) {
        magma_errf(err, err_len, "states: %s: another model's use profile (key %016llx)", name,
                   (unsigned long long)key);
    } else if (layers != n_layer || experts != n_expert) {
        magma_errf(err, err_len, "states: %s: a use profile of %u layers and %u experts, not %u and %u", name, layers,
                   experts, n_layer, n_expert);
    } else if ((uint64_t)st.st_size != MAGMA_STATES_USES_HEADER + counts || read_all(fd, uses, counts) != 0) {
        magma_errf(err, err_len, "states: %s: damaged, %lld bytes for %llu", name, (long long)st.st_size,
                   (unsigned long long)(MAGMA_STATES_USES_HEADER + counts));
    } else {
        uses_pack(raw, version, layers, experts, 0, key);
        if (magma_crc32c(magma_crc32c(0, raw, sizeof raw), uses, counts) != crc)
            magma_errf(err, err_len, "states: %s: damaged, its CRC does not match", name);
        else
            rc = 1;
    }
    close(fd);
    if (rc < 0) memset(uses, 0, (size_t)counts);
    return rc;
}

int magma_states_uses_write(const char *dir, uint64_t model_key, uint32_t n_layer, uint32_t n_expert,
                            const uint32_t *uses, char *err, size_t err_len) {
    char path[PATH_MAX], tmp[PATH_MAX];
    uses_path(dir, model_key, "", path);
    uses_path(dir, model_key, TMP_SUFFIX, tmp);
    const uint64_t counts = (uint64_t)n_layer * n_expert * sizeof *uses;
    uint8_t raw[MAGMA_STATES_USES_HEADER];
    uses_pack(raw, MAGMA_STATES_USES_VERSION, n_layer, n_expert, 0, model_key);
    const uint32_t crc = magma_crc32c(magma_crc32c(0, raw, sizeof raw), uses, counts);
    uses_pack(raw, MAGMA_STATES_USES_VERSION, n_layer, n_expert, crc, model_key);
    const int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        magma_errf(err, err_len, "states: %s: %s", strrchr(tmp, '/') + 1, strerror(errno));
        return -1;
    }
    int rc = write_all(fd, raw, sizeof raw) == 0 && write_all(fd, uses, counts) == 0 ? 0 : -1;
    int saved_errno = errno;
    if (close(fd) != 0 && rc == 0) rc = -1, saved_errno = errno;
    if (rc == 0 && rename(tmp, path) != 0) rc = -1, saved_errno = errno;
    if (rc != 0) {
        magma_errf(err, err_len, "states: %s: %s", strrchr(path, '/') + 1, strerror(saved_errno));
        unlink(tmp);
    }
    return rc;
}
