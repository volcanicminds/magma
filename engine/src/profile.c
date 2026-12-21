#include "profile.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gguf.h"

enum { K_RAM, K_BUFFER, K_WORKING_SET, K_PAUSE, N_SCALAR };
static const char *const scalar_key[N_SCALAR] = {"ram_bytes", "gpu_max_buffer_bytes", "gpu_working_set_bytes",
                                                 "pause_us"};
static const char *const read_key[2] = {"read", "fill"};  // indexed by magma_profile_read.fresh

// A whole decimal token above 0: 1, or 0 when tok is not one.
static int parse_u64(const char *tok, uint64_t *out) {
    char *end;
    errno = 0;
    const unsigned long long v = strtoull(tok, &end, 10);
    if (errno || *end || end == tok || tok[0] == '-' || v == 0) return 0;
    *out = v;
    return 1;
}

// A finite number below a million and above 0, or at 0 too when zero_ok: 1, or 0.
static int parse_num(const char *tok, int zero_ok, double *out) {
    char *end;
    errno = 0;
    const double v = strtod(tok, &end);
    if (errno || *end || end == tok || !isfinite(v) || v < 0 || (v == 0 && !zero_ok) || v >= 1e6) return 0;
    *out = v;
    return 1;
}

static int parse_pos(const char *tok, double *out) { return parse_num(tok, 0, out); }

int magma_profile_parse(magma_profile *p, const char *text, char *err, size_t err_len) {
    memset(p, 0, sizeof *p);
    char *copy = strdup(text);
    if (!copy) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    int seen[N_SCALAR] = {0}, rc = -1, line_no = 0;
    char *save_line = NULL;
    for (char *line = strtok_r(copy, "\n", &save_line); line; line = strtok_r(NULL, "\n", &save_line)) {
        line_no++;
        char *hash = strchr(line, '#');
        if (hash) *hash = '\0';
        char *tok[5], *save_tok = NULL;
        int n = 0;
        for (char *t = strtok_r(line, " \t\r", &save_tok); t; t = strtok_r(NULL, " \t\r", &save_tok)) {
            if (n == 5) goto bad_line;
            tok[n++] = t;
        }
        if (n == 0) continue;
        const int fresh = strcmp(tok[0], read_key[1]) == 0;
        if (fresh || strcmp(tok[0], read_key[0]) == 0) {
            if (n != 4 || p->n_read == MAGMA_PROFILE_MAX_READS) goto bad_line;
            magma_profile_read *r = &p->read[p->n_read];
            uint64_t threads;
            if (!parse_u64(tok[1], &r->block) || !parse_u64(tok[2], &threads) || threads > MAGMA_PROFILE_MAX_THREADS ||
                !parse_pos(tok[3], &r->gbps))
                goto bad_line;
            r->threads = (uint32_t)threads;
            r->fresh = fresh;
            for (uint32_t i = 0; i < p->n_read; i++)
                if (p->read[i].block == r->block && p->read[i].threads == r->threads && p->read[i].fresh == fresh)
                    goto bad_line;
            p->n_read++;
            continue;
        }
        if (strcmp(tok[0], "cache") == 0) {
            uint64_t rec, min, overhead = 0;  // a GPU overhead of 0 is a measurement too
            if (n != 5 || !parse_u64(tok[2], &rec) || !parse_u64(tok[3], &min) ||
                (strcmp(tok[4], "0") != 0 && !parse_u64(tok[4], &overhead)) || magma_profile_find_cache(p, tok[1]) ||
                magma_profile_set_cache(p, tok[1], rec, min, overhead, NULL, 0) != 0)
                goto bad_line;
            continue;
        }
        if (strcmp(tok[0], "wait") == 0) {
            if (n != 3 || p->n_wait == MAGMA_PROFILE_MAX_WAITS) goto bad_line;
            magma_profile_wait *w = &p->wait[p->n_wait];
            if (!parse_num(tok[1], 1, &w->idle_ms) || !parse_pos(tok[2], &w->ms)) goto bad_line;
            for (uint32_t i = 0; i < p->n_wait; i++)
                if (p->wait[i].idle_ms == w->idle_ms) goto bad_line;
            p->n_wait++;
            continue;
        }
        int k = 0;
        while (k < N_SCALAR && strcmp(tok[0], scalar_key[k]) != 0) k++;
        if (k == N_SCALAR || n != 2 || seen[k]) goto bad_line;
        seen[k] = 1;
        int ok;
        switch (k) {
            case K_RAM: ok = parse_u64(tok[1], &p->ram_bytes); break;
            case K_BUFFER: ok = parse_u64(tok[1], &p->gpu_max_buffer_bytes); break;
            case K_WORKING_SET: ok = parse_u64(tok[1], &p->gpu_working_set_bytes); break;
            case K_PAUSE: ok = parse_pos(tok[1], &p->pause_us); break;
            default: ok = 0; break;  // unreachable: k < N_SCALAR names a case above
        }
        if (!ok) goto bad_line;
        continue;
    bad_line:
        magma_errf(err, err_len,
                 "profile line %d: an unknown key, a key twice, a wrong value or a read, fill, wait or model's cache "
                 "twice",
                 line_no);
        goto out;
    }
    for (int k = 0; k < N_SCALAR; k++)
        if (!seen[k]) {
            magma_errf(err, err_len, "profile: %s is missing", scalar_key[k]);
            goto out;
        }
    if (p->n_read == 0 || p->n_wait == 0) {
        magma_errf(err, err_len, "profile: no %s lines", p->n_read == 0 ? "read" : "wait");
        goto out;
    }
    rc = 0;
out:
    free(copy);
    return rc;
}

int magma_profile_load(magma_profile *p, const char *path, char *err, size_t err_len) {
    FILE *f = fopen(path, "r");
    if (!f) {
        magma_errf(err, err_len, "no hardware profile at %s (%s); measure one with: magma profile <gguf>", path,
                 strerror(errno));
        return -1;
    }
    char text[16384];
    const size_t n = fread(text, 1, sizeof text - 1, f);
    const int too_long = n == sizeof text - 1 && fgetc(f) != EOF, read_err = ferror(f);
    fclose(f);
    if (too_long || read_err) {
        magma_errf(err, err_len, "%s: %s", path, too_long ? "longer than a profile can be" : "read failed");
        return -1;
    }
    text[n] = '\0';
    if (strlen(text) != n) {
        magma_errf(err, err_len, "%s: not a text file", path);
        return -1;
    }
    return magma_profile_parse(p, text, err, err_len);
}

// The mode a profile written at path gets: the old file's, or what fopen would give a new one. A path that
// is not a regular file (a link, a directory) is refused: renaming over it would replace the link itself.
static int target_mode(const char *path, mode_t *mode, char *err, size_t err_len) {
    struct stat st;
    if (lstat(path, &st) == 0) {
        if (!S_ISREG(st.st_mode)) {
            magma_errf(err, err_len, "%s is not a regular file; give the path of one, or of a new file", path);
            return -1;
        }
        *mode = st.st_mode & 0777;
        return 0;
    }
    if (errno != ENOENT) {
        magma_errf(err, err_len, "%s: %s", path, strerror(errno));
        return -1;
    }
    const mode_t mask = umask(0);
    umask(mask);
    *mode = 0666 & ~mask;
    return 0;
}

// A new temporary file beside path, in its directory so the rename over path stays on one file system and
// is atomic. Returns its descriptor, its name in tmp, or -1 with the reason.
static int temp_beside(const char *path, char *tmp, size_t tmp_len, char *err, size_t err_len) {
    if (snprintf(tmp, tmp_len, "%s.tmp-XXXXXX", path) >= (int)tmp_len) {
        magma_errf(err, err_len, "%s: path too long", path);
        return -1;
    }
    const int fd = mkstemp(tmp);
    if (fd < 0) magma_errf(err, err_len, "%s: cannot write a file beside it: %s", path, strerror(errno));
    return fd;
}

int magma_profile_writable(const char *path, char *err, size_t err_len) {
    mode_t mode;
    char tmp[1024];
    if (target_mode(path, &mode, err, err_len) != 0) return -1;
    const int fd = temp_beside(path, tmp, sizeof tmp, err, err_len);
    if (fd < 0) return -1;
    close(fd);
    unlink(tmp);
    return 0;
}

int magma_profile_write(const magma_profile *p, const char *path, char *err, size_t err_len) {
    mode_t mode;
    char tmp[1024];
    if (target_mode(path, &mode, err, err_len) != 0) return -1;
    const int fd = temp_beside(path, tmp, sizeof tmp, err, err_len);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "w");
    if (!f) {
        magma_errf(err, err_len, "%s: %s", path, strerror(errno));
        close(fd);
        unlink(tmp);
        return -1;
    }
    fprintf(f,
            "# Hardware profile of this Mac for the magma engine, written by magma profile.\n"
            "# The engine reads it at start. A value lowered by hand stands for a smaller Mac; one above\n"
            "# what this Mac has is refused.\n");
    fprintf(f, "%s %llu\n", scalar_key[K_RAM], (unsigned long long)p->ram_bytes);
    fprintf(f, "%s %llu\n", scalar_key[K_BUFFER], (unsigned long long)p->gpu_max_buffer_bytes);
    fprintf(f, "%s %llu\n", scalar_key[K_WORKING_SET], (unsigned long long)p->gpu_working_set_bytes);
    fprintf(f, "# wait <ms the GPU idled before the commit> <ms>: a command buffer's commit to end of wait beyond\n"
               "# its GPU time\n");
    for (uint32_t i = 0; i < p->n_wait; i++) fprintf(f, "wait %.2f %.4f\n", p->wait[i].idle_ms, p->wait[i].ms);
    fprintf(f, "# round trip of a fence pause, the CPU answering at once\n");
    fprintf(f, "%s %.2f\n", scalar_key[K_PAUSE], p->pause_us);
    fprintf(f, "# read <bytes per read> <threads> <GB/s>: uncached random reads from the SSD into one buffer\n"
               "# fill <bytes per read> <threads> <GB/s>: the expert cache's fill of every routed expert, best run\n");
    for (uint32_t i = 0; i < p->n_read; i++)
        fprintf(f, "%s %llu %u %.3f\n", read_key[p->read[i].fresh != 0], (unsigned long long)p->read[i].block,
                p->read[i].threads, p->read[i].gbps);
    if (p->n_cache)
        fprintf(f, "# cache <model file> <recommended bytes> <minimum bytes> <GPU overhead bytes>: the expert cache\n"
                   "# magma recommend priced, and the wired memory the engine held beyond Metal's allocation\n");
    for (uint32_t i = 0; i < p->n_cache; i++)
        fprintf(f, "cache %s %llu %llu %llu\n", p->cache[i].name, (unsigned long long)p->cache[i].recommended,
                (unsigned long long)p->cache[i].minimum, (unsigned long long)p->cache[i].gpu_overhead);
    // The old profile is replaced only by a whole new one on disk: a kill or a failure before the rename
    // leaves it as it was.
    int failed = fflush(f) != 0 || ferror(f) || fchmod(fd, mode) != 0 || fsync(fd) != 0;
    int e = errno;
    if (fclose(f) != 0 && !failed) {
        failed = 1;
        e = errno;
    }
    if (!failed && rename(tmp, path) != 0) {
        failed = 1;
        e = errno;
    }
    if (failed) {
        unlink(tmp);
        magma_errf(err, err_len, "%s: write failed (%s), the file there left as it was", path, strerror(e));
        return -1;
    }
    return 0;
}

int magma_profile_check(const magma_profile *p, uint64_t ram, uint64_t max_buffer, uint64_t working_set, char *err,
                      size_t err_len) {
    const char *what = p->ram_bytes > ram                      ? "memory"
                       : p->gpu_max_buffer_bytes > max_buffer   ? "Metal buffer limit"
                       : p->gpu_working_set_bytes > working_set ? "Metal working set"
                                                                : NULL;
    if (!what) return 0;
    // Same memory and buffer limit, a smaller working set: this Mac's iogpu.wired_limit_mb changed
    // since the profile, most often reset by a reboot.
    if (p->ram_bytes == ram && p->gpu_max_buffer_bytes <= max_buffer) {
        magma_errf(err, err_len,
                 "the profile's Metal working set of %.2f GB is above this Mac's %.2f GB: iogpu.wired_limit_mb "
                 "changed since the profile (it resets at reboot); set it back with: sudo sysctl "
                 "iogpu.wired_limit_mb=%llu, or measure again with: magma profile <gguf>",
                 p->gpu_working_set_bytes / 1e9, working_set / 1e9,
                 (unsigned long long)((p->gpu_working_set_bytes + (1u << 20) - 1) >> 20));
        return -1;
    }
    magma_errf(err, err_len,
             "the profile's %s is above this Mac's (%.3f, %.3f and %.3f GB against %.3f, %.3f and %.3f): it was "
             "measured on another Mac; measure this one with: magma profile <gguf>",
             what, p->ram_bytes / 1e9, p->gpu_max_buffer_bytes / 1e9, p->gpu_working_set_bytes / 1e9, ram / 1e9,
             max_buffer / 1e9, working_set / 1e9);
    return -1;
}

int magma_profile_threads(const magma_profile *p, uint64_t block, int fresh, uint32_t *threads, double *gbps, char *err,
                        size_t err_len) {
    fresh = fresh != 0;
    double best = 0;
    for (uint32_t i = 0; i < p->n_read; i++)
        if (p->read[i].block == block && p->read[i].fresh == fresh && p->read[i].gbps > best) best = p->read[i].gbps;
    if (best == 0) {
        magma_errf(err, err_len, "the profile has no %s lines of %llu bytes; measure again with: magma profile <gguf>",
                 read_key[fresh], (unsigned long long)block);
        return -1;
    }
    *threads = 0;
    for (uint32_t i = 0; i < p->n_read; i++) {
        const magma_profile_read *r = &p->read[i];
        if (r->block == block && r->fresh == fresh && r->gbps >= MAGMA_PROFILE_NEAR * best &&
            (*threads == 0 || r->threads < *threads)) {
            *threads = r->threads;
            *gbps = r->gbps;
        }
    }
    return 0;
}

// The file's name without its directory.
static const char *base_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

const magma_profile_cache *magma_profile_find_cache(const magma_profile *p, const char *path) {
    const char *name = base_name(path);
    for (uint32_t i = 0; i < p->n_cache; i++)
        if (strcmp(p->cache[i].name, name) == 0) return &p->cache[i];
    return NULL;
}

int magma_profile_set_cache(magma_profile *p, const char *path, uint64_t recommended, uint64_t minimum,
                          uint64_t gpu_overhead, char *err, size_t err_len) {
    const char *name = base_name(path);
    const size_t len = strlen(name);
    // A blank would split the line and '#' start a comment when the profile is read back.
    if (len == 0 || len >= MAGMA_PROFILE_NAME || strpbrk(name, " \t\r\n#")) {
        magma_errf(err, err_len, "profile: a model file named \"%s\" cannot be a cache line's name", name);
        return -1;
    }
    if (recommended == 0 || minimum == 0 || minimum > recommended) {
        magma_errf(err, err_len, "profile: a cache of %llu bytes recommended and %llu minimum",
                 (unsigned long long)recommended, (unsigned long long)minimum);
        return -1;
    }
    magma_profile_cache *c = (magma_profile_cache *)magma_profile_find_cache(p, name);
    if (!c) {
        if (p->n_cache == MAGMA_PROFILE_MAX_CACHES) {
            magma_errf(err, err_len, "profile: already %d models' caches", MAGMA_PROFILE_MAX_CACHES);
            return -1;
        }
        c = &p->cache[p->n_cache++];
        memcpy(c->name, name, len + 1);
    }
    c->recommended = recommended;
    c->minimum = minimum;
    c->gpu_overhead = gpu_overhead;
    return 0;
}

void magma_profile_print(FILE *out, const char *path, const magma_profile *p, uint64_t fill_block) {
    uint32_t threads = 0;
    double gbps = 0;
    char err[256];
    const int fill = magma_profile_threads(p, fill_block, 1, &threads, &gbps, err, sizeof err) == 0;
    fprintf(out, "profile %s: %.2f GB of memory, Metal buffers up to %.3f GB, working set %.2f GB, ", path,
            p->ram_bytes / 1e9, p->gpu_max_buffer_bytes / 1e9, p->gpu_working_set_bytes / 1e9);
    if (fill)
        fprintf(out, "fill reads of %llu MiB on %u threads at %.2f GB/s, ", (unsigned long long)(fill_block >> 20),
                threads, gbps);
    fprintf(out, "wait");
    for (uint32_t i = 0; i < p->n_wait; i++)
        fprintf(out, "%s %.3f ms after %.1f ms idle", i ? "," : "", p->wait[i].ms, p->wait[i].idle_ms);
    fprintf(out, ", pause %.1f us\n", p->pause_us);
}
