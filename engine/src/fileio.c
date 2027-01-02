#include "fileio.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bytes.h"
#include "gguf.h"  // magma_errf

char *magma_file_read(const char *path, size_t max, size_t *len, char *err, size_t err_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        magma_errf(err, err_len, "%s: %s", path, strerror(errno));
        return NULL;
    }
    magma_bytes b = {0};
    char chunk[65536];
    size_t n;
    int bad = 0;
    while (!bad && b.n <= max && (n = fread(chunk, 1, sizeof chunk, f)) > 0) bad = magma_bytes_put(&b, chunk, n) != 0;
    bad = bad || ferror(f) || b.n > max;
    fclose(f);
    if (bad || magma_bytes_put(&b, "", 1) != 0) {
        free(b.p);
        magma_errf(err, err_len, "%s: cannot read it, or larger than %zu bytes", path, max);
        return NULL;
    }
    *len = b.n - 1;
    return b.p;
}

uint64_t magma_file_size(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (uint64_t)st.st_size : 0;
}

// The mode a file written at path gets: the old file's, or what fopen would give a new one. A path that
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

int magma_file_writable(const char *path, char *err, size_t err_len) {
    mode_t mode;
    char tmp[PATH_MAX];
    if (target_mode(path, &mode, err, err_len) != 0) return -1;
    const int fd = temp_beside(path, tmp, sizeof tmp, err, err_len);
    if (fd < 0) return -1;
    close(fd);
    unlink(tmp);
    return 0;
}

int magma_file_replace(const char *path, const void *data, size_t len, char *err, size_t err_len) {
    mode_t mode;
    char tmp[PATH_MAX];
    if (target_mode(path, &mode, err, err_len) != 0) return -1;
    const int fd = temp_beside(path, tmp, sizeof tmp, err, err_len);
    if (fd < 0) return -1;
    int failed = 0;
    for (size_t at = 0; at < len && !failed;) {
        const ssize_t n = write(fd, (const char *)data + at, len - at);
        if (n > 0) at += (size_t)n;
        else failed = n == 0 || errno != EINTR;
    }
    failed = failed || fchmod(fd, mode) != 0 || fsync(fd) != 0;
    int e = errno;
    if (close(fd) != 0 && !failed) {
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

static int refuse_existing(const char *out, char *err, size_t err_len) {
    struct stat st;
    if (lstat(out, &st) != 0 && errno == ENOENT) return 0;
    magma_errf(err, err_len, "%s is there already; it is not written over", out);
    return -1;
}

// Whether the file open as fd is the one path names.
static int is_file(int fd, const char *path) {
    struct stat a, b;
    return fd >= 0 && fstat(fd, &a) == 0 && lstat(path, &b) == 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

FILE *magma_part_open(const char *out, int src, int src2, char *part, char *err, size_t err_len) {
    if (refuse_existing(out, err, err_len) != 0) return NULL;
    if (snprintf(part, PATH_MAX, "%s.part", out) >= PATH_MAX) {
        magma_errf(err, err_len, "%s: path too long", out);
        return NULL;
    }
    if (is_file(src, part) || is_file(src2, part)) {
        magma_errf(err, err_len, "%s is the file read, and the copy is written under that name first: rename it", part);
        return NULL;
    }
    // Not through a link: what it names is not magma's to cut.
    const int fd = open(part, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0644);
    FILE *f = fd < 0 ? NULL : fdopen(fd, "wb");
    if (!f) {
        magma_errf(err, err_len, "%s: %s", part, strerror(errno));
        if (fd >= 0) close(fd);
    }
    return f;
}

void magma_part_drop(FILE *f, const char *part) {
    fclose(f);
    unlink(part);
}

int magma_part_keep(FILE *f, const char *part, const char *out, char *err, size_t err_len) {
    const int written = fflush(f) == 0 && !ferror(f) && fsync(fileno(f)) == 0;
    if (written && renamex_np(part, out, RENAME_EXCL) == 0) {
        fclose(f);
        return 0;
    }
    const int e = errno;
    magma_part_drop(f, part);
    magma_errf(err, err_len, "%s: %s", written ? out : part, strerror(e));
    return -1;
}

int magma_read_all(int fd, void *dst, uint64_t len, uint64_t off) {
    for (uint64_t done = 0; done < len;) {
        const uint64_t left = len - done;
        const ssize_t got = pread(fd, (uint8_t *)dst + done, (size_t)(left < MAGMA_FILL_CHUNK ? left : MAGMA_FILL_CHUNK),
                                  (off_t)(off + done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return got == 0 ? EIO : errno;
        done += (uint64_t)got;
    }
    return 0;
}
