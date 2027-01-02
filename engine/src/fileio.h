// The small files magma keeps (the hardware profile, the map of models, a settings file) read whole
// and replaced whole.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// The file's bytes, allocated and with a 0 after them, their count in *len; NULL with the reason in
// err, a file larger than max bytes included.
char *magma_file_read(const char *path, size_t max, size_t *len, char *err, size_t err_len);

// The size of the regular file at path, links followed; 0 when there is none.
uint64_t magma_file_size(const char *path);

// Whether magma_file_replace could write path now: 0, or -1 with the reason in err. For a command
// that measures for minutes before it writes.
int magma_file_writable(const char *path, char *err, size_t err_len);

// Writes the file through a temporary one beside it, synced and renamed over it: a kill or a failure
// before the rename leaves the old file as it was. The mode stays the old file's. A path that is not
// a regular file (a link, a directory) is refused. 0, or -1 with the reason in err.
int magma_file_replace(const char *path, const void *data, size_t len, char *err, size_t err_len);

// A large file written in one pass: <out>.part, begun anew (its name goes to part, PATH_MAX bytes),
// becomes out only when whole and synced, so a file named out is never a cut one. An existing out is
// refused, before the first byte and again at the rename, and so is a <out>.part that is a file open as
// src or src2, those out is made from (-1: none): beginning it anew would cut the source. NULL, or -1,
// with the reason in err.
FILE *magma_part_open(const char *out, int src, int src2, char *part, char *err, size_t err_len);
// Closes f in either case; on a failure the part is removed.
int magma_part_keep(FILE *f, const char *part, const char *out, char *err, size_t err_len);
void magma_part_drop(FILE *f, const char *part);

// The size of each request of magma_read_all; the hardware profile measures reads of this size to
// choose how many threads fill a cache holding every expert.
#define MAGMA_FILL_CHUNK ((uint64_t)8 << 20)
// The len bytes of fd from off into dst, whole. 0, or the errno of the failed read (EIO when the file
// ends before them).
int magma_read_all(int fd, void *dst, uint64_t len, uint64_t off);
