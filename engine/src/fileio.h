// The small files magma keeps (the hardware profile, the map of models, a settings file) read whole
// and replaced whole.
#pragma once
#include <stddef.h>

// The file's bytes, allocated and with a 0 after them, their count in *len; NULL with the reason in
// err, a file larger than max bytes included.
char *magma_file_read(const char *path, size_t max, size_t *len, char *err, size_t err_len);

// Whether magma_file_replace could write path now: 0, or -1 with the reason in err. For a command
// that measures for minutes before it writes.
int magma_file_writable(const char *path, char *err, size_t err_len);

// Writes the file through a temporary one beside it, synced and renamed over it: a kill or a failure
// before the rename leaves the old file as it was. The mode stays the old file's. A path that is not
// a regular file (a link, a directory) is refused. 0, or -1 with the reason in err.
int magma_file_replace(const char *path, const void *data, size_t len, char *err, size_t err_len);
