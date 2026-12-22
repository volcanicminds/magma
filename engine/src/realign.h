// A copy of a GGUF file with general.alignment 4096: every tensor then starts on the 4 KiB grid, and so
// does every expert slice whose size is a multiple of 4 KiB, which the engine's uncached reads take
// straight into their slots, with no bounce copy nor edge blocks. The metadata and the tensors' bytes are
// the original's; only the offsets, the padding and the one key change.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define MAGMA_REALIGN_GRID 4096ull

// Writes the copy as <out>.part, reads it back against the original (magma_realign_check) and only then
// names it out, so out is never cut nor unchecked; an existing out is refused, and so is a disk without
// the room. Reads and writes are uncached: 25 GB do not pass through the file cache. show gets one line.
// 0, or -1 with the reason in err.
int magma_realign(const char *in, const char *out, FILE *show, char *err, size_t err_len);

// Whether copy is in realigned: every metadata value's bytes equal but the alignment's, every tensor's
// name, type, shape and bytes equal, every offset on the grid. With slices and on_grid, the expert slices
// and those of them that start and end on the grid. 0, or -1 with the first difference in err.
int magma_realign_check(const char *in, const char *copy, uint64_t *slices, uint64_t *on_grid, char *err,
                        size_t err_len);
