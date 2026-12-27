// A copy of a GGUF file with general.alignment 4096: every tensor then starts on the 4 KiB grid, and so
// does every expert slice whose size is a multiple of 4 KiB, which the engine's uncached reads take
// straight into their slots, with no bounce copy nor edge blocks. The metadata and the tensors' bytes are
// the original's; only the offsets, the padding and the one key change.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define MAGMA_REALIGN_GRID 4096ull
#define MAGMA_MIX_KEY "magma.mix"  // a u32 entry, 1, in the metadata of a file magma_mix wrote

// Writes the copy as <out>.part, reads it back against the original (magma_realign_check) and only then
// names it out, so out is never cut nor unchecked; an existing out is refused, and so is a disk without
// the room. Reads and writes are uncached: 25 GB do not pass through the file cache. show gets one line.
// 0, or -1 with the reason in err.
int magma_realign(const char *in, const char *out, FILE *show, char *err, size_t err_len);

// Whether copy is in realigned: every metadata value's bytes equal but the alignment's, every tensor's
// name, type, shape and bytes equal, every offset on the grid. slices and on_grid, each if not NULL, get
// the expert slices and those of them that start and end on the grid. 0, or -1 with the first difference
// in err.
int magma_realign_check(const char *in, const char *copy, uint64_t *slices, uint64_t *on_grid, char *err,
                        size_t err_len);

// The same copy with the routed experts of some blocks taken from donor, another quantization of the same
// model, a GGUF or a folder with EXL3's safetensors files (exl3.h: the scales become tensors of their own,
// after all the others): layers names the blocks, numbers and ranges as "0-9,11". Metadata, router and every
// other tensor stay in's, and MAGMA_MIX_KEY is added at the metadata's end if in has it not. A GGUF's experts
// over an EXL3 block of in's leave that block's scales out. Refused when the architectures differ, or a
// block's experts are missing from one of the files, of another shape, of a type magma does not run as
// experts, EXL3's in a donor GGUF, or EXL3's in both; that donor is the same model is the caller's to know.
int magma_mix(const char *in, const char *donor, const char *layers, const char *out, FILE *show, char *err,
              size_t err_len);

// magma_realign_check for a mix: the blocks in layers must hold donor's experts, all the rest in's.
int magma_mix_check(const char *in, const char *donor, const char *layers, const char *copy, uint64_t *slices,
                    uint64_t *on_grid, char *err, size_t err_len);
