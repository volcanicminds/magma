// EXL3's experts at 2 or 3 bits with the "mcg" codebook (exllamav3), as this engine runs them, a layer's
// three matrices all at the same. A matrix is
// W = su H C H sv: C the codes' values, H the 128-point Hadamard rotation on each side, su and sv the
// scales of its inputs and outputs. The codes come in tiles of 16 inputs by 16 outputs, each a circular
// stream of 256 times its bits, read from the most significant of 32-bit words: weight t of a tile takes
// the 16 bits that end with its own two or three. In a GGUF the tiles of an expert lie by outputs, then by
// inputs (types MAGMA_T_EXL3 and MAGMA_T_EXL3_3), 262,144 or 393,216 bytes for 2,048 by 512; the scales are
// F16 tensors apart, always in memory. The
// gate and the up of all of a layer's experts have one su, so their input is rotated once.
#ifndef MAGMA_EXL3_H
#define MAGMA_EXL3_H

#include <stddef.h>
#include <stdint.h>

#define MAGMA_EXL3_BLOCK 128  // values the rotation mixes

// The bits a weight of codes of this type takes, 0 for a type that is none of them; and their type.
uint32_t magma_exl3_bits(uint32_t type);
uint32_t magma_exl3_type(uint32_t bits);

// The tensors a layer's experts are in a GGUF, the codes first in the order of MAGMA_PROJ_* and with the
// names every type of expert has.
enum {
    MAGMA_EXL3_GATE, MAGMA_EXL3_UP, MAGMA_EXL3_DOWN,
    MAGMA_EXL3_SU,       // [n_embd], the input of gate and up
    MAGMA_EXL3_SV_GATE,  // [n_ff, n_expert]
    MAGMA_EXL3_SV_UP,    // [n_ff, n_expert]
    MAGMA_EXL3_SU_DOWN,  // [n_ff, n_expert]
    MAGMA_EXL3_SV_DOWN,  // [n_embd, n_expert]
    MAGMA_EXL3_N
};
extern const char *const magma_exl3_suffix[MAGMA_EXL3_N];  // after "blk.N."
// The tensors of the n experts a layer at 2 bits keeps at 3 as well (b3.h), best first.
enum {
    MAGMA_B3_IDS,     // I32 [2, n]: the expert and its rank among every layer's
    MAGMA_B3_GATE,    // codes at 3 bits, shaped as the layer's but for n
    MAGMA_B3_UP,
    MAGMA_B3_DOWN,
    MAGMA_B3_SCALES,  // F16 [3 n_ff + n_embd, n]: gate out, up out, down in, down out
    MAGMA_B3_N
};
extern const char *const magma_b3_suffix[MAGMA_B3_N];  // after "blk.N."
typedef struct {
    uint32_t n_embd, n_ff, n_expert;
} magma_exl3_dims;
// Tensor k's shape, its dimensions returned.
uint32_t magma_exl3_shape(const magma_exl3_dims *d, int k, uint64_t ne[4]);

// The safetensors files of a folder: the ones that hold the experts are enough.
typedef struct magma_exl3 magma_exl3;
magma_exl3 *magma_exl3_open(const char *dir, char *err, size_t err_len);
void magma_exl3_close(magma_exl3 *x);
// Whether layer il's experts are all there, of these dimensions and of the kind above; their bits, or -1
// with the reason in err. magma_exl3_read only after it.
int magma_exl3_check(const magma_exl3 *x, uint32_t il, const magma_exl3_dims *d, char *err, size_t err_len);
// Bytes [off, off + n) of layer il's tensor k into buf; 0, or -1 when out of memory.
int magma_exl3_read(const magma_exl3 *x, uint32_t il, const magma_exl3_dims *d, int k, uint64_t off, uint64_t n,
                    uint8_t *buf);

// y = W x for one matrix of a GGUF, codes of 2 or 3 bits and scales, both sides multiples of MAGMA_EXL3_BLOCK. su and
// sv are fp16 values. 0, or -1 when out of memory.
int magma_exl3_matvec(const uint8_t *codes, uint32_t bits, const uint8_t *su, const uint8_t *sv, uint32_t ncols,
                      uint32_t nrows, const float *x, float *y);

#endif
