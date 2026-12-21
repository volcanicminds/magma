// Code points as llama.cpp's tokenizer sees them: UTF-8 decoding with each
// invalid byte read as U+FFFD, and the category flags of src/unicode_data.c, generated from the
// reference build's tables.
#ifndef MAGMA_UNICODE_H
#define MAGMA_UNICODE_H

#include <stddef.h>
#include <stdint.h>

// llama.cpp's unicode_cpt_flags categories, plus whitespace.
enum {
    MAGMA_U_UNDEFINED = 0x0001,
    MAGMA_U_NUMBER = 0x0002,  // \p{N}
    MAGMA_U_LETTER = 0x0004,  // \p{L}
    MAGMA_U_SEPARATOR = 0x0008,
    MAGMA_U_MARK = 0x0010,  // \p{M}
    MAGMA_U_PUNCTUATION = 0x0020,
    MAGMA_U_SYMBOL = 0x0040,
    MAGMA_U_CONTROL = 0x0080,
    MAGMA_U_WHITESPACE = 0x0100,  // \s
};

#define MAGMA_U_REPLACEMENT 0xFFFDu

typedef struct {
    uint32_t start;
    uint16_t flags;
} magma_ucd_range;

extern const magma_ucd_range magma_ucd_ranges[];
extern const uint32_t magma_ucd_n_ranges;
extern const uint32_t magma_ucd_space[];
extern const uint32_t magma_ucd_n_space;
extern const uint32_t magma_ucd_lower_ascii[][2];
extern const uint32_t magma_ucd_n_lower_ascii;

// The code point at s[*off], advancing *off: as llama.cpp's unicode_cpts_from_utf8, a byte that
// does not start a valid sequence (overlong, surrogate range included as llama.cpp allows it,
// above U+10FFFF, cut short) gives U+FFFD and advances one byte.
uint32_t magma_utf8_next(const uint8_t *s, size_t len, size_t *off);
// Writes cpt as UTF-8 into out (4 bytes room); returns the length.
int magma_utf8_put(uint32_t cpt, uint8_t *out);
// The flags of a code point; above U+10FFFF, undefined.
uint16_t magma_unicode_flags(uint32_t cpt);
// The lowercase of cpt where it is an ASCII letter, else cpt itself: enough for comparisons with
// ASCII letters, which is all the split does with lowercase.
uint32_t magma_unicode_lower_ascii(uint32_t cpt);

#endif
