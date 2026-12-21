// GBNF grammars parsed and matched as llama.cpp's src/llama-grammar.cpp at fac2b15 does
// (llama_grammar_parser, llama_grammar_init_impl, and the parse stacks of llama_grammar_accept and
// llama_grammar_reject_candidates), for the rules magma_gbnf_conv writes: names,
// literals, character classes, ".", groups and repetitions. Token rules are refused: the converter
// writes none.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct magma_grammar magma_grammar;

// The words the parse stacks may take, in all (64 MB): a step that needs more is refused.
#define MAGMA_GRAMMAR_WORDS (1u << 24)

// Parses text (NUL-terminated) as llama_grammar_init_impl, left factoring included: NULL with the
// message in err where that returns NULL (a parse error, an undefined rule, left recursion, rules
// chained more than 256 levels deep at their start), when the left-recursion check takes more
// than 2^24 steps (upstream has no bound), or when out of memory.
magma_grammar *magma_grammar_parse(const char *text, char *err, size_t err_len);
// The rule name defines, -1 when none.
int64_t magma_grammar_rule(const magma_grammar *g, const char *name, size_t len);
// A rule of its own, rule followed by the literal tail (n bytes, any but NUL), added after the
// checks; -1 when out of memory.
int64_t magma_grammar_then(magma_grammar *g, uint32_t rule, const char *tail, size_t n);
void magma_grammar_free(magma_grammar *g);

// A parse in progress: its stacks, in g's arena, and the code point not yet whole
// (llama_partial_utf8). A value copied freely: steps only append to the arena, so a copy stays
// valid until magma_grammar_reset drops what it uses or magma_grammar_keep keeps another.
// llama_grammar_decode_utf8 a byte at a time: a lead byte's high nibble gives the code point's
// length, its continuation bytes are taken as they come and checked only when the code point began
// in an earlier piece, as each token's piece is decoded on its own.
typedef struct {
    uint32_t v;  // the bits of the partial code point
    int32_t n;   // its bytes still due
    int32_t c;   // 1 when it began in an earlier piece
} magma_utf8;

// A token's piece starts.
void magma_utf8_piece(magma_utf8 *u);
// 1 with a whole code point in *cp, 0 when more bytes are due, -1 for an invalid sequence.
int magma_utf8_byte(magma_utf8 *u, uint8_t b, uint32_t *cp);
// Whether a piece may end here where the grammar's next element admits every code point the
// partial could become (a negated class of ASCII characters): llama_grammar_match_partial_char
// still refuses a 7-bit code point split across two bytes.
int magma_utf8_end_ok(const magma_utf8 *u);

typedef struct {
    uint32_t set, n;  // n stacks, their (offset, length) pairs from word set
    magma_utf8 u;     // the code point the text left partial
} magma_grammar_pos;

// The stacks of rule's start (llama_grammar_init_impl's), 0, or -1 when the arena is full or out of
// memory.
int magma_grammar_start(magma_grammar *g, uint32_t rule, magma_grammar_pos *p);
// A token's piece starts with magma_utf8_piece on p->u.
// One byte of the text, decoded as llama_grammar_decode_utf8: 0 taken, 1 taken with the rule
// complete (an empty stack among the stacks), -1 refused (no stack takes it, invalid UTF-8, the
// arena full, out of memory; p is then unspecified).
int magma_grammar_byte(magma_grammar *g, magma_grammar_pos *p, uint8_t b);
// Whether a token may end here: llama_grammar_reject_candidates' check of a code point left
// partial, which some stack's next element has to admit.
int magma_grammar_end_ok(const magma_grammar *g, const magma_grammar_pos *p);
// The arena's top, and its return there, dropping what the steps after the mark appended.
size_t magma_grammar_mark(const magma_grammar *g);
void magma_grammar_reset(magma_grammar *g, size_t mark);
// Moves p's stacks to the arena's start and drops the rest: any other position is lost. 0, or -1
// when out of memory.
int magma_grammar_keep(magma_grammar *g, magma_grammar_pos *p);
