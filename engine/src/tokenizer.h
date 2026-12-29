// Text to token ids and back, as llama.cpp's BPE tokenizer with the qwen35
// pre-tokenizer: the texts of special tokens split first, the rest split by the qwen35 rules,
// each word byte-encoded the GPT-2 way and merged by the file's merge ranks. Ported from the
// reference build's src/llama-vocab.cpp and src/unicode.cpp (MIT License, The ggml authors).
#ifndef MAGMA_TOKENIZER_H
#define MAGMA_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"

typedef struct magma_tokenizer magma_tokenizer;

// Loads the vocabulary of g, which must outlive the tokenizer (the token texts point into it).
// Only a gpt2-type vocabulary with the qwen35 pre-tokenizer is accepted. NULL with the reason.
magma_tokenizer *magma_tok_load(const magma_gguf *g, char *err, size_t err_len);
void magma_tok_free(magma_tokenizer *t);
uint32_t magma_tok_n_vocab(const magma_tokenizer *t);
// Number of tokens split out as special: control, user-defined and unknown.
uint32_t magma_tok_n_special(const magma_tokenizer *t);
// The id of a token's exact text, or -1.
int64_t magma_tok_find(const magma_tokenizer *t, const char *text, size_t len);
// The tokens that end a generation, as llama.cpp's llama_vocab_is_eog for this family: the
// texts <|im_end|>, <|endoftext|>, <|fim_pad|>, <|fim_repo|>, <|repo_name|> and <|file_sep|>
// where the vocabulary has them, and the file's eos, eot and eom ids. The count, ids ascending.
#define MAGMA_TOK_MAX_EOG 9
uint32_t magma_tok_eog(const magma_tokenizer *t, const uint32_t **ids);
int magma_tok_is_eog(const magma_tokenizer *t, uint32_t id);
// Control tokens give no text in llama.cpp's token_to_piece with special false.
int magma_tok_is_control(const magma_tokenizer *t, uint32_t id);

// Appends the ids of text to *ids (malloc'd, grown as needed; *n and *cap track it), as
// llama.cpp's llama_tokenize with parse_special true; add_special adds the BOS and EOS the file
// asks for. Invalid UTF-8 is read as U+FFFD per bad byte, as llama.cpp does. 0, or -1 when out
// of memory.
int magma_tok_encode(const magma_tokenizer *t, const uint8_t *text, size_t len, int add_special, uint32_t **ids,
                   size_t *n, size_t *cap);

// Stretches of a text where no special token is recognized, in increasing order and apart: a
// prompt's bytes that come from a request, so that a message cannot forge a turn or a tool tag.
// Starts zeroed; free v.
typedef struct {
    size_t off, len;
} magma_plain_span;
typedef struct {
    magma_plain_span *v;
    size_t n, cap;
} magma_plain_spans;

// magma_tok_encode, but a special token whose text touches a span of plain is read as ordinary
// text. A text with no special token's text in its spans gives the same ids. plain may be NULL.
int magma_tok_encode_plain(const magma_tokenizer *t, const uint8_t *text, size_t len, const magma_plain_spans *plain,
                         int add_special, uint32_t **ids, size_t *n, size_t *cap);
// Which tokens of g's vocabulary (n_vocab of them) hold no letter of a script other than Latin:
// latin[id] is 1 for Latin letters with their accents, digits, punctuation, symbols, emoji, spaces
// and the special tokens, 0 for a token with a Greek, Cyrillic, Arabic, Indic, CJK or other such
// letter. A character the tokenizer cut is judged by its first byte where that names the script
// alone, and kept otherwise. Needs no loaded tokenizer. 0, or -1 with the reason.
int magma_tok_latin(const magma_gguf *g, uint32_t n_vocab, uint8_t *latin, char *err, size_t err_len);
// The bytes of a token, as llama.cpp's token_to_piece with special true: special and
// user-defined tokens give their text, the others their byte-decoded text. NULL for an id out of
// range.
const uint8_t *magma_tok_piece(const magma_tokenizer *t, uint32_t id, size_t *len);

#endif
