// llama-perplexity's KL divergence scoring (tools/perplexity/perplexity.cpp: kl_divergence and its
// two log_softmax functions), reproduced with the same float and double steps so our numbers
// compare with its own runs. The base file, written by --kl-divergence-base, holds "_logits_",
// int32 n_ctx, n_vocab and n_chunk, the n_ctx * n_chunk evaluation tokens, then per chunk one
// record for each position from n_ctx / 2 to n_ctx - 2, the next-token distribution there.
#ifndef MAGMA_KLD_H
#define MAGMA_KLD_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// uint16 values per record: scale and min_log_prob as two floats, then one value per token, the
// log probability being scale * value + min_log_prob, 0 for those more than 16 below the top.
size_t magma_kld_record_len(uint32_t n_vocab);
// Writes the record of logits as --kl-divergence-base does.
void magma_kld_encode(uint32_t n_vocab, const float *logits, uint16_t *record);

typedef struct {
    double sum_nll, sum_nll2, sum_nll_base, sum_nll_base2, sum_nll_nll_base;
    double sum_kld, sum_kld2, sum_p_diff, sum_p_diff2, sum_p_diff4;
    float max_p_diff;
    size_t count, n_same_top;
} magma_kld;

// Scores our logits against a base record for the next token tok: the KL divergence of ours from
// the base over the tokens above the base's cut, top-1 agreement, both log likelihoods and the
// probability difference of tok. Returns the position's divergence; *p_diff gets p(tok) minus
// the base's.
double magma_kld_add(magma_kld *k, uint32_t n_vocab, const float *logits, const uint16_t *record, uint32_t tok,
                   float *p_diff);
// Prints llama-perplexity's summary: perplexities, KL divergence with its percentiles, the
// probability differences and the top-1 agreement. Sorts both arrays of n per-position values.
void magma_kld_print(const magma_kld *k, float *kld_values, float *p_diff_values, size_t n, FILE *out);
// llama-perplexity's per-chunk line: running PPL, ln(PPL ratio), KL divergence, Δp RMS, same top.
void magma_kld_print_chunk(const magma_kld *k, int chunk, FILE *out);

// A base file open for reading, checked against its size; the records follow in order.
typedef struct {
    FILE *f;
    uint32_t n_ctx, n_vocab, n_chunk;
    int32_t *tokens;  // n_ctx * n_chunk
    size_t record_len;
} magma_kld_base;

// The first record of a chunk's n_ctx - 1 - n_ctx / 2 is the logits at this position.
static inline uint32_t magma_kld_first(uint32_t n_ctx) { return n_ctx / 2; }
// 0, or -1 with the reason in err (a missing magic, a header out of range, a size that is not
// the header's).
int magma_kld_base_open(magma_kld_base *b, const char *path, char *err, size_t err_len);
// Reads the next record into record (record_len values). 0, or -1 with the reason in err.
int magma_kld_base_read(magma_kld_base *b, uint16_t *record, char *err, size_t err_len);
void magma_kld_base_close(magma_kld_base *b);

#endif
