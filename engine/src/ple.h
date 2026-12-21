// qwen4exp's n-gram block on the host: the rows of the n-gram table a token
// reads, as llama.cpp's llm_graph_input_qwen4exp_ple::set_input picks them
// (src/models/qwen4exp.cpp at fac2b15, lines 1315-1386).
#ifndef MAGMA_PLE_H
#define MAGMA_PLE_H

#include "model.h"

// Writes the hp->ple_n_heads rows of per_layer_token_embd that token reads. prev holds the
// hp->ple_ngram - 1 tokens before it in its sequence, oldest first, -1 where there is none. An
// end-of-text among them (hp->ple_eos), or a missing one, cuts the context: that position and
// every older one read as end-of-text. The token's own end-of-text does not cut its context.
// Hash: for each n-gram size n from 2, the XOR over its first n positions of the id times that
// position's multiplier (wrapping at 2^64), then per head of that size the remainder by the head's
// vocabulary plus its offset. The loader keeps every offset plus vocabulary under 2^31; ids are
// below 2^31, as llama.cpp's int32 token ids.
void magma_ple_rows(const magma_hparams *hp, uint32_t token, const int32_t *prev, uint32_t *rows);

#endif
