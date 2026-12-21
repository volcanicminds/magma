#include "ple.h"

void magma_ple_rows(const magma_hparams *hp, uint32_t token, const int32_t *prev, uint32_t *rows) {
    const uint32_t n_prev = hp->ple_ngram - 1, per_gram = hp->ple_n_heads / n_prev;
    uint64_t ctx[MAGMA_PLE_MAX_NGRAM];
    ctx[0] = token;
    int cut = 0;
    for (uint32_t s = 1; s <= n_prev; s++) {
        // The predecessor s positions back; once cut, every older one reads as end-of-text too.
        const int32_t t = cut ? -1 : prev[n_prev - s];
        cut = cut || t < 0 || (uint32_t)t == hp->ple_eos;
        ctx[s] = cut ? hp->ple_eos : (uint32_t)t;
    }
    for (uint32_t n = 2; n <= hp->ple_ngram; n++) {
        uint64_t mixed = ctx[0] * hp->ple_mult[0];
        for (uint32_t j = 1; j < n; j++) mixed ^= ctx[j] * hp->ple_mult[j];
        for (uint32_t g = 0; g < per_gram; g++) {
            const uint32_t h = (n - 2) * per_gram + g;
            rows[h] = (uint32_t)(mixed % hp->ple_vocab[h]) + hp->ple_offset[h];
        }
    }
}
