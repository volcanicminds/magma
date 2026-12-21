#include "draft.h"

#include <string.h>

uint32_t magma_draft_ngram(const uint32_t *hist, uint32_t n_hist, uint32_t n_max, uint32_t n_min, uint32_t max_draft,
                         uint32_t *out) {
    if (n_min == 0) return 0;
    for (uint32_t n = n_max; n >= n_min; n--) {
        if (n_hist <= n) continue;  // an earlier occurrence ends at n at the earliest and before n_hist
        const uint32_t *gram = hist + n_hist - n;
        // The latest earlier end j first; a linear scan, about 60,000 comparisons a step at 30K.
        for (uint32_t j = n_hist - 1; j >= n; j--) {
            if (memcmp(hist + j - n, gram, n * sizeof *hist) != 0) continue;
            const uint32_t len = n_hist - j < max_draft ? n_hist - j : max_draft;
            memcpy(out, hist + j, len * sizeof *out);
            return len;
        }
    }
    return 0;
}
