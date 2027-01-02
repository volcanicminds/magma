#include "draft.h"

#include <stdlib.h>
#include <string.h>

#include "gguf.h"

uint32_t magma_draft_ngram(const uint32_t *hist, uint32_t n_hist, uint32_t n_max, uint32_t n_min, uint32_t max_draft,
                         uint32_t *out) {
    if (n_min == 0) return 0;
    // One scan from the latest earlier end j back: each place's common suffix with hist, as far as it
    // matters, and the first place met with the longest one. A suffix is at most j tokens long.
    uint32_t best = 0, at = 0;
    for (uint32_t j = n_hist ? n_hist - 1 : 0; j > best && best < n_max; j--) {
        uint32_t n = 0;
        while (n < n_max && n < j && hist[j - 1 - n] == hist[n_hist - 1 - n]) n++;
        if (n < n_min || n <= best) continue;
        best = n;
        at = j;
    }
    if (best == 0) return 0;
    const uint32_t len = n_hist - at < max_draft ? n_hist - at : max_draft;
    memcpy(out, hist + at, len * sizeof *out);
    return len;
}

int magma_draft_text_set(magma_draft_text *t, uint32_t n_vocab, const uint32_t *head, uint32_t n, uint32_t token,
                         char *err, size_t err_len) {
    if (t->n_vocab != n_vocab) {
        magma_draft_text_free(t);
        t->last = malloc((size_t)n_vocab * sizeof *t->last);
        if (!t->last) {
            magma_errf(err, err_len, "draft: out of memory for the places of %u tokens", n_vocab);
            return -1;
        }
        memset(t->last, 0xff, (size_t)n_vocab * sizeof *t->last);
        t->n_vocab = n_vocab;
    }
    if (n >= t->cap) {
        const uint64_t cap = (uint64_t)n + 1 + n / 2 + 1024;
        uint32_t *tok = cap > UINT32_MAX ? NULL : realloc(t->tok, cap * sizeof *tok);
        if (tok) t->tok = tok;
        uint32_t *before = tok ? realloc(t->before, cap * sizeof *before) : NULL;
        if (before) t->before = before;
        if (!before) {
            magma_errf(err, err_len, "draft: out of memory for a text of %llu tokens", (unsigned long long)n + 1);
            return -1;
        }
        t->cap = (uint32_t)cap;
    }
    uint32_t same = t->n < n ? t->n : n;
    if (same && memcmp(t->tok, head, same * sizeof *head) != 0) {
        same = 0;
        while (t->tok[same] == head[same]) same++;
    }
    // Backwards, so last ends as it was before the first of them.
    while (t->n > same) {
        t->n--;
        t->last[t->tok[t->n]] = t->before[t->n];
    }
    for (uint32_t i = same; i <= n; i++) {
        const uint32_t v = i < n ? head[i] : token;
        if (v >= n_vocab) {
            magma_errf(err, err_len, "draft: token %u of a vocabulary of %u", v, n_vocab);
            return -1;
        }
        t->tok[i] = v;
        t->before[i] = t->last[v];
        t->last[v] = i;
        t->n = i + 1;
    }
    return 0;
}

void magma_draft_text_free(magma_draft_text *t) {
    free(t->tok);
    free(t->before);
    free(t->last);
    *t = (magma_draft_text){0};
}

const uint32_t MAGMA_DRAFT_LENGTH[MAGMA_DRAFT_LENGTHS] = {1, 2, 3, 5, MAGMA_DRAFT_LONGEST};

void magma_draft_votes(const magma_draft_text *t, const uint32_t *more, uint32_t m, const uint32_t *id, uint32_t n_id,
                       uint32_t (*votes)[MAGMA_DRAFT_LENGTHS], uint32_t *all) {
    memset(votes, 0, n_id * sizeof *votes);
    memset(all, 0, MAGMA_DRAFT_LENGTHS * sizeof *all);
    if (!t->n) return;
    // The last tokens, the latest first.
    uint32_t tail[MAGMA_DRAFT_LONGEST], have = 0;
    for (; have < MAGMA_DRAFT_LONGEST && have < t->n + m; have++)
        tail[have] = have < m ? more[m - 1 - have] : t->tok[t->n + m - 1 - have];
    uint32_t i = t->last[tail[0]];
    if (i == t->n - 1) i = t->before[i];  // the text's own end: no token after it
    for (uint32_t seen = 0; i != UINT32_MAX && seen < MAGMA_DRAFT_PLACES; seen++, i = t->before[i]) {
        uint32_t len = 1, k = 0;
        while (len < have && len <= i && t->tok[i - len] == tail[len]) len++;
        while (k < n_id && id[k] != t->tok[i + 1]) k++;
        for (uint32_t g = 0; g < MAGMA_DRAFT_LENGTHS && len >= MAGMA_DRAFT_LENGTH[g]; g++) {
            all[g]++;
            if (k < n_id) votes[k][g]++;
        }
    }
}

uint32_t magma_draft_copy(const magma_draft_text *t, uint32_t near, uint32_t need, uint32_t most, uint32_t *out) {
    if (!near || near > need || t->n <= need) return 0;
    const uint32_t *end = t->tok + t->n;
    for (uint32_t i = t->before[t->n - 1]; i != UINT32_MAX && i + 1 >= need; i = t->before[i]) {
        const uint32_t *at = t->tok + i + 1;
        if (memcmp(at - near, end - near, near * sizeof *end) != 0) continue;
        if (memcmp(at - need, end - need, need * sizeof *end) != 0) return 0;
        for (uint32_t k = 0; k < most; k++) out[k] = i + 1 + k < t->n ? t->tok[i + 1 + k] : out[i + 1 + k - t->n];
        return most;
    }
    return 0;
}
