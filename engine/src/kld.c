#include "kld.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "gguf.h"

#define MAGIC "_logits_"
#define CUT 16.0f  // log probabilities this far below the top are stored as 0 and skipped

size_t magma_kld_record_len(uint32_t n_vocab) { return 2 * (((size_t)n_vocab + 1) / 2) + 4; }

// llama-perplexity's nearest_int: round to nearest, ties to even, through the float mantissa.
static int nearest_int(float fval) {
    const float val = fval + 12582912.f;
    int i;
    memcpy(&i, &val, sizeof i);
    return (i & 0x007fffff) - 0x00400000;
}

void magma_kld_encode(uint32_t n_vocab, const float *logits, uint16_t *record) {
    float max_logit = logits[0], min_logit = logits[0];
    for (uint32_t i = 1; i < n_vocab; i++) {
        max_logit = fmaxf(max_logit, logits[i]);
        min_logit = fminf(min_logit, logits[i]);
    }
    min_logit = fmaxf(min_logit, max_logit - CUT);
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < n_vocab; i++) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float)log(sum_exp);
    const float head[2] = {(max_logit - min_logit) / 65535.f, min_logit - max_logit - log_sum_exp};
    memcpy(record, head, sizeof head);
    uint16_t *q = record + 4;
    if (head[0] == 0) {
        memset(q, 0, n_vocab * sizeof *q);
        return;
    }
    const float inv_scale = 1 / head[0];
    for (uint32_t i = 0; i < n_vocab; i++)
        q[i] = logits[i] > min_logit ? (uint16_t)nearest_int(inv_scale * (logits[i] - min_logit)) : 0;
}

double magma_kld_add(magma_kld *k, uint32_t n_vocab, const float *logits, const uint16_t *record, uint32_t tok,
                   float *p_diff_out) {
    float max_logit = logits[0];
    uint32_t imax = 0;
    for (uint32_t i = 1; i < n_vocab; i++)
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < n_vocab; i++) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float)log(sum_exp);
    float head[2];
    memcpy(head, record, sizeof head);
    const float scale = head[0], min_log_prob = head[1];
    const uint16_t *q = record + 4;

    const float nll = max_logit + log_sum_exp - logits[tok];
    k->sum_nll += nll;
    k->sum_nll2 += nll * nll;
    const float nll_base = -(scale * q[tok] + min_log_prob);
    k->sum_nll_base += nll_base;
    k->sum_nll_base2 += nll_base * nll_base;
    k->sum_nll_nll_base += nll * nll_base;

    max_logit += log_sum_exp;  // logits[i] - max_logit is now our log probability of i
    double sum = 0;
    uint32_t imax_base = 0;
    float p_log_base_max = 0;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const float p_log_base = scale * q[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -CUT) sum += expf(p_log_base) * (p_log_base - logits[i] + max_logit);
    }
    k->sum_kld += sum;
    k->sum_kld2 += sum * sum;
    k->count++;
    k->n_same_top += imax == imax_base;

    const float p_diff = expf(-nll) - expf(-nll_base);
    k->sum_p_diff += p_diff;
    const double p_diff2 = p_diff * p_diff;  // a float product, as llama-perplexity's
    k->sum_p_diff2 += p_diff2;
    k->sum_p_diff4 += p_diff2 * p_diff2;
    k->max_p_diff = fmaxf(k->max_p_diff, fabsf(p_diff));
    *p_diff_out = p_diff;
    return sum;
}

typedef struct {
    double val, unc;
} estimate;

static estimate mean_and_uncertainty(double sum, double sum2, size_t count) {
    if (count < 1) return (estimate){0, 0};
    const double f = sum / count, df = sum2 / count - f * f;
    return (estimate){f, df > 0 && count > 10 ? sqrt(df / (count - 1)) : 0.};
}

static double covariance(double suma, double sumb, double sumab, size_t count) {
    if (count < 10) return 0.0;
    return (sumab / count - (suma / count) * (sumb / count)) / (count - 1);
}

static int cmp_float(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

// llama-perplexity's percentile of sorted values: linear between the two nearest ranks.
static float percentile(const float *v, size_t n, float fraction) {
    if (fraction <= 0) return v[0];
    if (fraction >= 1) return v[n - 1];
    float p = fraction * (n - 1);
    const size_t ip = (size_t)p;
    p -= ip;
    return (1 - p) * v[ip] + p * v[ip + 1 < n ? ip + 1 : n - 1];
}

static float median(const float *v, size_t n) { return n % 2 == 0 ? 0.5f * (v[n / 2] + v[n / 2 - 1]) : v[n / 2]; }

// The log perplexity ratio of ours to the base, with its uncertainty from both and their covariance.
static estimate log_ratio(const magma_kld *k) {
    const estimate a = mean_and_uncertainty(k->sum_nll, k->sum_nll2, k->count),
                   b = mean_and_uncertainty(k->sum_nll_base, k->sum_nll_base2, k->count);
    const double cov = covariance(k->sum_nll, k->sum_nll_base, k->sum_nll_nll_base, k->count);
    return (estimate){a.val - b.val, sqrt(a.unc * a.unc + b.unc * b.unc - 2.0 * cov)};
}

static estimate p_diff_rms(const magma_kld *k) {
    const estimate mse = mean_and_uncertainty(k->sum_p_diff2, k->sum_p_diff4, k->count);
    const double rms = sqrt(mse.val);
    return (estimate){rms, rms > 0 ? 0.5 / rms * mse.unc : 0};
}

static estimate same_top(const magma_kld *k) {
    const double p = k->count ? 1. * k->n_same_top / k->count : 0;
    return (estimate){p, k->count > 1 ? sqrt(p * (1 - p) / (k->count - 1)) : 0};
}

void magma_kld_print_chunk(const magma_kld *k, int chunk, FILE *out) {
    const estimate lp = mean_and_uncertainty(k->sum_nll, k->sum_nll2, k->count), r = log_ratio(k),
                   kl = mean_and_uncertainty(k->sum_kld, k->sum_kld2, k->count), dp = p_diff_rms(k), top = same_top(k);
    fprintf(out, "%4d    %9.4lf ± %9.4lf    %10.5lf ± %10.5lf    %10.5lf ± %10.5lf    %6.3lf ± %6.3lf %%    %6.3lf ± %6.3lf %%\n",
            chunk, exp(lp.val), exp(lp.val) * lp.unc, r.val, r.unc, kl.val, kl.unc, 100.0 * dp.val, 100.0 * dp.unc,
            100.0 * top.val, 100.0 * top.unc);
}

void magma_kld_print(const magma_kld *k, float *kld_values, float *p_diff_values, size_t n, FILE *out) {
    if (n == 0 || k->count == 0) {
        fprintf(out, "no positions scored\n");
        return;
    }
    qsort(kld_values, n, sizeof *kld_values, cmp_float);
    qsort(p_diff_values, n, sizeof *p_diff_values, cmp_float);
    const estimate lp = mean_and_uncertainty(k->sum_nll, k->sum_nll2, k->count),
                   lb = mean_and_uncertainty(k->sum_nll_base, k->sum_nll_base2, k->count), r = log_ratio(k),
                   kl = mean_and_uncertainty(k->sum_kld, k->sum_kld2, k->count),
                   dp = mean_and_uncertainty(k->sum_p_diff, k->sum_p_diff2, k->count), rms = p_diff_rms(k),
                   top = same_top(k);
    fprintf(out, "====== Perplexity statistics ======\n");
    fprintf(out, "Mean PPL(Q)                   : %10.6lf ± %10.6lf\n", exp(lp.val), exp(lp.val) * lp.unc);
    fprintf(out, "Mean PPL(base)                : %10.6lf ± %10.6lf\n", exp(lb.val), exp(lb.val) * lb.unc);
    fprintf(out, "Mean ln(PPL(Q)/PPL(base))     : %10.6lf ± %10.6lf\n", r.val, r.unc);
    fprintf(out, "====== KL divergence statistics ======\n");
    fprintf(out, "Mean    KLD: %10.6lf ± %10.6lf\n", kl.val, kl.unc);
    fprintf(out, "Maximum KLD: %10.6f\n", kld_values[n - 1]);
    fprintf(out, "99.9%%   KLD: %10.6f\n", percentile(kld_values, n, 0.999f));
    fprintf(out, "99.0%%   KLD: %10.6f\n", percentile(kld_values, n, 0.990f));
    fprintf(out, "95.0%%   KLD: %10.6f\n", percentile(kld_values, n, 0.950f));
    fprintf(out, "Median  KLD: %10.6f\n", median(kld_values, n));
    fprintf(out, "Minimum KLD: %10.6f\n", kld_values[0]);
    fprintf(out, "====== Token probability statistics ======\n");
    fprintf(out, "Mean    Δp: %6.3lf ± %5.3lf %%\n", 100.0 * dp.val, 100.0 * dp.unc);
    fprintf(out, "Maximum Δp: %6.3lf%%\n", 100.0 * p_diff_values[n - 1]);
    fprintf(out, "Median  Δp: %6.3lf%%\n", 100.0 * median(p_diff_values, n));
    fprintf(out, "Minimum Δp: %6.3lf%%\n", 100.0 * p_diff_values[0]);
    fprintf(out, "RMS Δp    : %6.3lf ± %5.3lf %%\n", 100.0 * rms.val, 100.0 * rms.unc);
    fprintf(out, "Same top p: %6.3lf ± %5.3lf %%\n", 100.0 * top.val, 100.0 * top.unc);
}

int magma_kld_base_open(magma_kld_base *b, const char *path, char *err, size_t err_len) {
    memset(b, 0, sizeof *b);
    b->f = fopen(path, "rb");
    if (!b->f) {
        magma_errf(err, err_len, "cannot open %s", path);
        return -1;
    }
    char magic[8];
    int32_t head[3];
    struct stat st;
    if (fread(magic, 1, 8, b->f) != 8 || memcmp(magic, MAGIC, 8) != 0 || fread(head, sizeof head, 1, b->f) != 1) {
        magma_errf(err, err_len, "%s: not a llama-perplexity base file", path);
        goto fail;
    }
    // A chunk needs a scored position (n_ctx >= 3); the bounds keep every size below in range.
    if (head[0] < 3 || head[0] > (1 << 20) || head[1] < 1 || head[1] > (1 << 24) || head[2] < 1 ||
        head[2] > (1 << 16)) {
        magma_errf(err, err_len, "%s: n_ctx %d, n_vocab %d, n_chunk %d out of range", path, head[0], head[1], head[2]);
        goto fail;
    }
    b->n_ctx = (uint32_t)head[0];
    b->n_vocab = (uint32_t)head[1];
    b->n_chunk = (uint32_t)head[2];
    b->record_len = magma_kld_record_len(b->n_vocab);
    const uint64_t n_tokens = (uint64_t)b->n_ctx * b->n_chunk,
                   n_records = (uint64_t)b->n_chunk * (b->n_ctx - 1 - magma_kld_first(b->n_ctx)),
                   want = 8 + sizeof head + n_tokens * 4 + n_records * b->record_len * 2;
    if (fstat(fileno(b->f), &st) != 0 || (uint64_t)st.st_size != want) {
        magma_errf(err, err_len, "%s: %lld bytes, the header gives %llu", path, (long long)st.st_size,
                 (unsigned long long)want);
        goto fail;
    }
    b->tokens = malloc(n_tokens * sizeof *b->tokens);
    if (!b->tokens || fread(b->tokens, sizeof *b->tokens, n_tokens, b->f) != n_tokens) {
        magma_errf(err, err_len, "%s: cannot read the tokens", path);
        goto fail;
    }
    for (uint64_t i = 0; i < n_tokens; i++)
        if (b->tokens[i] < 0 || (uint32_t)b->tokens[i] >= b->n_vocab) {
            magma_errf(err, err_len, "%s: token %d at %llu outside the vocabulary", path, b->tokens[i],
                     (unsigned long long)i);
            goto fail;
        }
    return 0;
fail:
    magma_kld_base_close(b);
    return -1;
}

int magma_kld_base_read(magma_kld_base *b, uint16_t *record, char *err, size_t err_len) {
    if (fread(record, sizeof *record, b->record_len, b->f) != b->record_len) {
        magma_errf(err, err_len, "the base file ends before its records");
        return -1;
    }
    return 0;
}

void magma_kld_base_close(magma_kld_base *b) {
    if (b->f) fclose(b->f);
    free(b->tokens);
    memset(b, 0, sizeof *b);
}
