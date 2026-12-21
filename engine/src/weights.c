#include "weights.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "kernels.h"

// Splits the mapping's bound tensors but the routed experts and the F32 routers the forward copies
// to BF16 (magma_is_copied_router) into page-aligned ranges of at most
// max_buffer bytes: ranges (m->n_bound + 1 of room) and, per bound tensor, its range or -1 in
// range_of. Each tensor's extent runs to the last byte its kernels read (magma_weights_read_bytes):
// past it a file need not hold another mapped tensor. The ranges' count, or -1 with the reason in err.
static int plan_ranges(const magma_model *m, uint64_t max_buffer, magma_range *ranges, int *range_of, char *err,
                       size_t err_len) {
    const uint32_t n = m->n_bound;
    uint64_t *start = calloc(n + 1, sizeof *start), *len = calloc(n + 1, sizeof *len);
    uint32_t *of = calloc(n + 1, sizeof *of);  // the bound index of each mapped tensor
    int *range_k = calloc(n + 1, sizeof *range_k);
    int nr = -1;
    // Metal wraps only whole pages of the process (16 KiB on Apple silicon); the mapping starts on one.
    const uint64_t page = (uint64_t)getpagesize(), mapped = (m->gguf.len + page - 1) / page * page;
    if (!start || !len || !of || !range_k) {
        magma_errf(err, err_len, "out of memory");
    } else {
        uint32_t k = 0, i = 0;
        for (; i < n; i++) {
            range_of[i] = -1;
            if (magma_is_expert_tensor(m, m->bound[i]) || magma_is_copied_router(m, m->bound[i])) continue;
            // A GGUF may store its tensors in any order, and the ranges are cut in the file's order:
            // each extent goes in sorted by start (linear when the file follows the binding order).
            const uint64_t s = m->gguf.data_start + m->bound[i]->offset, read = magma_weights_read_bytes(m->bound[i]);
            if (s + read > mapped) {
                magma_errf(err, err_len, "the kernels would read %llu bytes of %.*s, past the end of the file",
                           (unsigned long long)read, (int)m->bound[i]->name.len, m->bound[i]->name.ptr);
                break;
            }
            uint32_t j = k++;
            for (; j > 0 && start[j - 1] > s; j--) {
                start[j] = start[j - 1];
                len[j] = len[j - 1];
                of[j] = of[j - 1];
            }
            start[j] = s;
            len[j] = read;
            of[j] = i;
        }
        if (i == n) {
            nr = magma_split_ranges(start, len, k, page, max_buffer / page * page, ranges, (int)n + 1, range_k, err,
                                    err_len);
            for (uint32_t j = 0; nr >= 0 && j < k; j++) range_of[of[j]] = range_k[j];
        }
    }
    free(start);
    free(len);
    free(of);
    free(range_k);
    return nr;
}

uint64_t magma_weights_read_bytes(const magma_tensor *t) {
    const uint64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
    const uint64_t read = t->ne[0] <= UINT32_MAX && rows <= UINT32_MAX
                              ? magma_k_matvec_read_bytes(t->type, (uint32_t)t->ne[0], (uint32_t)rows)
                              : 0;
    return read > t->size ? read : t->size;
}

int magma_weights_plan_bytes(const magma_model *m, uint64_t max_buffer, uint64_t *bytes, char *err, size_t err_len) {
    const uint32_t n = m->n_bound;
    magma_range *ranges = calloc(n + 1, sizeof *ranges);
    int *range_of = calloc(n + 1, sizeof *range_of);
    int nr = -1;
    if (!ranges || !range_of) magma_errf(err, err_len, "out of memory");
    else nr = plan_ranges(m, max_buffer, ranges, range_of, err, err_len);
    *bytes = 0;
    for (int r = 0; r < nr; r++) *bytes += ranges[r].len;
    free(ranges);
    free(range_of);
    return nr < 0 ? -1 : 0;
}

int magma_weights_map(magma_weights *w, magma_gpu *gpu, const magma_model *m, char *err, size_t err_len) {
    memset(w, 0, sizeof *w);
    const uint32_t n = m->n_bound;
    w->range_of = calloc(n + 1, sizeof *w->range_of);
    w->ranges = calloc(n + 1, sizeof *w->ranges);  // at most one range per tensor
    w->bufs = calloc(n + 1, sizeof *w->bufs);
    if (!w->range_of || !w->ranges || !w->bufs) {
        magma_errf(err, err_len, "out of memory");
        goto fail;
    }
    w->n = plan_ranges(m, magma_gpu_max_buffer(gpu), w->ranges, w->range_of, err, err_len);
    if (w->n < 0) goto fail;
    w->base = m->gguf.base;
    for (int r = 0; r < w->n; r++) {
        w->bufs[r] = magma_buf_wrap(gpu, m->gguf.base + w->ranges[r].start, w->ranges[r].len);
        if (!w->bufs[r]) {
            magma_errf(err, err_len, "Metal refused to wrap %llu bytes of the mapping", (unsigned long long)w->ranges[r].len);
            goto fail;
        }
    }
    return 0;
fail:
    magma_weights_unmap(w);
    return -1;
}

uint64_t magma_weights_bytes(const magma_weights *w) {
    uint64_t total = 0;
    for (int r = 0; r < w->n; r++) total += w->ranges[r].len;
    return total;
}

int64_t magma_weights_hold(magma_weights *w, int on, char *err, size_t err_len) {
    if (!on == !w->held) return 0;
    if (!on) {
        for (int r = 0; r < w->n; r++) (void)magma_mem_lock(w->base + w->ranges[r].start, w->ranges[r].len, 0);
        w->held = 0;
        return 0;
    }
    // Advised together, the dropped pages are read at once rather than faulted one at a time.
    for (int r = 0; r < w->n; r++) magma_gguf_advise(w->base + w->ranges[r].start, w->ranges[r].len);
    int64_t total = 0;
    for (int r = 0; r < w->n; r++) {
        if (magma_mem_lock(w->base + w->ranges[r].start, w->ranges[r].len, 1) != 0) {
            magma_errf(err, err_len, "weights: locking %llu bytes in memory: %s", (unsigned long long)w->ranges[r].len,
                       strerror(errno));
            for (int q = 0; q < r; q++) (void)magma_mem_lock(w->base + w->ranges[q].start, w->ranges[q].len, 0);
            return -1;
        }
        total += (int64_t)w->ranges[r].len;
    }
    w->held = 1;
    return total;
}

void magma_weights_unmap(magma_weights *w) {
    if (w->held) magma_weights_hold(w, 0, NULL, 0);
    for (int r = 0; w->bufs && r < w->n; r++) magma_buf_free(w->bufs[r]);
    free(w->bufs);
    free(w->ranges);
    free(w->range_of);
    memset(w, 0, sizeof *w);
}

magma_buf *magma_weights_at(const magma_weights *w, const magma_model *m, uint32_t i, uint64_t *offset) {
    const magma_range *r = &w->ranges[w->range_of[i]];
    *offset = m->gguf.data_start + m->bound[i]->offset - r->start;
    return w->bufs[w->range_of[i]];
}

int magma_weights_arg(const magma_weights *w, const magma_model *m, const magma_tensor *t, magma_arg *a) {
    for (uint32_t i = 0; i < m->n_bound; i++) {
        if (m->bound[i] == t) {
            if (w->range_of[i] < 0) return -1;
            a->buf = magma_weights_at(w, m, i, &a->offset);
            return 0;
        }
    }
    return -1;
}
