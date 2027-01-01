#include "hwprobe.h"

#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "experts.h"
#include "gguf.h"
#include "kernels.h"
#include "model.h"

#define READ_TOTAL ((uint64_t)1 << 30)  // bytes read per block size and thread count
#define READ_TRIES 64                   // random offsets tried per read before the file counts as cached
#define FILL_RUNS 2                     // fills per thread count: two runs of one count differed by 15%
#define WAIT_GPU_MS 23.5                // Ornith's GPU time per token at empty context on an M1 Pro
#define WAIT_RUNS 30
// GPU idle before each commit, ms: none, then around the encoding of a token in one command buffer
// (about 2.4 ms on an M1 Pro) and beyond.
#define WAIT_IDLE_N 4
static const double wait_idle_ms[WAIT_IDLE_N] = {0, 1, 2.5, 5};
#define PAUSES 64
#define PAUSE_RUNS 5
#define ADD_VALUES ((uint32_t)1 << 24)  // floats per buffer of the wait's workload, 64 MiB

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

uint64_t magma_ram_bytes(void) {
    uint64_t v = 0;
    size_t len = sizeof v;
    if (sysctlbyname("hw.memsize", &v, &len, NULL, 0) != 0) return 0;
    return v;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof *v, cmp_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

typedef struct {
    int fd;
    const char *resident;  // mincore's vector: one byte per page of the file
    uint64_t file_bytes, page, block, reads;
    uint64_t seed;
    atomic_int *failed;
    int err_no;  // 0, an errno, or -1 when no uncached offset was found
} read_job;

static uint64_t next_random(uint64_t *s) {  // splitmix64
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void *read_worker(void *arg) {
    read_job *j = arg;
    void *mem = NULL;
    if (posix_memalign(&mem, (size_t)j->page, (size_t)j->block) != 0) {
        j->err_no = ENOMEM;
        atomic_store(j->failed, 1);
        return NULL;
    }
    char *buf = mem;
    const uint64_t slots = j->file_bytes / j->block, pages = j->block / j->page;
    for (uint64_t r = 0; r < j->reads && !atomic_load(j->failed); r++) {
        uint64_t off = 0;
        int found = 0;
        for (int t = 0; t < READ_TRIES && !found; t++) {
            off = next_random(&j->seed) % slots * j->block;
            found = 1;
            for (uint64_t q = 0; q < pages && found; q++) found = !(j->resident[off / j->page + q] & MINCORE_INCORE);
        }
        if (!found) {
            j->err_no = -1;
            atomic_store(j->failed, 1);
            break;
        }
        for (uint64_t done = 0; done < j->block;) {
            const ssize_t got = pread(j->fd, buf + done, (size_t)(j->block - done), (off_t)(off + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) {
                j->err_no = got == 0 ? EIO : errno;
                atomic_store(j->failed, 1);
                break;
            }
            done += (uint64_t)got;
        }
    }
    free(mem);
    return NULL;
}

// Random reads of block bytes on threads threads, READ_TOTAL bytes in all, at block-aligned offsets
// whose pages are all out of memory; the rate in GB/s, or -1 with the reason in err.
static double read_rate(int fd, const char *resident, uint64_t file_bytes, uint64_t page, uint64_t block,
                        uint32_t threads, char *err, size_t err_len) {
    pthread_t th[MAGMA_PROFILE_MAX_THREADS];
    read_job jobs[MAGMA_PROFILE_MAX_THREADS];
    atomic_int failed;
    atomic_init(&failed, 0);
    const uint64_t reads = READ_TOTAL / block / threads;
    uint32_t started = 0;
    const double t0 = now();
    for (; started < threads; started++) {
        jobs[started] = (read_job){.fd = fd, .resident = resident, .file_bytes = file_bytes, .page = page,
                                   .block = block, .reads = reads, .seed = 0x5eed0000ull + block + started * 7919ull,
                                   .failed = &failed};
        if (pthread_create(&th[started], NULL, read_worker, &jobs[started]) != 0) {
            atomic_store(&failed, 1);
            break;
        }
    }
    for (uint32_t t = 0; t < started; t++) pthread_join(th[t], NULL);
    const double s = now() - t0;
    if (started < threads) {
        magma_errf(err, err_len, "read probe: could not start %u threads", threads);
        return -1;
    }
    for (uint32_t t = 0; t < threads; t++)
        if (jobs[t].err_no) {
            if (jobs[t].err_no < 0)
                magma_errf(err, err_len, "read probe: no offset out of memory in %d tries; the file is mostly cached",
                         READ_TRIES);
            else
                magma_errf(err, err_len, "read probe: %s", strerror(jobs[t].err_no));
            return -1;
        }
    return (double)(reads * threads * block) / 1e9 / s;
}

static int probe_reads(const char *file, magma_profile *p, char *err, size_t err_len) {
    const int fd = open(file, O_RDONLY);
    if (fd < 0) {
        magma_errf(err, err_len, "%s: %s", file, strerror(errno));
        return -1;
    }
    struct stat st;
    void *map = MAP_FAILED;
    char *resident = NULL;
    int rc = -1;
    const uint64_t page = (uint64_t)getpagesize();
    if (fstat(fd, &st) != 0 || fcntl(fd, F_NOCACHE, 1) == -1) {
        magma_errf(err, err_len, "%s: %s", file, strerror(errno));
        goto out;
    }
    const uint64_t file_bytes = (uint64_t)st.st_size;
    if (file_bytes < 64 * MAGMA_FILL_CHUNK) {
        magma_errf(err, err_len, "%s: %.2f GB, too small for the read probe", file, file_bytes / 1e9);
        goto out;
    }
    // Pages already in memory are skipped: a read from them would time memory, not the SSD.
    map = mmap(NULL, (size_t)file_bytes, PROT_READ, MAP_SHARED, fd, 0);
    resident = malloc((size_t)((file_bytes + page - 1) / page));
    if (map == MAP_FAILED || !resident || mincore(map, (size_t)file_bytes, resident) != 0) {
        magma_errf(err, err_len, "%s: mapping for mincore: %s", file, strerror(errno));
        goto out;
    }
    uint64_t n_res = 0, n_pages = (file_bytes + page - 1) / page;
    for (uint64_t q = 0; q < n_pages; q++) n_res += (resident[q] & MINCORE_INCORE) != 0;
    printf("read probe on %s: %.2f GB, %.1f%% of its pages in memory and skipped\n", file, file_bytes / 1e9,
           100.0 * n_res / n_pages);
    // The SSD's rates at about an expert's slice, at 1 MiB and at the fill's reads.
    const uint64_t blocks[3] = {256 << 10, 1 << 20, MAGMA_FILL_CHUNK};
    p->n_read = 0;
    for (int b = 0; b < 3; b++)
        for (uint32_t t = 1; t <= MAGMA_PROFILE_MAX_THREADS; t *= 2) {
            const double gbps = read_rate(fd, resident, file_bytes, page, blocks[b], t, err, err_len);
            if (gbps < 0) goto out;
            printf("read %5llu KiB on %2u threads: %6.2f GB/s\n", (unsigned long long)(blocks[b] >> 10), t, gbps);
            p->read[p->n_read++] = (magma_profile_read){.block = blocks[b], .threads = t, .gbps = gbps};
        }
    rc = 0;
out:
    free(resident);
    if (map != MAP_FAILED) munmap(map, (size_t)file_bytes);
    close(fd);
    return rc;
}

// A batch of n_add adds over ADD_VALUES floats, committed idle_s after the previous batch ended (the
// CPU spinning meanwhile, as it does while encoding a token): its GPU time and its commit to end of
// wait, seconds.
static int timed_adds(magma_gpu *gpu, magma_buf *const buf[3], uint32_t n_add, double idle_s, double *gpu_s,
                      double *wall_s, char *err, size_t err_len) {
    const double t_begin = now();
    magma_batch *b = magma_batch_begin(gpu);
    if (!b) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    int rc = 0;
    for (uint32_t i = 0; i < n_add && !rc; i++)
        rc = magma_k_add(b, ADD_VALUES, (magma_arg){buf[i % 2], 0}, (magma_arg){buf[1 - i % 2], 0}, (magma_arg){buf[2], 0},
                       err, err_len);
    while (now() - t_begin < idle_s) {
    }
    double start[MAGMA_BATCH_MAX_SEGMENTS], end[MAGMA_BATCH_MAX_SEGMENTS];
    uint32_t n = 0;
    const double t0 = now();
    const int rc_end = magma_batch_end_timed(b, start, end, &n, NULL, err, err_len);  // frees the batch after a failure too
    *wall_s = now() - t0;
    if (rc || rc_end) return -1;
    *gpu_s = end[n - 1] - start[0];
    return 0;
}

static int probe_wait(magma_gpu *gpu, magma_profile *p, char *err, size_t err_len) {
    magma_buf *buf[3] = {NULL, NULL, NULL};
    int rc = -1;
    for (int i = 0; i < 3; i++)
        if (!(buf[i] = magma_buf_new(gpu, (size_t)ADD_VALUES * sizeof(float)))) {
            magma_errf(err, err_len, "out of memory");
            goto out;
        }
    for (int i = 0; i < 2; i++) memset(magma_buf_ptr(buf[i]), 0, (size_t)ADD_VALUES * sizeof(float));
    double g = 0, w;
    // One add, three times (the first warms the pipeline), sizes the batch to a token's GPU time.
    for (int i = 0; i < 3; i++)
        if (timed_adds(gpu, buf, 1, 0, &g, &w, err, err_len) != 0) goto out;
    const double per_token = g > 0 ? WAIT_GPU_MS / (1e3 * g) : 1;
    const uint32_t n_add = per_token < 1.5 ? 1 : per_token > 1000 ? 1000 : (uint32_t)(per_token + 0.5);
    // The same batch committed back to back, then after the GPU idled as long as a token's encoding
    // and longer: the wait grows when the GPU has gone idle before the commit.
    p->n_wait = 0;
    for (int s = 0; s < WAIT_IDLE_N; s++) {
        double extra[WAIT_RUNS], gpu_ms[WAIT_RUNS];
        for (int i = -3; i < WAIT_RUNS; i++) {  // three runs to settle the clocks, not counted
            if (timed_adds(gpu, buf, n_add, wait_idle_ms[s] / 1e3, &g, &w, err, err_len) != 0) goto out;
            if (i < 0) continue;
            extra[i] = 1e3 * (w - g);
            gpu_ms[i] = 1e3 * g;
        }
        const double ms = median(extra, WAIT_RUNS);  // sorts extra
        printf("wait: %d command buffers of %u adds over %u floats, GPU time %.2f ms (median), GPU idle %.1f ms "
               "before each; commit to end of wait beyond the GPU time %.3f ms median, %.3f to %.3f\n",
               WAIT_RUNS, n_add, ADD_VALUES, median(gpu_ms, WAIT_RUNS), wait_idle_ms[s], ms, extra[0],
               extra[WAIT_RUNS - 1]);
        if (ms <= 0) {
            magma_errf(err, err_len, "wait probe: %.3f ms after %.1f ms idle, not above 0", ms, wait_idle_ms[s]);
            goto out;
        }
        p->wait[p->n_wait++] = (magma_profile_wait){.idle_ms = wait_idle_ms[s], .ms = ms};
    }
    rc = 0;
out:
    for (int i = 0; i < 3; i++) magma_buf_free(buf[i]);
    return rc;
}

typedef struct {
    magma_fence *fence;
    int timed_out;
    double t_first, t_last;
} pause_answer_job;

// Releases each of the PAUSES pauses as soon as the GPU publishes it.
static void *pause_answer(void *arg) {
    pause_answer_job *P = arg;
    for (uint32_t k = 0; k < PAUSES; k++) {
        const uint32_t v = 1 + 2 * k;
        const double give_up = now() + 10.0;
        while (magma_fence_reached(P->fence) < v)
            if (now() > give_up) {
                P->timed_out = 1;
                magma_fence_release(P->fence, UINT32_MAX);  // lets go of a pause the GPU reaches later
                return NULL;
            }
        if (k == 0) P->t_first = now();
        magma_fence_release(P->fence, v + 1);
        P->t_last = now();
    }
    return NULL;
}

static int probe_pause(magma_gpu *gpu, magma_profile *p, char *err, size_t err_len) {
    magma_fence *fence = magma_fence_new(gpu);
    if (!fence) {
        magma_errf(err, err_len, "out of memory");
        return -1;
    }
    double us[PAUSE_RUNS];
    int rc = 0;
    for (int run = 0; run < PAUSE_RUNS && !rc; run++) {
        magma_fence_reset(fence);
        pause_answer_job P = {.fence = fence};
        pthread_t th;
        if (pthread_create(&th, NULL, pause_answer, &P) != 0) {
            magma_errf(err, err_len, "no thread");
            rc = -1;
            break;
        }
        magma_batch *b = magma_batch_begin(gpu);
        if (!b) {
            magma_errf(err, err_len, "out of memory");
            rc = -1;
        }
        for (uint32_t k = 0; b && !rc && k < PAUSES; k++) rc = magma_batch_pause(b, fence, 1 + 2 * k, err, err_len);
        // A batch that failed before its pauses were committed never reaches them: the thread gives up.
        if (b) rc |= magma_batch_end(b, err, err_len);
        pthread_join(th, NULL);
        if (!rc && P.timed_out) {
            magma_errf(err, err_len, "pause probe: the GPU never reached a pause");
            rc = -1;
        }
        if (!rc) us[run] = 1e6 * (P.t_last - P.t_first) / (PAUSES - 1);
    }
    magma_fence_free(fence);
    if (rc) return -1;
    p->pause_us = median(us, PAUSE_RUNS);
    printf("pause: %d runs of %d pauses back to back, %.1f us per round trip (median)\n", PAUSE_RUNS, PAUSES,
           p->pause_us);
    return 0;
}

// The expert cache's own fill of every routed expert of the model in file, FILL_RUNS times on each
// thread count; the best run of each. A probe of 1 GiB into new memory, anonymous or Metal, read at
// the SSD's 6.8 GB/s on 2 threads while the fill of 9.5 GB ran at 2.7 to 3.3:
// only the fill itself tells its threads.
static int probe_fill(magma_gpu *gpu, const char *file, magma_profile *p, char *err, size_t err_len) {
    magma_model m;
    if (magma_model_open(&m, file, err, err_len) != 0) return -1;
    int rc = -1;
    for (uint32_t t = 1; t <= MAGMA_PROFILE_MAX_THREADS; t *= 2) {
        double best = 0, runs[FILL_RUNS];
        uint64_t bytes = 0;
        for (int r = 0; r < FILL_RUNS; r++) {
            magma_experts *x = magma_experts_new(gpu, &m, UINT64_MAX, 0, t, err, err_len);
            if (!x) goto out;
            double s;
            magma_experts_fill_stats(x, &bytes, &s);
            magma_experts_free(x);
            runs[r] = s > 0 ? bytes / 1e9 / s : 0;
            if (runs[r] > best) best = runs[r];
        }
        if (best <= 0) {
            magma_errf(err, err_len, "fill probe: no time measured on %u threads", t);
            goto out;
        }
        printf("fill of %.3f GB of experts on %2u threads:", bytes / 1e9, t);
        for (int r = 0; r < FILL_RUNS; r++) printf(" %.2f s (%.2f GB/s)", bytes / 1e9 / runs[r], runs[r]);
        printf("\n");
        if (p->n_read == MAGMA_PROFILE_MAX_READS) {
            magma_errf(err, err_len, "fill probe: more than %d read and fill lines", MAGMA_PROFILE_MAX_READS);
            goto out;
        }
        p->read[p->n_read++] = (magma_profile_read){.block = MAGMA_FILL_CHUNK, .threads = t, .gbps = best, .fresh = 1};
    }
    rc = 0;
out:
    magma_model_close(&m);
    return rc;
}

int magma_memory_free_percent(unsigned *percent, char *err, size_t err_len) {
    unsigned int level;  // the kernel's memorystatus_level, an unsigned int
    size_t len = sizeof level;
    if (sysctlbyname("kern.memorystatus_level", &level, &len, NULL, 0) != 0) {
        magma_errf(err, err_len, "sysctl kern.memorystatus_level: %s", strerror(errno));
        return -1;
    }
    if (len != sizeof level || level > 100) {
        magma_errf(err, err_len, "sysctl kern.memorystatus_level: %u in %zu bytes, not a share in %zu", level, len,
                 sizeof level);
        return -1;
    }
    *percent = level;
    return 0;
}

// Not host_statistics64: it answers a process that is not Apple's from a cache after its first few
// calls in about a second (measured on an M1 Pro: of 40 locks and
// unlocks of 64 MiB 25 ms apart it saw 5, this sysctl all 40).
int magma_wired_bytes(uint64_t *bytes, char *err, size_t err_len) {
    unsigned int pages;  // the kernel's vm_page_wire_count, an unsigned int of pages
    size_t len = sizeof pages;
    if (sysctlbyname("vm.page_wired_count", &pages, &len, NULL, 0) != 0) {
        magma_errf(err, err_len, "sysctl vm.page_wired_count: %s", strerror(errno));
        return -1;
    }
    if (len != sizeof pages) {
        magma_errf(err, err_len, "sysctl vm.page_wired_count: %zu bytes, not %zu", len, sizeof pages);
        return -1;
    }
    *bytes = (uint64_t)pages * vm_kernel_page_size;
    return 0;
}

void magma_memory_settle(uint64_t wired) {
    uint64_t now;
    for (int k = 0, back = 0; k < 80 && back < 4; k++) {
        usleep(250000);
        if (magma_wired_bytes(&now, NULL, 0) != 0) return;
        back = (now > wired ? now - wired : wired - now) < 200000000 ? back + 1 : 0;
    }
}

double magma_disk_read_bytes(void) {
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ri) != 0) return NAN;
    return (double)ri.ri_diskio_bytesread;
}

int magma_hwprobe(magma_gpu *gpu, const char *file, magma_profile *p, char *err, size_t err_len) {
    memset(p, 0, sizeof *p);
    if (!(p->ram_bytes = magma_ram_bytes())) {
        magma_errf(err, err_len, "sysctl hw.memsize: %s", strerror(errno));
        return -1;
    }
    p->gpu_max_buffer_bytes = magma_gpu_max_buffer(gpu);
    p->gpu_working_set_bytes = magma_gpu_working_set(gpu);
    printf("memory %.3f GB, Metal's largest buffer %.3f GB, working set %.3f GB\n", p->ram_bytes / 1e9,
           p->gpu_max_buffer_bytes / 1e9, p->gpu_working_set_bytes / 1e9);
    if (probe_reads(file, p, err, err_len) != 0 || probe_fill(gpu, file, p, err, err_len) != 0 ||
        probe_wait(gpu, p, err, err_len) != 0 || probe_pause(gpu, p, err, err_len) != 0)
        return -1;
    return 0;
}

int magma_profile_use(magma_gpu *gpu, const char *path, uint64_t fill_block, magma_profile *p, uint32_t *fill_threads,
                    char *err, size_t err_len) {
    const uint64_t ram = magma_ram_bytes();
    if (!ram) {
        magma_errf(err, err_len, "sysctl hw.memsize: %s", strerror(errno));
        return -1;
    }
    double gbps;
    if (magma_profile_load(p, path, err, err_len) != 0 ||
        magma_profile_check(p, ram, magma_gpu_max_buffer(gpu), magma_gpu_working_set(gpu), err, err_len) != 0 ||
        magma_profile_threads(p, fill_block, 1, fill_threads, &gbps, err, err_len) != 0)
        return -1;
    if (magma_gpu_limit_buffer(gpu, p->gpu_max_buffer_bytes) != 0) {  // magma_profile_check let only a lower one through
        magma_errf(err, err_len, "the profile's buffer limit of %llu bytes was refused",
                 (unsigned long long)p->gpu_max_buffer_bytes);
        return -1;
    }
    magma_profile_print(stderr, path, p, fill_block);
    return 0;
}
