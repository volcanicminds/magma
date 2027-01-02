// Thin C interface over Metal: one device and queue, a kernel library compiled at start from a
// folder (its .h files then its .metal files, each group in name order, as one source), shared
// buffers, and batches of dispatches that run in order in one command buffer, or in several
// segments committed as they are encoded.
#ifndef MAGMA_GPU_H
#define MAGMA_GPU_H

#include <stddef.h>
#include <stdint.h>

typedef struct magma_gpu magma_gpu;
typedef struct magma_buf magma_buf;

// Returns NULL with the reason in err when there is no Metal device or the kernels do not compile.
magma_gpu *magma_gpu_open(const char *kernel_dir, char *err, size_t err_len);
void magma_gpu_close(magma_gpu *gpu);
const char *magma_gpu_name(const magma_gpu *gpu);
uint64_t magma_gpu_working_set(const magma_gpu *gpu);
// Metal's recommended working set of the default device, without compiling the kernels: bytes, 0
// without a device (a sandbox hides it). Here it equals iogpu.wired_limit_mb when that
// is set (13,312 MB, 13.96 GB).
uint64_t magma_metal_working_set(void);
// Bytes Metal has allocated for the device (MTLDevice currentAllocatedSize).
uint64_t magma_gpu_allocated(const magma_gpu *gpu);
// Times the CPU has blocked on the GPU, waiting for a command buffer not yet complete, since the
// device was opened.
uint64_t magma_gpu_waits(const magma_gpu *gpu);
// Dispatches encoded into batches since the device was opened.
uint64_t magma_gpu_dispatches(const magma_gpu *gpu);

// Largest single buffer the engine makes: the device's, or the hardware profile's lower limit.
uint64_t magma_gpu_max_buffer(const magma_gpu *gpu);
// Lowers that limit to bytes (a profile standing for a smaller Mac). -1 for 0 or
// for a limit above the device's.
int magma_gpu_limit_buffer(magma_gpu *gpu, uint64_t bytes);

// The system's thermal state (NSProcessInfo): 0 nominal, 1 fair, 2 serious, 3 critical; macOS
// throttles from serious on. The name is NULL for a value outside those four.
// MAGMA_THERMAL_FILE in the environment names a file whose first byte, '0' to '3', stands for the
// state in a check, since the real one cannot be raised on demand; any other content reads as -1.
int magma_thermal_state(void);
const char *magma_thermal_name(int state);
// 1 for nominal and fair. Heavy work starts only there: from serious on its timings would be the
// throttling's, and a hot Mac is not to be pushed further.
int magma_thermal_cool(int state);

// Keeps the Mac awake while the engine computes: a power assertion against the idle system sleep,
// which stops the GPU while the clocks go on. A closed lid and a low battery still sleep it.
// begin holds one assertion however often it is called, 0, or -1 with the system's refusal in
// err; end releases it, as the system does when the process dies. held is 1 while the system
// lists an assertion of this process.
int magma_awake_begin(const char *why, char *err, size_t err_len);
void magma_awake_end(void);
int magma_awake_held(void);

// Buffers live in shared storage: the CPU writes and reads them through magma_buf_ptr.
magma_buf *magma_buf_new(magma_gpu *gpu, size_t bytes);
// Wraps existing memory without a copy; ptr and bytes must be multiples of the page size. The
// memory stays the caller's: freeing the buffer does not release it. Used on the read-only
// model mapping, so kernels must never write such a buffer.
magma_buf *magma_buf_wrap(magma_gpu *gpu, const void *ptr, size_t bytes);
// Sends no Objective-C message: the streaming service's thread has no autorelease pool and drains
// none until it exits, so anything autoreleased in its per-token loop piles up for the whole run.
void *magma_buf_ptr(magma_buf *buf);
size_t magma_buf_len(const magma_buf *buf);
// The Metal buffer's retain count, for the selftest of magma_buf_ptr.
long magma_buf_retains(magma_buf *buf);
void magma_buf_free(magma_buf *buf);
// Makes the buffers made and freed since the last batch take effect now and not at the next
// batch's start: the new ones wired, the freed ones no longer held, so the memory under a freed
// magma_buf_wrap buffer can go back to the system. Nothing when none changed.
void magma_gpu_settle(magma_gpu *gpu);

// A function constant fixed when the pipeline is built, as llama.cpp sets FC_mul_mv_nsg and its kin.
typedef enum { MAGMA_FC_SHORT, MAGMA_FC_BOOL, MAGMA_FC_INT } magma_fc_type;
typedef struct {
    uint32_t index;
    magma_fc_type type;
    int32_t value;  // within int16_t for MAGMA_FC_SHORT, 0 or 1 for MAGMA_FC_BOOL, any for MAGMA_FC_INT
} magma_fc;

typedef struct {
    magma_buf *buf;
    uint64_t offset;  // bytes, below the buffer's length
} magma_arg;

// One kernel launch. As in llama.cpp's kernels, the constants bind at buffer index 0 (4 KiB at
// most) and the arguments at 1 to n_args; threadgroup memory, when shmem > 0, at index 0.
typedef struct {
    const char *kernel;
    const void *pipe;  // kernel's own pipeline from magma_batch_pipeline, which skips its lookup; NULL: looked up
    const magma_fc *fc;
    uint32_t n_fc;
    const void *consts;
    size_t consts_len;
    const magma_arg *args;
    uint32_t n_args;
    uint32_t grid[3];   // threadgroups, or threads when per_thread is set (the last group partial)
    uint32_t group[3];  // threads per threadgroup
    int per_thread;
    uint32_t shmem;     // bytes
    // When set, the threadgroups are the three uint32_t there as the GPU finds them when the launch
    // starts, written by an earlier dispatch or by the host at a pause before it (one of them zero:
    // nothing runs); grid is then the most they can be, which a timed dispatch is listed under.
    const magma_arg *indirect;
} magma_dispatch;

// Dispatches added to a batch run one after the other, each seeing the writes of the ones before,
// except within a concurrent group (magma_batch_concurrent).
typedef struct magma_batch magma_batch;

// NULL when out of memory.
magma_batch *magma_batch_begin(magma_gpu *gpu);
// Encodes d. Returns 0, or -1 with the reason in err; after a failure the batch only collects
// errors and magma_batch_end runs nothing.
int magma_batch_add(magma_batch *b, const magma_dispatch *d, char *err, size_t err_len);
// The pipeline of kernel (built with no function constants), for magma_dispatch's pipe, and the most
// threads its threadgroup may hold, which its registers set; NULL with the reason in err when it does
// not build. Good as long as the GPU.
const void *magma_batch_pipeline(magma_batch *b, const char *kernel, uint32_t *max_threads, char *err, size_t err_len);
// Commits, waits and frees the batch. Returns 0, or -1 with the first failure in err.
int magma_batch_end(magma_batch *b, char *err, size_t err_len);
// Opens (on) or closes a concurrent group: the dispatches added while it is open, after its first,
// do not wait for the others of the group, as llama.cpp's concurrent encoders let independent nodes
// overlap. Each one still sees every write made before the group, and the first dispatch after the
// group sees the writes of all of them. The caller guarantees that no dispatch of a group reads or
// writes memory another dispatch of the same group writes. A timed batch runs them one after the other.
void magma_batch_concurrent(magma_batch *b, int on);
// The next dispatch, in a group or not, runs beside the one before it: it waits for none, and what
// comes after sees the writes of both. The caller guarantees that neither touches what the other
// writes, and that all the next one reads was written before the last barrier.
void magma_batch_beside(magma_batch *b);
// Whether a concurrent group is open: a launcher that splits one product into independent
// dispatches opens a group of its own only when none is.
int magma_batch_in_group(const magma_batch *b);

// Closes the dispatches added so far into a segment of their own, a command buffer committed
// without waiting, and opens the next one on the same queue: the GPU starts on them while the
// caller encodes the rest, and magma_batch_end_timed gives each segment's GPU time. Segments run in
// commit order, each seeing the writes of the ones before. At most MAGMA_BATCH_MAX_SEGMENTS.
#define MAGMA_BATCH_MAX_SEGMENTS 128
int magma_batch_flush(magma_batch *b, char *err, size_t err_len);
// Commits the batch's last segment without waiting and opens none: the GPU runs it while the caller
// does something else before magma_batch_end, and a dispatch or flush added meanwhile is refused.
int magma_batch_commit(magma_batch *b, char *err, size_t err_len);
// Waits until the GPU has ended every committed segment but the last behind of them, so the caller
// may write what only the earlier ones read while the GPU runs the rest. A segment's failure is
// reported when the batch ends.
void magma_batch_wait(magma_batch *b, uint32_t behind);
// Whether the GPU has ended the last committed segment, so every one: a spin on a fence the batch
// publishes uses it to stop when a failure kept the value from coming. Never blocks.
int magma_batch_settled(magma_batch *b);
// Pauses in a batch, for the CPU to act between two dispatches. A fence is two
// counters in shared memory: at a pause the GPU publishes value and spins until the CPU releases
// value + 1 (magma_fence_release). Once the CPU sees value (magma_fence_reached) the dispatches before
// the pause have run and their writes are visible to it; the dispatches after the pause see what
// the CPU wrote to shared buffers before releasing. The GPU spins in a one-thread kernel rather
// than waiting on an MTLSharedEvent, whose round trip took 122 us on the M1 Pro against the spin's
// 20 (selftest, a dispatch between pauses). The segment holding a pause must be committed
// (magma_batch_flush, or the end) for the GPU to reach it, and the CPU must release every pause the
// GPU reaches, from another thread when the caller blocks in magma_batch_end: an unreleased pause
// keeps a GPU thread spinning and the batch never ends. Values only grow, from 1 after creation or
// a reset up to MAGMA_FENCE_MAX: a pause below the fence's released value is refused.
typedef struct magma_fence magma_fence;
#define MAGMA_FENCE_MAX (UINT32_MAX - 1)
magma_fence *magma_fence_new(magma_gpu *gpu);  // NULL when out of memory
void magma_fence_free(magma_fence *f);
int magma_batch_pause(magma_batch *b, magma_fence *f, uint32_t value, char *err, size_t err_len);
// The pause's two halves, for dispatches the GPU runs while the CPU acts: the GPU
// publishes value at magma_batch_publish and spins at magma_batch_await, the same value, until the
// CPU releases value + 1. Dispatches between them run before the release, so they must read nothing
// the CPU writes for the pause.
int magma_batch_publish(magma_batch *b, magma_fence *f, uint32_t value, char *err, size_t err_len);
int magma_batch_await(magma_batch *b, magma_fence *f, uint32_t value, char *err, size_t err_len);
uint32_t magma_fence_reached(const magma_fence *f);  // the last value the GPU published, 0 at first
void magma_fence_release(magma_fence *f, uint32_t value);
// Both counters back to 0, for one near MAGMA_FENCE_MAX; no batch with a pause on f may be in flight.
void magma_fence_reset(magma_fence *f);

// As magma_batch_end, waiting for every segment; on success writes the number of segments to *n and
// when each one started and ended on the GPU to start[] and end[], in seconds from the first
// segment's start, each holding at least MAGMA_BATCH_MAX_SEGMENTS values. The GPU is idle between
// segments while it takes up the next command buffer, and may lower its clock over those gaps, so
// the segments' times can add up to more than the same work in one command buffer. *clock, unless
// clock is NULL, gets the batch's moments on magma_gpu_now's clock, commit[] for the *n segments.
typedef struct {
    double commit[MAGMA_BATCH_MAX_SEGMENTS];  // each segment's commit, read by the host before it
    double flushed;  // the first magma_batch_flush's return, its next segment open; 0 without one
    double kernel;   // the first segment's arrival at the driver (Metal's kernelStartTime)
    double start;    // its start on the GPU
    double end;      // the last segment's end on the GPU
    double woke;     // the host's return from the waits
} magma_batch_clock;
// Seconds on Metal's host clock, the one of its command buffers' times.
double magma_gpu_now(void);
int magma_batch_end_timed(magma_batch *b, double *start, double *end, uint32_t *n, magma_batch_clock *clock, char *err,
                        size_t err_len);

// GPU time per dispatch. While on, each dispatch gets a compute encoder of its own
// whose start and end the GPU stamps, since Apple GPUs sample their clock only at encoder
// boundaries; the extra encoders lengthen the batch, so the times rank the kernels rather than
// price the step. One batch at a time is timed (a batch begun while another holds the stamps runs
// untimed), of at most MAGMA_TIMING_MAX dispatches, under at most MAGMA_TIMING_KEYS kernel and grid
// pairs. The times add up across turns on and off until magma_gpu_kernel_times reads them. Returns
// 0, or -1 with the reason in err: a timed batch in flight, or a device that cannot stamp encoder
// boundaries.
#define MAGMA_TIMING_MAX 2048
#define MAGMA_TIMING_KEYS 256
#define MAGMA_TIMING_NAME 96  // a kernel's name, its terminator included
typedef struct {
    char kernel[MAGMA_TIMING_NAME];
    uint32_t grid[3];
    uint64_t calls;
    double seconds;  // GPU time summed over the calls
} magma_kernel_time;
int magma_gpu_time_dispatches(magma_gpu *gpu, int on, char *err, size_t err_len);
// The times gathered since the last call into out (MAGMA_TIMING_KEYS entries), one per kernel and
// grid in first-seen order (kernels told apart by name, not by function constants), and clears
// them; *bad gets the dispatches whose stamps were invalid, *ticks_per_second the GPU clock's rate
// measured against magma_gpu_now. Returns 0 with timing never turned on or a timed batch in flight.
// Blocks until 0.1 s has passed since timing was first turned on or last read, the rate's base.
uint32_t magma_gpu_kernel_times(magma_gpu *gpu, magma_kernel_time *out, uint64_t *bad, double *ticks_per_second);

// Runs one kernel over `threads` threads, in groups of 256, and waits for it. The constants, when
// consts_len > 0, bind at index 0 and the buffers at 1 to n_bufs. Returns 0, or -1 with the
// reason in err.
int magma_gpu_run(magma_gpu *gpu, const char *kernel, magma_buf *const *bufs, int n_bufs,
                const void *consts, size_t consts_len, size_t threads, char *err, size_t err_len);

#endif
