// The hardware profile: the numbers of this Mac that drive the engine's choices,
// measured once by `magma profile` (hwprobe.h) and read at every start instead of being constants in
// the code; another Mac needs a new profile, not new code. A text file, one "key value" line each
// and '#' comments: every scalar key exactly once, one `read` line per measured block size and
// thread count into one reused buffer (the SSD's rate), one `fill` line per thread count of the
// expert cache's own fill (its read size and rate), one `wait` line per measured GPU idle before a
// commit, and one `cache` line per model `magma recommend` priced on this Mac.
#ifndef MAGMA_PROFILE_H
#define MAGMA_PROFILE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define MAGMA_PROFILE_MAX_READS 32
#define MAGMA_PROFILE_MAX_THREADS 16
#define MAGMA_PROFILE_MAX_WAITS 8
#define MAGMA_PROFILE_MAX_CACHES 16
#define MAGMA_PROFILE_NAME 128  // a model file's name, its terminator included
// The fewest threads whose rate is at least this share of the best rate for the same block size
// (magma_profile_threads): more threads past that point hold memory and cores for little.
#define MAGMA_PROFILE_NEAR 0.95

typedef struct {
    uint64_t block;    // bytes per read
    uint32_t threads;  // reads in flight
    double gbps;       // GB/s of 1e9 bytes, from the SSD, not from memory
    int fresh;         // the expert cache's fill into its new pools (a `fill` line), else reads into one buffer
} magma_profile_read;

// A command buffer's commit to end of wait beyond its GPU time, after the GPU idled idle_ms before
// the commit (a token's encoding, when the forward commits once per token).
typedef struct {
    double idle_ms;
    double ms;
} magma_profile_wait;

// A model's expert cache priced on this Mac by `magma recommend`: the smallest
// cache whose decode keeps MAGMA_RECOMMEND_SHARE of the speed with every expert cached, and the
// smallest that keeps MAGMA_MINIMUM_SHARE, below which the engine warns (budget.h). Bytes of 1e9.
// Also the wired memory the engine held beyond Metal's allocated size while it decoded the model,
// which the budget's fixed part counts: Metal's own figure leaves it out.
typedef struct {
    char name[MAGMA_PROFILE_NAME];  // the model file's name, without its directory
    uint64_t recommended, minimum;
    uint64_t gpu_overhead;  // bytes, 0 allowed
} magma_profile_cache;

typedef struct {
    uint64_t ram_bytes;              // hw.memsize
    uint64_t gpu_max_buffer_bytes;   // Metal's largest buffer
    uint64_t gpu_working_set_bytes;  // Metal's recommended working set
    double pause_us;                 // a fence pause's round trip, the CPU answering at once
    uint32_t n_read;
    magma_profile_read read[MAGMA_PROFILE_MAX_READS];
    uint32_t n_wait;
    magma_profile_wait wait[MAGMA_PROFILE_MAX_WAITS];
    uint32_t n_cache;
    magma_profile_cache cache[MAGMA_PROFILE_MAX_CACHES];
} magma_profile;

// Parses a profile's text. Returns 0, or -1 with the reason (and line) in err: an unknown key, a
// key twice or missing, a value out of range, no read or no wait line, a kind, block and thread
// count twice, an idle time twice, a model's cache twice or with its minimum above its
// recommendation.
int magma_profile_parse(magma_profile *p, const char *text, char *err, size_t err_len);
// Reads and parses the file at path.
int magma_profile_load(magma_profile *p, const char *path, char *err, size_t err_len);
// Writes p to path in the format magma_profile_parse reads, through a temporary file beside it renamed
// over it, so a failure or a kill part way leaves the old file whole; the old file's mode is kept. Needs
// room for both copies. A path that is a link or a directory is refused.
int magma_profile_write(const magma_profile *p, const char *path, char *err, size_t err_len);
// Whether magma_profile_write could write path: a regular file or none there, and a file creatable beside
// it. Checked before a measurement of minutes; a full disk can still fail the write itself.
int magma_profile_writable(const char *path, char *err, size_t err_len);

// Refuses a profile that claims more memory or a larger buffer than this Mac has (the live values):
// one measured on another Mac. Less is allowed: a profile lowered by hand stands for a smaller Mac.
int magma_profile_check(const magma_profile *p, uint64_t ram, uint64_t max_buffer, uint64_t working_set, char *err,
                      size_t err_len);

// The thread count for reads of block bytes, into fresh memory when fresh: the fewest whose
// measured rate is within MAGMA_PROFILE_NEAR of the best for that block, with its rate. -1 with the
// reason in err when the profile measured no such reads.
int magma_profile_threads(const magma_profile *p, uint64_t block, int fresh, uint32_t *threads, double *gbps, char *err,
                        size_t err_len);

// The cache line of the model file at path (its name without the directory), or NULL.
const magma_profile_cache *magma_profile_find_cache(const magma_profile *p, const char *path);
// Adds or replaces the cache line of the model file at path. 0, or -1 with the reason in err: a
// name too long or holding a blank or '#', a minimum above the recommendation, no room left.
int magma_profile_set_cache(magma_profile *p, const char *path, uint64_t recommended, uint64_t minimum,
                          uint64_t gpu_overhead, char *err, size_t err_len);

// One line: memory, buffer limit, working set, the fill's threads and rate, wait and pause.
void magma_profile_print(FILE *out, const char *path, const magma_profile *p, uint64_t fill_block);

#endif
