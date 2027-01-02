// The monotonic clock and the page size of the system, read in one way by every file.
#pragma once

#include <stdint.h>
#include <time.h>
#include <unistd.h>

static inline double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline uint64_t round_up(uint64_t bytes, uint64_t unit) { return (bytes + unit - 1) / unit * unit; }

// Up to whole pages of the process (16 KiB on Apple silicon), all that Metal wraps.
static inline uint64_t page_up(uint64_t bytes) { return round_up(bytes, (uint64_t)getpagesize()); }
