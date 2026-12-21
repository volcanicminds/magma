// Machine checks run before the model is loaded.
#ifndef MAGMA_SYSCHECK_H
#define MAGMA_SYSCHECK_H

#include <stddef.h>
#include <stdint.h>

// The Metal working set that the commands loading the whole model without a memory budget need
// (load, ref with the GPU, prefillcheck, kernels, mvtime): Ornith IQ2_S wires about 12.1 GB through
// Metal (weights and KV cache at 32K, measured), and 13312 is the iogpu.wired_limit_mb that holds
// it; the setting goes back to 0, macOS's default, at every reboot. Runs with a budget need no
// floor: the budget stays within the profile's working set, and the profile's within the Mac's. MB
// of 2^20 bytes.
#define MAGMA_WIRED_LIMIT_MIN_MB 13312L

// Reads iogpu.wired_limit_mb; returns -1 with errno set when it cannot be read (inside a sandbox,
// for one).
long magma_wired_limit_mb(void);

// 1 when Metal's working set (bytes, magma_metal_working_set) holds MAGMA_WIRED_LIMIT_MIN_MB,
// whatever iogpu.wired_limit_mb (limit_mb, -1 when unreadable) is: where macOS's default working set
// holds it, the setting is not needed. 0 with the reason and the fix in why.
int magma_wired_limit_ok(long limit_mb, uint64_t working_set, char *why, size_t why_len);

#endif
