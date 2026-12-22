// Measures the hardware profile (profile.h) on this Mac.
#ifndef MAGMA_HWPROBE_H
#define MAGMA_HWPROBE_H

#include <stddef.h>
#include <stdint.h>

#include "gpu.h"
#include "profile.h"

// hw.memsize in bytes, or 0 with errno set when it cannot be read.
uint64_t magma_ram_bytes(void);
// The share of the Mac's memory, in whole percent, that macOS counts as free now: the kernel's
// memorystatus level, memory_pressure's "System-wide memory free percentage". It counts most of the
// apps' memory as free, since macOS can compress it (about 1.9 GB used against Activity Monitor's
// 5.12 GB at the same moment). 0, or -1 with the reason in err.
int magma_memory_free_percent(unsigned *percent, char *err, size_t err_len);
// The whole system's wired memory now, vm_stat's "wired", from sysctl vm.page_wired_count, which
// answers every call afresh; Metal's buffers are wired while the GPU uses them, and may be unwired
// a second or two after it stops. 0, or -1 with the reason in err.
int magma_wired_bytes(uint64_t *bytes, char *err, size_t err_len);
// Waits until the wired memory is back for a second within 0.2 GB of wired, its value before a process
// or an engine held GBs; 20 seconds at most, as other apps move it too. The next engine measures its
// own memory from the value it finds: right after a run that filled the Mac it is GBs above, then below.
void magma_memory_settle(uint64_t wired);
// Bytes the disk has delivered to this process since its start: the expert reads and the pages of
// every mapping (the n-gram and token tables, the drafter's codebooks), never what the page cache
// served; NAN when the kernel refuses.
double magma_disk_read_bytes(void);

// Fills p: memory and Metal's limits from the system; uncached random
// reads of 256 KiB (about an expert's slice), 1 MiB and MAGMA_FILL_CHUNK bytes on 1 to
// MAGMA_PROFILE_MAX_THREADS threads from the
// model file, skipping pages already in memory, so the rates are the SSD's; the expert cache's
// fill of every routed expert on the same thread counts (about 9.5 GB of Metal memory each time);
// the wait of a command buffer of a token's GPU time (Ornith's 23.5 ms at empty context) after the
// GPU idled 0 to 5 ms; the round trip of a fence pause. Prints each measurement to stdout. Returns
// 0, or -1 with the reason in err.
int magma_hwprobe(magma_gpu *gpu, const char *file, magma_profile *p, char *err, size_t err_len);

// Loads the profile at path for this Mac before any buffer is made: refuses one that claims more
// than this Mac has (magma_profile_check), lowers gpu's buffer limit to the profile's, gives the
// threads for reads of fill_block bytes (magma_profile_threads) and prints the profile to stderr.
// Returns 0, or -1 with the reason in err.
int magma_profile_use(magma_gpu *gpu, const char *path, uint64_t fill_block, magma_profile *p, uint32_t *fill_threads,
                    char *err, size_t err_len);

#endif
