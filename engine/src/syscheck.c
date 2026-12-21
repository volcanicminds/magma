#include "syscheck.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/sysctl.h>

long magma_wired_limit_mb(void) {
    // The sysctl is an integer whose width is not documented: accept 4 or 8 bytes.
    unsigned char raw[8] = { 0 };
    size_t len = sizeof raw;
    if (sysctlbyname("iogpu.wired_limit_mb", raw, &len, NULL, 0) != 0) return -1;
    if (len == sizeof(int32_t)) {
        int32_t v;
        memcpy(&v, raw, sizeof v);
        return (long)v;
    }
    if (len == sizeof(int64_t)) {
        int64_t v;
        memcpy(&v, raw, sizeof v);
        return (long)v;
    }
    errno = ERANGE;
    return -1;
}

int magma_wired_limit_ok(long limit_mb, uint64_t working_set, char *why, size_t why_len) {
    const uint64_t need = (uint64_t)MAGMA_WIRED_LIMIT_MIN_MB << 20;
    if (working_set >= need) return 1;
    if (working_set == 0)
        snprintf(why, why_len, "no Metal device; run outside any sandbox that hides the GPU");
    else if (limit_mb < 0)
        snprintf(why, why_len,
                 "Metal's working set is %.2f GB, below the %.2f GB that loading the whole model needs, and "
                 "iogpu.wired_limit_mb cannot be read",
                 working_set / 1e9, need / 1e9);
    else
        snprintf(why, why_len,
                 "Metal's working set is %.2f GB, below the %.2f GB that loading the whole model needs "
                 "(iogpu.wired_limit_mb is %ld, 0 for macOS's default, and resets at reboot); "
                 "run: sudo sysctl iogpu.wired_limit_mb=%ld",
                 working_set / 1e9, need / 1e9, limit_mb, MAGMA_WIRED_LIMIT_MIN_MB);
    return 0;
}
