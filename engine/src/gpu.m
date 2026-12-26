#import <Foundation/Foundation.h>
#import <IOKit/pwr_mgt/IOPMLib.h>
#import <Metal/Metal.h>

#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gpu.h"

// A compiled pipeline by kernel name and function constants (pipeline()). The table is open
// addressing, found by a hash of both and compared in full, so a dispatch makes no object to find
// its pipeline: a text key and a dictionary cost 3.2 us a dispatch with 6 constants.
typedef struct {
    uint64_t hash;
    char *kernel;  // owned; NULL in an empty entry
    magma_fc *fc;  // owned copy of the n_fc constants
    uint32_t n_fc;
    void *pso;     // id<MTLComputePipelineState>, retained
} pipe_entry;

// The table's first size, a power of two; it doubles before passing half full. Small on purpose:
// every open grows it a few times, so the growth runs wherever the engine does.
#define PIPES_FIRST 16

// Objective-C objects are kept in plain C structs as retained bridged pointers, so the C side
// never sees Objective-C types; every retain here has its CFRelease in the matching free.
struct magma_gpu {
    void *device;     // id<MTLDevice>
    void *queue;      // id<MTLCommandQueue>
    void *library;    // id<MTLLibrary>
    pipe_entry *pipes;            // pipes_cap entries, at most half of them used
    uint32_t pipes_cap, n_pipes;
    uint64_t max_shmem;           // the device's maxThreadgroupMemoryLength
    // id<MTLResidencySet> holding every buffer, attached to the queue, as llama.cpp keeps its
    // buffers: committed and its residency requested at the next batch after a change. Without it
    // Metal makes each command buffer's buffers resident when it starts, and a buffer over the
    // file's mapping whose pages were reclaimed in between is read in again first.
    // Under memory pressure the same happens to the expert cache: decode stalls by 17 to 36 ms a
    // step, spent in the kernel on page faults.
    void *rset;
    int rset_dirty;
    char name[128];
    uint64_t waits;   // waitUntilCompleted calls
    uint64_t dispatches;  // dispatches encoded
    uint64_t max_buffer;  // the device's largest buffer, or the profile's lower limit (magma_gpu_limit_buffer)
    // Dispatch timing (magma_gpu_time_dispatches): the stamps while on, else NULL, and the GPU clock
    // read against magma_gpu_now at the last calibration, to convert its ticks to seconds.
    void *stamps;  // id<MTLCounterSampleBuffer>, 2 samples per dispatch
    // id<MTLFence> while stamps are: each timed encoder waits for the one before (magma_batch_add)
    void *order;
    int stamps_busy;  // a batch in flight holds them
    double stamp_now0;
    uint64_t stamp_gpu0;
    magma_kernel_time times[MAGMA_TIMING_KEYS];  // seconds left at 0 until magma_gpu_kernel_times
    uint64_t ticks[MAGMA_TIMING_KEYS];
    uint32_t n_times;
    uint64_t bad_stamps;
};

struct magma_buf {
    magma_gpu *gpu;
    void *buffer;  // id<MTLBuffer>
    void *ptr;     // its contents, fixed for its life
    size_t len;
};

struct magma_batch {
    magma_gpu *gpu;
    void *cb;   // id<MTLCommandBuffer>, NULL after a failed magma_batch_flush
    void *enc;  // id<MTLComputeCommandEncoder>, likewise
    void *done[MAGMA_BATCH_MAX_SEGMENTS];  // segments committed by magma_batch_flush, in order
    uint32_t n_done;
    double commit[MAGMA_BATCH_MAX_SEGMENTS], flushed;  // magma_batch_clock's, on magma_gpu_now's clock
    int failed;
    char err[512];
    int timed;  // holds the GPU's stamps: a dispatch per encoder
    int group;            // a concurrent group is open (magma_batch_concurrent)
    uint32_t in_group;    // dispatches added since it opened
    int beside;           // the next dispatch takes no barrier (magma_batch_beside)
    uint32_t enc_n;       // dispatches in the current encoder
    uint32_t n_timed;
    uint16_t key[MAGMA_TIMING_MAX];  // each timed dispatch's entry in the GPU's times
};

#define MAX_ARGS 30  // Metal binds buffers at indices 0 to 30; index 0 holds the constants

static void set_err(char *err, size_t err_len, NSString *msg) {
    if (err && err_len) snprintf(err, err_len, "%s", msg.UTF8String);
}

magma_gpu *magma_gpu_open(const char *kernel_dir, char *err, size_t err_len) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            set_err(err, err_len, @"no Metal device (a sandbox hides it)");
            return NULL;
        }
        NSString *dir = [NSString stringWithUTF8String:kernel_dir];
        NSError *e = nil;
        NSArray<NSString *> *names = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:&e];
        if (!names) {
            set_err(err, err_len, [NSString stringWithFormat:@"cannot list %@: %@", dir, e.localizedDescription]);
            return NULL;
        }
        // Headers first: they hold what the kernels and the C side share (tables, argument layouts),
        // and the runtime compiler has no include path to find them by.
        NSArray<NSString *> *sorted = [names sortedArrayUsingSelector:@selector(compare:)];
        NSMutableString *source = [NSMutableString string];
        NSUInteger n_metal = 0;
        for (NSString *ext in @[ @"h", @"metal" ]) {
            for (NSString *name in sorted) {
                if (![name.pathExtension isEqualToString:ext]) continue;
                NSString *path = [dir stringByAppendingPathComponent:name];
                NSString *text = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&e];
                if (!text) {
                    set_err(err, err_len, [NSString stringWithFormat:@"cannot read %@: %@", path, e.localizedDescription]);
                    return NULL;
                }
                [source appendFormat:@"// file %@\n%@\n", name, text];
                n_metal += [ext isEqualToString:@"metal"];
            }
        }
        if (n_metal == 0) {
            set_err(err, err_len, [NSString stringWithFormat:@"no .metal files in %@", dir]);
            return NULL;
        }
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&e];
        if (!library) {
            set_err(err, err_len, [NSString stringWithFormat:@"kernel compile failed: %@", e.localizedDescription]);
            return NULL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.label = @"magma";
        id<MTLResidencySet> rset = [device newResidencySetWithDescriptor:desc error:&e];
        magma_gpu *gpu = calloc(1, sizeof *gpu);
        pipe_entry *pipes = calloc(PIPES_FIRST, sizeof *pipes);
        if (!queue || !rset || !gpu || !pipes) {
            free(gpu);
            free(pipes);
            set_err(err, err_len,
                    rset ? @"out of memory creating the command queue"
                         : [NSString stringWithFormat:@"cannot create the residency set: %@", e.localizedDescription]);
            return NULL;
        }
        [queue addResidencySet:rset];
        gpu->device = (__bridge_retained void *)device;
        gpu->queue = (__bridge_retained void *)queue;
        gpu->rset = (__bridge_retained void *)rset;
        gpu->library = (__bridge_retained void *)library;
        gpu->pipes = pipes;
        gpu->pipes_cap = PIPES_FIRST;
        gpu->max_shmem = device.maxThreadgroupMemoryLength;
        snprintf(gpu->name, sizeof gpu->name, "%s", device.name.UTF8String);
        gpu->max_buffer = device.maxBufferLength;
        return gpu;
    }
}

void magma_gpu_close(magma_gpu *gpu) {
    if (!gpu) return;
    if (gpu->stamps) CFRelease(gpu->stamps);
    if (gpu->order) CFRelease(gpu->order);
    for (uint32_t i = 0; i < gpu->pipes_cap; i++) {
        pipe_entry *p = &gpu->pipes[i];
        if (!p->kernel) continue;
        CFRelease(p->pso);
        free(p->kernel);
        free(p->fc);
    }
    free(gpu->pipes);
    CFRelease(gpu->library);
    id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)gpu->rset;
    [(__bridge id<MTLCommandQueue>)gpu->queue removeResidencySet:rset];
    [rset endResidency];
    CFRelease(gpu->rset);
    CFRelease(gpu->queue);
    CFRelease(gpu->device);
    free(gpu);
}

const char *magma_gpu_name(const magma_gpu *gpu) { return gpu->name; }

int magma_thermal_state(void) {
    const char *planted = getenv("MAGMA_THERMAL_FILE");
    if (!planted) return (int)[[NSProcessInfo processInfo] thermalState];
    FILE *f = fopen(planted, "r");
    const int c = f ? fgetc(f) : EOF;
    if (f) fclose(f);
    return c >= '0' && c <= '3' ? c - '0' : -1;
}

int magma_thermal_cool(int state) { return state == 0 || state == 1; }

static IOPMAssertionID awake_id = kIOPMNullAssertionID;

int magma_awake_begin(const char *why, char *err, size_t err_len) {
    if (awake_id != kIOPMNullAssertionID) return 0;
    CFStringRef name = CFStringCreateWithCString(NULL, why, kCFStringEncodingUTF8);
    const IOReturn rc = name ? IOPMAssertionCreateWithName(kIOPMAssertPreventUserIdleSystemSleep, kIOPMAssertionLevelOn,
                                                           name, &awake_id)
                             : kIOReturnNoMemory;
    if (name) CFRelease(name);
    if (rc == kIOReturnSuccess) return 0;
    awake_id = kIOPMNullAssertionID;
    snprintf(err, err_len, "no power assertion (IOKit 0x%x)", (unsigned)rc);
    return -1;
}

void magma_awake_end(void) {
    if (awake_id == kIOPMNullAssertionID) return;
    IOPMAssertionRelease(awake_id);
    awake_id = kIOPMNullAssertionID;
}

int magma_awake_held(void) {
    CFDictionaryRef by_pid = NULL;
    if (IOPMCopyAssertionsByProcess(&by_pid) != kIOReturnSuccess || !by_pid) return 0;
    const int pid = (int)getpid();
    CFNumberRef key = CFNumberCreate(NULL, kCFNumberIntType, &pid);
    const CFArrayRef mine = key ? CFDictionaryGetValue(by_pid, key) : NULL;
    const int held = mine && CFArrayGetCount(mine) > 0;
    if (key) CFRelease(key);
    CFRelease(by_pid);
    return held;
}

const char *magma_thermal_name(int state) {
    switch (state) {
        case NSProcessInfoThermalStateNominal: return "nominal";
        case NSProcessInfoThermalStateFair: return "fair";
        case NSProcessInfoThermalStateSerious: return "serious";
        case NSProcessInfoThermalStateCritical: return "critical";
        default: return NULL;
    }
}

uint64_t magma_gpu_waits(const magma_gpu *gpu) { return gpu->waits; }

uint64_t magma_gpu_dispatches(const magma_gpu *gpu) { return gpu->dispatches; }

uint64_t magma_gpu_working_set(const magma_gpu *gpu) {
    return ((__bridge id<MTLDevice>)gpu->device).recommendedMaxWorkingSetSize;
}

uint64_t magma_metal_working_set(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device ? device.recommendedMaxWorkingSetSize : 0;
    }
}

uint64_t magma_gpu_allocated(const magma_gpu *gpu) {
    return ((__bridge id<MTLDevice>)gpu->device).currentAllocatedSize;
}

static magma_buf *buf_keep(magma_gpu *gpu, id<MTLBuffer> b, size_t bytes) {
    if (!b) return NULL;
    magma_buf *buf = calloc(1, sizeof *buf);
    if (!buf) return NULL;
    [(__bridge id<MTLResidencySet>)gpu->rset addAllocation:b];
    gpu->rset_dirty = 1;
    buf->gpu = gpu;
    buf->buffer = (__bridge_retained void *)b;
    buf->ptr = b.contents;
    buf->len = bytes;
    return buf;
}

magma_buf *magma_buf_new(magma_gpu *gpu, size_t bytes) {
    // A pool as in magma_buf_wrap, for the same reason: a buffer freed during the run would
    // otherwise outlive its magma_buf_free (0.07 GB of Metal's after the open).
    @autoreleasepool {
        return buf_keep(gpu,
                        [(__bridge id<MTLDevice>)gpu->device newBufferWithLength:bytes
                                                                         options:MTLResourceStorageModeShared],
                        bytes);
    }
}

uint64_t magma_gpu_max_buffer(const magma_gpu *gpu) { return gpu->max_buffer; }

int magma_gpu_limit_buffer(magma_gpu *gpu, uint64_t bytes) {
    if (bytes == 0 || bytes > ((__bridge id<MTLDevice>)gpu->device).maxBufferLength) return -1;
    gpu->max_buffer = bytes;
    return 0;
}

magma_buf *magma_buf_wrap(magma_gpu *gpu, const void *ptr, size_t bytes) {
    // The pool here and in magma_buf_free: callers in C have none, and what Metal autoreleases
    // around a buffer would keep it, and its hold on the memory, for the life of the process.
    @autoreleasepool {
        return buf_keep(gpu,
                        [(__bridge id<MTLDevice>)gpu->device newBufferWithBytesNoCopy:(void *)ptr
                                                                               length:bytes
                                                                              options:MTLResourceStorageModeShared
                                                                          deallocator:nil],
                        bytes);
    }
}

void *magma_buf_ptr(magma_buf *buf) { return buf->ptr; }

size_t magma_buf_len(const magma_buf *buf) { return buf->len; }

long magma_buf_retains(magma_buf *buf) { return CFGetRetainCount(buf->buffer); }

void magma_buf_free(magma_buf *buf) {
    if (!buf) return;
    @autoreleasepool {
        [(__bridge id<MTLResidencySet>)buf->gpu->rset removeAllocation:(__bridge id<MTLBuffer>)buf->buffer];
        buf->gpu->rset_dirty = 1;
        CFRelease(buf->buffer);
    }
    free(buf);
}

// FNV-1a over the name's bytes and the constants' fields, then splitmix64's finalizer, so the
// table's index (the low bits) depends on every bit of a constant's value.
static uint64_t pipe_hash(const char *kernel, const magma_fc *fc, uint32_t n_fc) {
    uint64_t h = 1469598103934665603ull;
    for (const unsigned char *p = (const unsigned char *)kernel; *p; p++) h = (h ^ *p) * 1099511628211ull;
    for (uint32_t i = 0; i < n_fc; i++) {
        const uint32_t w[3] = {fc[i].index, (uint32_t)fc[i].type, (uint32_t)fc[i].value};
        for (int j = 0; j < 3; j++) h = (h ^ w[j]) * 1099511628211ull;
    }
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}

// The entry holding kernel with these constants, or the empty one where it would go.
static pipe_entry *pipe_find(const magma_gpu *gpu, uint64_t h, const char *kernel, const magma_fc *fc,
                             uint32_t n_fc) {
    const uint32_t mask = gpu->pipes_cap - 1;
    for (uint32_t i = (uint32_t)h & mask;; i = (i + 1) & mask) {
        pipe_entry *p = &gpu->pipes[i];
        if (!p->kernel) return p;
        if (p->hash != h || p->n_fc != n_fc || strcmp(p->kernel, kernel)) continue;
        uint32_t j = 0;
        while (j < n_fc && p->fc[j].index == fc[j].index && p->fc[j].type == fc[j].type && p->fc[j].value == fc[j].value)
            j++;
        if (j == n_fc) return p;
    }
}

// Room for one more entry with the table at most half full; 0, or -1 when out of memory.
static int pipes_room(magma_gpu *gpu) {
    if ((uint64_t)(gpu->n_pipes + 1) * 2 <= gpu->pipes_cap) return 0;
    // Guard: past 2^30 entries the doubled size would not fit the uint32_t index.
    if (gpu->pipes_cap >= (1u << 30)) return -1;
    magma_gpu grown = *gpu;
    grown.pipes_cap = gpu->pipes_cap * 2;
    grown.pipes = calloc(grown.pipes_cap, sizeof *grown.pipes);
    if (!grown.pipes) return -1;
    for (uint32_t i = 0; i < gpu->pipes_cap; i++) {
        const pipe_entry *p = &gpu->pipes[i];
        if (p->kernel) *pipe_find(&grown, p->hash, p->kernel, p->fc, p->n_fc) = *p;
    }
    free(gpu->pipes);
    gpu->pipes = grown.pipes;
    gpu->pipes_cap = grown.pipes_cap;
    return 0;
}

static id<MTLComputePipelineState> pipeline(magma_gpu *gpu, const char *kernel, const magma_fc *fc, uint32_t n_fc,
                                            char *err, size_t err_len) {
    const uint64_t h = pipe_hash(kernel, fc, n_fc);
    const pipe_entry *found = pipe_find(gpu, h, kernel, fc, n_fc);
    if (found->kernel) return (__bridge id<MTLComputePipelineState>)found->pso;
    NSString *name = [NSString stringWithUTF8String:kernel];
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    for (uint32_t i = 0; i < n_fc; i++) {
        switch (fc[i].type) {
        case MAGMA_FC_SHORT: {
            // Guard: a value outside int16_t would be cut silently.
            if (fc[i].value < INT16_MIN || fc[i].value > INT16_MAX) {
                set_err(err, err_len, [NSString stringWithFormat:@"%@: constant %u out of range", name, fc[i].index]);
                return nil;
            }
            const int16_t v = (int16_t)fc[i].value;
            [values setConstantValue:&v type:MTLDataTypeShort atIndex:fc[i].index];
            break;
        }
        case MAGMA_FC_BOOL: {
            if (fc[i].value != 0 && fc[i].value != 1) {
                set_err(err, err_len, [NSString stringWithFormat:@"%@: constant %u is not 0 or 1", name, fc[i].index]);
                return nil;
            }
            const bool v = fc[i].value != 0;
            [values setConstantValue:&v type:MTLDataTypeBool atIndex:fc[i].index];
            break;
        }
        case MAGMA_FC_INT: {
            const int32_t v = fc[i].value;
            [values setConstantValue:&v type:MTLDataTypeInt atIndex:fc[i].index];
            break;
        }
        default:
            set_err(err, err_len, [NSString stringWithFormat:@"%@: constant %u of unknown type", name, fc[i].index]);
            return nil;
        }
    }
    NSError *e = nil;
    id<MTLFunction> fn = n_fc ? [(__bridge id<MTLLibrary>)gpu->library newFunctionWithName:name constantValues:values error:&e]
                              : [(__bridge id<MTLLibrary>)gpu->library newFunctionWithName:name];
    if (!fn) {
        set_err(err, err_len, e ? [NSString stringWithFormat:@"kernel %@: %@", name, e.localizedDescription]
                                : [NSString stringWithFormat:@"no kernel named %@", name]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [(__bridge id<MTLDevice>)gpu->device newComputePipelineStateWithFunction:fn error:&e];
    if (!pso) {
        set_err(err, err_len, [NSString stringWithFormat:@"pipeline for %@ failed: %@", name, e.localizedDescription]);
        return nil;
    }
    char *kernel_copy = strdup(kernel);
    magma_fc *fc_copy = n_fc ? malloc(n_fc * sizeof *fc_copy) : NULL;
    if (!kernel_copy || (n_fc && !fc_copy) || pipes_room(gpu) != 0) {
        free(kernel_copy);
        free(fc_copy);
        set_err(err, err_len, [NSString stringWithFormat:@"%@: out of memory for the pipeline table", name]);
        return nil;
    }
    if (n_fc) memcpy(fc_copy, fc, n_fc * sizeof *fc_copy);
    *pipe_find(gpu, h, kernel, fc, n_fc) =
        (pipe_entry){h, kernel_copy, fc_copy, n_fc, (__bridge_retained void *)pso};
    gpu->n_pipes++;
    return pso;
}

void magma_gpu_settle(magma_gpu *gpu) {
    if (!gpu->rset_dirty) return;
    @autoreleasepool {
        id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)gpu->rset;
        [rset commit];
        [rset requestResidency];
    }
    gpu->rset_dirty = 0;
}

magma_batch *magma_batch_begin(magma_gpu *gpu) {
    @autoreleasepool {
        magma_batch *b = calloc(1, sizeof *b);
        if (!b) return NULL;
        magma_gpu_settle(gpu);
        id<MTLCommandBuffer> cb = [(__bridge id<MTLCommandQueue>)gpu->queue commandBuffer];
        // Concurrent, with a barrier before every dispatch but those inside a concurrent group after its
        // first (magma_batch_add). A timed batch opens a serial encoder per dispatch instead.
        b->timed = gpu->stamps && !gpu->stamps_busy;
        id<MTLComputeCommandEncoder> enc =
            b->timed ? nil : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!cb || (!b->timed && !enc)) {
            free(b);
            return NULL;
        }
        if (b->timed) gpu->stamps_busy = 1;
        b->gpu = gpu;
        b->cb = (__bridge_retained void *)cb;
        b->enc = (__bridge_retained void *)enc;
        return b;
    }
}

static int fail(magma_batch *b, char *err, size_t err_len, NSString *msg) {
    if (!b->failed) snprintf(b->err, sizeof b->err, "%s", msg.UTF8String);
    b->failed = 1;
    set_err(err, err_len, msg);
    return -1;
}

// The entry of d's kernel and grid in gpu's times, added when new; -1 for a name too long or a
// full table.
static int time_key(magma_gpu *gpu, const magma_dispatch *d) {
    if (strlen(d->kernel) >= MAGMA_TIMING_NAME) return -1;
    for (uint32_t i = 0; i < gpu->n_times; i++) {
        const magma_kernel_time *t = &gpu->times[i];
        if (!memcmp(t->grid, d->grid, sizeof t->grid) && !strcmp(t->kernel, d->kernel)) return (int)i;
    }
    if (gpu->n_times == MAGMA_TIMING_KEYS) return -1;
    magma_kernel_time *t = &gpu->times[gpu->n_times];
    memset(t, 0, sizeof *t);
    snprintf(t->kernel, sizeof t->kernel, "%s", d->kernel);
    memcpy(t->grid, d->grid, sizeof t->grid);
    gpu->ticks[gpu->n_times] = 0;
    return (int)gpu->n_times++;
}

int magma_gpu_time_dispatches(magma_gpu *gpu, int on, char *err, size_t err_len) {
    @autoreleasepool {
        if (gpu->stamps_busy) {
            set_err(err, err_len, @"a timed batch is in flight");
            return -1;
        }
        if (!on) {
            if (gpu->stamps) CFRelease(gpu->stamps);
            if (gpu->order) CFRelease(gpu->order);
            gpu->stamps = NULL;
            gpu->order = NULL;
            return 0;
        }
        if (gpu->stamps) return 0;
        id<MTLDevice> device = (__bridge id<MTLDevice>)gpu->device;
        id<MTLCounterSet> set = nil;
        for (id<MTLCounterSet> s in device.counterSets)
            if ([s.name isEqualToString:MTLCommonCounterSetTimestamp]) set = s;
        if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary] || !set) {
            set_err(err, err_len, @"the device cannot stamp its encoders' boundaries");
            return -1;
        }
        MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
        desc.counterSet = set;
        desc.storageMode = MTLStorageModeShared;
        desc.sampleCount = 2 * MAGMA_TIMING_MAX;
        desc.label = @"magma dispatch timing";
        NSError *e = nil;
        id<MTLCounterSampleBuffer> stamps = [device newCounterSampleBufferWithDescriptor:desc error:&e];
        if (!stamps) {
            set_err(err, err_len, [NSString stringWithFormat:@"cannot create the stamps: %@", e.localizedDescription]);
            return -1;
        }
        id<MTLFence> order = [device newFence];
        if (!order) {
            set_err(err, err_len, @"no fence to order the timed encoders");
            return -1;
        }
        gpu->stamps = (__bridge_retained void *)stamps;
        gpu->order = (__bridge_retained void *)order;
        if (gpu->stamp_now0 == 0) {  // the first time on; later the reads recalibrate
            MTLTimestamp cpu = 0, g = 0;
            [device sampleTimestamps:&cpu gpuTimestamp:&g];
            gpu->stamp_now0 = magma_gpu_now();
            gpu->stamp_gpu0 = g;
        }
        return 0;
    }
}

uint32_t magma_gpu_kernel_times(magma_gpu *gpu, magma_kernel_time *out, uint64_t *bad, double *ticks_per_second) {
    @autoreleasepool {
        *bad = 0;
        *ticks_per_second = 0;
        if (gpu->stamp_now0 == 0 || gpu->stamps_busy) return 0;
        // The rate comes from two readings of both clocks; 0.1 s apart at least, it is off by the
        // readings' microseconds over that interval.
        while (magma_gpu_now() - gpu->stamp_now0 < 0.1) usleep(10000);
        MTLTimestamp cpu = 0, g = 0;
        [(__bridge id<MTLDevice>)gpu->device sampleTimestamps:&cpu gpuTimestamp:&g];
        const double now = magma_gpu_now();
        if (g <= gpu->stamp_gpu0) return 0;
        const double rate = (double)(g - gpu->stamp_gpu0) / (now - gpu->stamp_now0);
        const uint32_t n = gpu->n_times;
        for (uint32_t i = 0; i < n; i++) {
            out[i] = gpu->times[i];
            out[i].seconds = (double)gpu->ticks[i] / rate;
        }
        *bad = gpu->bad_stamps;
        *ticks_per_second = rate;
        gpu->n_times = 0;
        gpu->bad_stamps = 0;
        gpu->stamp_now0 = now;
        gpu->stamp_gpu0 = g;
        return n;
    }
}

uint32_t magma_batch_max_threads(magma_batch *b, const char *kernel, char *err, size_t err_len) {
    @autoreleasepool {
        id<MTLComputePipelineState> pso = pipeline(b->gpu, kernel, NULL, 0, err, err_len);
        return pso ? (uint32_t)pso.maxTotalThreadsPerThreadgroup : 0;
    }
}

int magma_batch_add(magma_batch *b, const magma_dispatch *d, char *err, size_t err_len) {
    @autoreleasepool {
        if (b->failed) return fail(b, err, err_len, [NSString stringWithFormat:@"%s: batch already failed", d->kernel]);
        if (!b->cb) return fail(b, err, err_len, [NSString stringWithFormat:@"%s: batch already committed", d->kernel]);
        // The messages below name the kernel with %s: a dispatch that passes makes no string.
        const char *k = d->kernel;
        // Guards: each limit below is one Metal enforces by aborting the process, or a read outside a
        // buffer that the GPU would not report.
        if (d->consts_len > 4096 || (d->consts_len && !d->consts))
            return fail(b, err, err_len, [NSString stringWithFormat:@"%s: constants missing or above 4 KiB", k]);
        if (d->n_args > MAX_ARGS || (d->n_args && !d->args))
            return fail(b, err, err_len, [NSString stringWithFormat:@"%s: more than %d arguments", k, MAX_ARGS]);
        for (uint32_t i = 0; i < d->n_args; i++)
            if (!d->args[i].buf || d->args[i].offset >= d->args[i].buf->len)
                return fail(b, err, err_len, [NSString stringWithFormat:@"%s: argument %u outside its buffer", k, i]);
        if (d->indirect && (!d->indirect->buf || d->indirect->offset % 4 ||
                            d->indirect->offset + sizeof(MTLDispatchThreadgroupsIndirectArguments) > d->indirect->buf->len ||
                            d->per_thread))
            return fail(b, err, err_len, [NSString stringWithFormat:@"%s: indirect threadgroups outside their buffer", k]);
        if (d->shmem % 16 || d->shmem > b->gpu->max_shmem)
            return fail(b, err, err_len, [NSString stringWithFormat:@"%s: threadgroup memory %u not a multiple of 16 "
                                                                    "or above the device's %llu", k, d->shmem,
                                                                    (unsigned long long)b->gpu->max_shmem]);
        char perr[512];
        id<MTLComputePipelineState> pso = pipeline(b->gpu, d->kernel, d->fc, d->n_fc, perr, sizeof perr);
        if (!pso) return fail(b, err, err_len, [NSString stringWithUTF8String:perr]);
        const uint64_t threads = (uint64_t)d->group[0] * d->group[1] * d->group[2];
        if (threads == 0 || threads > pso.maxTotalThreadsPerThreadgroup || !d->grid[0] || !d->grid[1] || !d->grid[2])
            return fail(b, err, err_len, [NSString stringWithFormat:@"%s: empty grid, or %llu threads per group above "
                                                                    "the pipeline's %lu", k, threads,
                                                                    (unsigned long)pso.maxTotalThreadsPerThreadgroup]);
        if (b->timed) {
            if (b->n_timed == MAGMA_TIMING_MAX)
                return fail(b, err, err_len, [NSString stringWithFormat:@"%s: more than %d timed dispatches in a batch",
                                                                        k, MAGMA_TIMING_MAX]);
            const int key = time_key(b->gpu, d);
            if (key < 0)
                return fail(b, err, err_len, [NSString stringWithFormat:@"%s: name above %d bytes, or more than %d "
                                                                        "kernel and grid pairs timed", k,
                                                                        MAGMA_TIMING_NAME - 1, MAGMA_TIMING_KEYS]);
            [(__bridge_transfer id<MTLComputeCommandEncoder>)b->enc endEncoding];  // nil before the first
            b->enc = NULL;
            MTLComputePassDescriptor *pass = [MTLComputePassDescriptor computePassDescriptor];
            pass.dispatchType = MTLDispatchTypeSerial;
            MTLComputePassSampleBufferAttachmentDescriptor *at = pass.sampleBufferAttachments[0];
            at.sampleBuffer = (__bridge id<MTLCounterSampleBuffer>)b->gpu->stamps;
            at.startOfEncoderSampleIndex = 2 * b->n_timed;
            at.endOfEncoderSampleIndex = 2 * b->n_timed + 1;
            id<MTLComputeCommandEncoder> timed = [(__bridge id<MTLCommandBuffer>)b->cb computeCommandEncoderWithDescriptor:pass];
            if (!timed) return fail(b, err, err_len, [NSString stringWithFormat:@"%s: no encoder to time it", k]);
            // Metal orders encoders only where they share a buffer, so the pause's halves, which bind
            // the fence's alone, ran beside the dispatches around them: the service read the route
            // before moe_route wrote it. The fence gives the plain batch's order.
            [timed waitForFence:(__bridge id<MTLFence>)b->gpu->order];
            b->enc = (__bridge_retained void *)timed;
            b->key[b->n_timed++] = (uint16_t)key;
        }
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)b->enc;
        // The barrier makes the dispatch wait for, and see the writes of, every one before it in the
        // encoder; inside a concurrent group only the first one waits.
        if (!b->timed && b->enc_n > 0 && !(b->group && b->in_group > 0) && !b->beside)
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        b->beside = 0;
        b->enc_n++;
        if (b->group) b->in_group++;
        [enc setComputePipelineState:pso];
        if (d->consts_len) [enc setBytes:d->consts length:d->consts_len atIndex:0];
        for (uint32_t i = 0; i < d->n_args; i++)
            [enc setBuffer:(__bridge id<MTLBuffer>)d->args[i].buf->buffer offset:d->args[i].offset atIndex:i + 1];
        if (d->shmem) [enc setThreadgroupMemoryLength:d->shmem atIndex:0];
        const MTLSize grid = MTLSizeMake(d->grid[0], d->grid[1], d->grid[2]);
        const MTLSize group = MTLSizeMake(d->group[0], d->group[1], d->group[2]);
        if (d->indirect)
            [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>)d->indirect->buf->buffer
                                   indirectBufferOffset:d->indirect->offset
                                  threadsPerThreadgroup:group];
        else if (d->per_thread)
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
        else
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
        if (b->timed) [enc updateFence:(__bridge id<MTLFence>)b->gpu->order];  // the next encoder waits for it
        b->gpu->dispatches++;
        return 0;
    }
}

void magma_batch_concurrent(magma_batch *b, int on) {
    b->group = on != 0;
    b->in_group = 0;
}

void magma_batch_beside(magma_batch *b) { b->beside = 1; }

int magma_batch_in_group(const magma_batch *b) { return b->group; }

int magma_batch_flush(magma_batch *b, char *err, size_t err_len) {
    @autoreleasepool {
        if (b->failed) return fail(b, err, err_len, @"flush: batch already failed");
        if (!b->cb) return fail(b, err, err_len, @"flush: batch already committed");
        // One slot stays free for the last segment, committed by magma_batch_commit or the end.
        if (b->n_done + 1 >= MAGMA_BATCH_MAX_SEGMENTS)
            return fail(b, err, err_len,
                        [NSString stringWithFormat:@"more than %d segments in a batch", MAGMA_BATCH_MAX_SEGMENTS]);
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)b->cb;
        id<MTLComputeCommandEncoder> enc = (__bridge_transfer id<MTLComputeCommandEncoder>)b->enc;
        [enc endEncoding];
        b->commit[b->n_done] = magma_gpu_now();
        [cb commit];
        b->done[b->n_done++] = (__bridge_retained void *)cb;
        id<MTLCommandBuffer> next = [(__bridge id<MTLCommandQueue>)b->gpu->queue commandBuffer];
        id<MTLComputeCommandEncoder> next_enc =
            b->timed ? nil : [next computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        b->enc_n = 0;  // a new command buffer runs after the one before: no barrier needed at its start
        b->cb = next ? (__bridge_retained void *)next : NULL;
        b->enc = next_enc ? (__bridge_retained void *)next_enc : NULL;
        if (!next || (!b->timed && !next_enc))
            return fail(b, err, err_len, @"flush: no command buffer for the next segment");
        if (b->n_done == 1) b->flushed = magma_gpu_now();
        return 0;
    }
}

int magma_batch_commit(magma_batch *b, char *err, size_t err_len) {
    @autoreleasepool {
        if (b->failed) return fail(b, err, err_len, @"commit: batch already failed");
        if (!b->cb) return 0;
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)b->cb;
        id<MTLComputeCommandEncoder> enc = (__bridge_transfer id<MTLComputeCommandEncoder>)b->enc;
        b->cb = NULL;
        b->enc = NULL;
        [enc endEncoding];
        b->commit[b->n_done] = magma_gpu_now();
        [cb commit];
        b->done[b->n_done++] = (__bridge_retained void *)cb;
        return 0;
    }
}

void magma_batch_wait(magma_batch *b, uint32_t behind) {
    @autoreleasepool {
        if (b->n_done <= behind) return;
        // The queue runs its command buffers in commit order: once this one has ended, so have the
        // ones before it.
        id<MTLCommandBuffer> s = (__bridge id<MTLCommandBuffer>)b->done[b->n_done - behind - 1];
        if (s.status != MTLCommandBufferStatusCompleted && s.status != MTLCommandBufferStatusError) b->gpu->waits++;
        [s waitUntilCompleted];
    }
}

int magma_batch_settled(magma_batch *b) {
    @autoreleasepool {
        if (b->n_done == 0) return 1;
        const MTLCommandBufferStatus st = ((__bridge id<MTLCommandBuffer>)b->done[b->n_done - 1]).status;
        return st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError;
    }
}

// The counters sit a 128-byte cache line apart, so the GPU's spin on the released one does not
// share a line with the one it publishes. magma_fence_publish and magma_fence_wait in ops.metal use
// the same indices.
enum { FENCE_REACHED = 0, FENCE_RELEASED = 32, FENCE_BYTES = 256 };

struct magma_fence {
    magma_buf *buf;
};

magma_fence *magma_fence_new(magma_gpu *gpu) {
    magma_fence *f = calloc(1, sizeof *f);
    if (f) f->buf = magma_buf_new(gpu, FENCE_BYTES);
    if (!f || !f->buf) {
        free(f);
        return NULL;
    }
    magma_fence_reset(f);
    return f;
}

void magma_fence_free(magma_fence *f) {
    if (!f) return;
    magma_buf_free(f->buf);
    free(f);
}

static uint32_t *fence_words(const magma_fence *f) { return magma_buf_ptr(f->buf); }

uint32_t magma_fence_reached(const magma_fence *f) {
    return __atomic_load_n(&fence_words(f)[FENCE_REACHED], __ATOMIC_ACQUIRE);
}

void magma_fence_release(magma_fence *f, uint32_t value) {
    __atomic_store_n(&fence_words(f)[FENCE_RELEASED], value, __ATOMIC_RELEASE);
}

void magma_fence_reset(magma_fence *f) {
    __atomic_store_n(&fence_words(f)[FENCE_REACHED], 0, __ATOMIC_RELAXED);
    __atomic_store_n(&fence_words(f)[FENCE_RELEASED], 0, __ATOMIC_RELEASE);
}

// A pause's half: the publish of value, or the spin until value + 1 is released.
static int fence_add(magma_batch *b, magma_fence *f, uint32_t value, int publish, char *err, size_t err_len) {
    @autoreleasepool {
        if (b->failed) return fail(b, err, err_len, @"pause: batch already failed");
        const uint32_t released = __atomic_load_n(&fence_words(f)[FENCE_RELEASED], __ATOMIC_ACQUIRE);
        // Below the released value the GPU would not stop; value + 1 must fit the counter.
        if (value == 0 || value > MAGMA_FENCE_MAX || value < released)
            return fail(b, err, err_len,
                        [NSString stringWithFormat:@"pause at %u, the fence is released to %u", value, released]);
        const uint32_t until = value + 1;
        const magma_arg arg = {f->buf, 0};
        const magma_dispatch d = {.kernel = publish ? "magma_fence_publish" : "magma_fence_wait",
                                  .consts = publish ? &value : &until, .consts_len = sizeof value, .args = &arg,
                                  .n_args = 1, .grid = {1, 1, 1}, .group = {1, 1, 1}};
        return magma_batch_add(b, &d, err, err_len);
    }
}

int magma_batch_publish(magma_batch *b, magma_fence *f, uint32_t value, char *err, size_t err_len) {
    return fence_add(b, f, value, 1, err, err_len);
}

int magma_batch_await(magma_batch *b, magma_fence *f, uint32_t value, char *err, size_t err_len) {
    return fence_add(b, f, value, 0, err, err_len);
}

int magma_batch_pause(magma_batch *b, magma_fence *f, uint32_t value, char *err, size_t err_len) {
    return magma_batch_publish(b, f, value, err, err_len) || magma_batch_await(b, f, value, err, err_len) ? -1 : 0;
}

double magma_gpu_now(void) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

int magma_batch_end_timed(magma_batch *b, double *start, double *end, uint32_t *n, magma_batch_clock *clock, char *err,
                        size_t err_len) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)b->cb;
        id<MTLComputeCommandEncoder> enc = (__bridge_transfer id<MTLComputeCommandEncoder>)b->enc;
        [enc endEncoding];  // also on failure: Metal aborts when an encoder is released unended
        int rc = 0;
        if (cb && !b->failed) {  // no open segment after magma_batch_commit
            b->commit[b->n_done] = magma_gpu_now();
            [cb commit];
            b->done[b->n_done++] = (__bridge_retained void *)cb;
        }
        // Segments committed by magma_batch_flush run even after a later failure: each is waited for,
        // so the caller may reuse the buffers they read and write. The last first: it ends last,
        // so the CPU blocks once and finds the others complete.
        for (uint32_t k = 0; k < b->n_done; k++) {
            id<MTLCommandBuffer> s = (__bridge id<MTLCommandBuffer>)b->done[(k + b->n_done - 1) % b->n_done];
            if (s.status != MTLCommandBufferStatusCompleted && s.status != MTLCommandBufferStatusError) b->gpu->waits++;
            [s waitUntilCompleted];
        }
        const double woke = magma_gpu_now();
        if (b->timed) {
            // A failed batch may have left encoders unrun, whose samples still hold an earlier
            // batch's stamps: only a complete batch is counted.
            NSData *data = b->failed || !b->n_timed ? nil
                : [(__bridge id<MTLCounterSampleBuffer>)b->gpu->stamps resolveCounterRange:NSMakeRange(0, 2 * b->n_timed)];
            const MTLCounterResultTimestamp *ts = data.length >= 2 * b->n_timed * sizeof *ts ? data.bytes : NULL;
            for (uint32_t i = 0; ts && i < b->n_timed; i++) {
                const uint64_t s = ts[2 * i].timestamp, e = ts[2 * i + 1].timestamp;
                if (s == MTLCounterErrorValue || e == MTLCounterErrorValue || !s || e < s) {
                    b->gpu->bad_stamps++;
                    continue;
                }
                b->gpu->times[b->key[i]].calls++;
                b->gpu->ticks[b->key[i]] += e - s;
            }
            if (!b->failed && b->n_timed && !ts) b->gpu->bad_stamps += b->n_timed;
            b->gpu->stamps_busy = 0;
        }
        CFTimeInterval t0 = 0;
        for (uint32_t i = 0; i < b->n_done; i++) {
            id<MTLCommandBuffer> s = (__bridge_transfer id<MTLCommandBuffer>)b->done[i];
            if (s.error && !rc) {
                set_err(err, err_len, [NSString stringWithFormat:@"batch failed on the GPU: %@", s.error.localizedDescription]);
                rc = -1;
            }
            if (i == 0) {
                t0 = s.GPUStartTime;
                if (clock) {
                    memcpy(clock->commit, b->commit, sizeof clock->commit);
                    clock->flushed = b->flushed;
                    clock->kernel = s.kernelStartTime;
                    clock->start = s.GPUStartTime;
                    clock->woke = woke;
                }
            }
            if (clock && i + 1 == b->n_done) clock->end = s.GPUEndTime;
            if (start) start[i] = s.GPUStartTime - t0;
            if (end) end[i] = s.GPUEndTime - t0;
        }
        if (b->failed) {
            set_err(err, err_len, [NSString stringWithUTF8String:b->err]);
            rc = -1;
        }
        if (!rc && n) *n = b->n_done;
        free(b);
        return rc;
    }
}

int magma_batch_end(magma_batch *b, char *err, size_t err_len) {
    return magma_batch_end_timed(b, NULL, NULL, NULL, NULL, err, err_len);
}

int magma_gpu_run(magma_gpu *gpu, const char *kernel, magma_buf *const *bufs, int n_bufs,
                const void *consts, size_t consts_len, size_t threads, char *err, size_t err_len) {
    if (n_bufs < 0 || n_bufs > MAX_ARGS || threads == 0 || threads > UINT32_MAX) {
        set_err(err, err_len, [NSString stringWithFormat:@"%s: %d buffers or %zu threads out of range", kernel, n_bufs, threads]);
        return -1;
    }
    magma_arg args[MAX_ARGS];
    for (int i = 0; i < n_bufs; i++) args[i] = (magma_arg){ bufs[i], 0 };
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = consts,
        .consts_len = consts_len,
        .args = args,
        .n_args = (uint32_t)n_bufs,
        .grid = { (uint32_t)threads, 1, 1 },
        .group = { 256, 1, 1 },
        .per_thread = 1,
    };
    magma_batch *b = magma_batch_begin(gpu);
    if (!b) {
        set_err(err, err_len, @"out of memory starting a batch");
        return -1;
    }
    magma_batch_add(b, &d, NULL, 0);  // a failure is kept by the batch and returned below
    return magma_batch_end(b, err, err_len);
}
