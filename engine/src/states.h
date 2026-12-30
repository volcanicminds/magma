// Prompt states on disk for magma serve: a directory of files, each a checkpoint
// of the forward (fwd.h's prompt states) and the head of token ids it holds, so a conversation goes
// on after a restart, after another conversation, and a new conversation starts after a system
// message already computed. One server at a time per directory. Servers of other models and
// formats may use it too: each reads only its own files, while the space cap counts every state
// file in it, and the least recently used of any goes first.
//
// A file is <weights' key>-<format>-<conv|sys>-<hash of the head>.state, format f16 or q8 with -mtp
// after it for a server with the MTP draft. Little endian: the header in the first MAGMA_FWD_STATE_PAGE
// bytes, zeros after its fields (magma_states_head, states.c's pack); then the parts
// (magma_fwd_state_write), each at the sum of the rooms before it; right after the last one's bytes
// the parts' checksums as u64 and the head's token ids as u32. The header holds the CRC-32C of itself,
// with that field zero, and of the checksums and ids after the parts.
//
// A save writes what changed. The new file starts as the file system's clone (clonefile, copy on
// write) of the file held whose head has the longest common beginning with the new one, and only the
// parts whose checksum differs are written in it: as a conversation goes on, the fixed part and the
// last positions' rows. Then the rename, and only after it the removal of the states the new one
// continues, so a save cut short leaves them. On a file system without clones every part is written.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "fwd.h"

// The defaults' guards: at most 2 conversations and 4 GB, so that one conversation of 128K (3.2 GB
// on Qwen4 with the f16 cache, 2.0 GB with its default 8-bit one) is kept; a system message's state
// counts in the space and not as a conversation.
#define MAGMA_STATES_CONVS_DEFAULT 2u
#define MAGMA_STATES_GB_DEFAULT 4.0
// Above every gap between turns of the agent runs measured (each run's tool time, the
// gaps' sum, at most 19.0 s), so an agent run writes its state at a pause, a switch or the stop.
#define MAGMA_STATES_IDLE_DEFAULT 30u

typedef struct magma_states magma_states;

typedef struct {
    const char *dir;     // created readable by its owner only when missing; its parent must exist
    uint32_t max_convs;  // conversations' states held, at least 1
    uint64_t max_bytes;  // all the state files in dir, no more than the disk can take
} magma_states_opt;

// Opens dir for f's model and format: reads the headers and heads of the files named for them,
// holds as another server's, with one line, a file whose header names another model, version or
// format, and removes, with one line, one whose size or checksum does not match its header. Refused when
// max_bytes is more than the disk's free space plus the state files already there; then the least
// recently used go until the caps hold. NULL with the reason in err.
magma_states *magma_states_open(const magma_states_opt *o, const magma_fwd *f, char *err, size_t err_len);
void magma_states_close(magma_states *s);
// The longest head held that ids begins with and that leaves at least one of its n tokens to
// compute: its length, 0 for none, with *entry for magma_states_load.
uint32_t magma_states_match(const magma_states *s, const uint32_t *ids, size_t n, int *entry);
// Whether a state of exactly the n head tokens ids is held.
int magma_states_has(const magma_states *s, const uint32_t *ids, uint32_t n);
// Reads the entry's state into f (magma_fwd_state_read), checking its checksums. 0, or -1 with the
// reason in err and f reset; a damaged file is removed.
int magma_states_load(magma_states *s, int entry, magma_fwd *f, char *err, size_t err_len);
// CRC-32C (Castagnoli), the files' checksum, chained as zlib's crc32: magma_crc32c(magma_crc32c(0,
// a), b) is a's and b's together.
uint32_t magma_crc32c(uint32_t crc, const void *p, uint64_t n);
// Writes checkpoint c of f, whose head is ids (its first positions' tokens), as a conversation's
// state, or with system as a system message's. The least recently used states go until the caps hold
// with it, where the conversations whose heads ids extends no longer count; those go once it is
// written. 0 with the file's bytes in *size and those written in *wrote, or -1 with the reason in err
// and nothing written (a state larger than max_bytes, a full disk).
int magma_states_save(magma_states *s, const magma_fwd *f, const magma_fwd_checkpoint *c, const uint32_t *ids,
                      int system, uint64_t *size, uint64_t *wrote, char *err, size_t err_len);

// The layer below, one file at a time, which the selftest drives without a forward.
typedef struct {
    uint32_t version, flags, kv_f16, n_pos, mtp_done, n_parts, crc;
    uint64_t key, span;  // span: from the first part to the end of the last one's bytes
} magma_states_head;
// Hands io a state's parts in order, as magma_fwd_state_write and magma_fwd_state_read do.
typedef int (*magma_states_hand)(void *src, magma_fwd_state_io io, void *ctx);
// A file already held, to start the new one from; path NULL for none.
typedef struct {
    const char *path;
    const uint64_t *sums;
    uint32_t n_parts;
} magma_states_base;
// Writes path whole or not at all: a temporary file beside it, renamed. sums gets the parts' n_parts
// checksums, *wrote the bytes written. 0, -1 with the reason in err, or MAGMA_STATES_SHORT with it
// when the disk has no room for what must be written and a margin.
#define MAGMA_STATES_SHORT (-2)
int magma_states_file_write(const char *path, const magma_states_base *base, const magma_states_head *h,
                            const uint32_t *ids, magma_states_hand hand, void *src, uint64_t *sums, uint64_t *wrote,
                            char *err, size_t err_len);
// Reads the header, or why it is none.
const char *magma_states_file_head(int fd, magma_states_head *h);
// The size of a file with this header, and its checksums and ids, malloc'd, or why they are not the
// header's: *damaged tells a file to remove from one out of reach.
uint64_t magma_states_file_size(const magma_states_head *h);
const char *magma_states_file_tail(int fd, const magma_states_head *h, uint64_t **sums, uint32_t **ids, int *damaged);
// Reads the parts into the memory hand gives, each checked: NULL, or why not.
const char *magma_states_file_parts(int fd, const uint64_t *sums, magma_states_hand hand, void *src);

// The use profile: <model key>.uses in the directory, the expert cache's counts
// (cache.h, magma_cache.uses) of the last start that decoded, which the next start's cache is
// warmed from. Little endian: the magic "MAGMAUSE", as u32 MAGMA_STATES_USES_VERSION, the layers,
// the experts and the CRC-32C of the file with this field zero, as u64 the model's key, then a u32
// count a layer and expert (MAGMA_STATES_USES_HEADER bytes before them). Outside the space cap: 40
// KB on Qwen4's 40 layers of 256 experts.
#define MAGMA_STATES_USES_VERSION 1u
#define MAGMA_STATES_USES_HEADER 32
// The file is dir's for model_key (magma_fwd_model_key), so the functions need no open states.
// 1 with the counts in uses (room for n_layer * n_expert), 0 when there is no file, -1 with the
// reason in err and uses zeroed for a file that cannot be read, is another model's or shape's, or is
// damaged; it is left as it is, for the next write to replace.
int magma_states_uses_read(const char *dir, uint64_t model_key, uint32_t n_layer, uint32_t n_expert, uint32_t *uses,
                           char *err, size_t err_len);
// Writes the counts, replacing the file whole (a temporary file renamed). 0, or -1 with the reason in err.
int magma_states_uses_write(const char *dir, uint64_t model_key, uint32_t n_layer, uint32_t n_expert,
                            const uint32_t *uses, char *err, size_t err_len);
