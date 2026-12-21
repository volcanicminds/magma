// Prompt states on disk for magma serve: a directory of files, each a checkpoint
// of the forward (fwd.h's prompt states) and the head of token ids it holds, so a conversation goes
// on after a restart, after another conversation, and a new conversation starts after a system
// message already computed. One server at a time per directory. Servers of other models and
// formats may use it too: each reads only its own files, while the space cap counts every state
// file in it, and the least recently used of any goes first.
//
// A file is <weights' key>-<format>-<conv|sys>-<hash of the head>.state, format f16 or q8 with -mtp
// after it for a server with the MTP draft, and holds, little endian: the magic "MAGMASTA", as u32
// MAGMA_FWD_STATE_VERSION, flags (1 a system message's state, 2 the MTP draft, 4 its trunk row
// held), as u64 the weights' key (magma_fwd_states_key), as u32 the 8-bit cache's half positions (0
// for the f16 cache), the head's positions, the draft's cells and the CRC-32C of the file with this
// field zero, as u64 the regions' bytes, 16 zero bytes (MAGMA_STATES_HEADER in all); then the head's
// token ids as u32, then the regions (magma_fwd_state_write).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "fwd.h"

#define MAGMA_STATES_HEADER 64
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
// format, and removes, with one line, one whose size does not match its header. Refused when
// max_bytes is more than the disk's free space plus the state files already there; then the least
// recently used go until the caps hold. NULL with the reason in err.
magma_states *magma_states_open(const magma_states_opt *o, const magma_fwd *f, char *err, size_t err_len);
void magma_states_close(magma_states *s);
// The longest head held that ids begins with and that leaves at least one of its n tokens to
// compute: its length, 0 for none, with *entry for magma_states_load.
uint32_t magma_states_match(const magma_states *s, const uint32_t *ids, size_t n, int *entry);
// Whether a state of exactly the n head tokens ids is held.
int magma_states_has(const magma_states *s, const uint32_t *ids, uint32_t n);
// Reads the entry's state into f (magma_fwd_state_read), checking its CRC. 0, or -1 with the
// reason in err and f reset; a damaged file is removed.
int magma_states_load(magma_states *s, int entry, magma_fwd *f, char *err, size_t err_len);
// CRC-32C (Castagnoli), the files' checksum, chained as zlib's crc32: magma_crc32c(magma_crc32c(0,
// a), b) is a's and b's together.
uint32_t magma_crc32c(uint32_t crc, const void *p, uint64_t n);
// Writes checkpoint c of f, whose head is ids (its first positions' tokens), as a conversation's
// state, or with system as a system message's. A conversation's first replaces the conversations
// whose heads ids extends; then the least recently used states go until the caps hold with it.
// 0, or -1 with the reason in err and nothing written (a state larger than max_bytes, a full disk).
int magma_states_save(magma_states *s, const magma_fwd *f, const magma_fwd_checkpoint *c, const uint32_t *ids,
                      int system, char *err, size_t err_len);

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
