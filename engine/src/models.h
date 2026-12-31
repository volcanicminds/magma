// The map of the user's models, models.json in magma's folder (paths.h): for each a short name, its
// GGUF, the files that make it faster, the options its server starts with and which of its files
// magma made or downloaded, the only ones it ever deletes.
//
// {"magma": "models", "version": 1, "default": <name or null>, "models": {<name>: {"gguf": <path>,
//  "drafter": <path or null>, "ahead": <path or null>, "own": ["gguf", "drafter", "ahead"],
//  "options": {<option without its dashes>: <value>}}}}
#pragma once
#include <limits.h>
#include <stddef.h>
#include <stdio.h>

#include "opts.h"

#define MAGMA_MODELS_MAX 64
#define MAGMA_MODEL_NAME 48  // bytes of a short name, its end included

// Files of a model that magma made or downloaded.
#define MAGMA_OWN_GGUF 1u
#define MAGMA_OWN_DRAFTER 2u
#define MAGMA_OWN_AHEAD 4u

typedef struct {
    char name[MAGMA_MODEL_NAME];
    char gguf[PATH_MAX], drafter[PATH_MAX], ahead[PATH_MAX];  // absolute, "" for none
    unsigned own;                                             // MAGMA_OWN_
    char *opt[MAGMA_OPT_COUNT];  // as the command line's text, a flag's "true"; NULL when unset
} magma_entry;

typedef struct {
    char def[MAGMA_MODEL_NAME];  // the model serve takes when given none, "" with an empty map
    magma_entry *v;
    size_t n;
} magma_models;

// The map's own path; -1 with the reason in err when there is no folder for it.
int magma_models_path(char out[PATH_MAX], char *err, size_t err_len);

// The map read whole; an absent file is an empty map. 0, or -1 with the reason in err: a file that is
// not a map of this version, or holds an unknown key, a bad name or an option serve does not take, is
// refused, so that nothing in it is lost by the next write.
int magma_models_load(magma_models *m, const char *path, char *err, size_t err_len);
// Replaces the map whole (magma_file_replace).
int magma_models_save(const magma_models *m, const char *path, char *err, size_t err_len);
void magma_models_free(magma_models *m);

// A short name: up to MAGMA_MODEL_NAME - 1 lower case letters, digits, '.', '_' and '-', a letter or a
// digit first, and no .gguf at the end, which is a file's.
int magma_model_name_ok(const char *s);
// A free name for a GGUF, from its file name: the words before the first that is a size or a type
// ("Qwen4-35B-A3B-IQ2_S.gguf" gives qwen4), with a number added when taken.
void magma_model_name_from(const magma_models *m, const char *gguf, char out[MAGMA_MODEL_NAME]);

magma_entry *magma_models_find(const magma_models *m, const char *name);
// Adds an empty entry, the default when it is the first; NULL with the reason in err for a bad or taken
// name, or a full map. Entries held before the call are no longer valid.
magma_entry *magma_models_add(magma_models *m, const char *name, char *err, size_t err_len);
// The first model left becomes the default when e was.
void magma_models_remove(magma_models *m, magma_entry *e);
// Whether an entry keeps option o: serve's, but the drafter and the read-ahead file, which have their
// own place.
int magma_entry_takes(magma_opt o);
// Sets option o of e to text, NULL to unset it; 0, or -1 when out of memory.
int magma_entry_set(magma_entry *e, magma_opt o, const char *text);
// Makes e's options those of a, paths made absolute and the ones a lacks unset. 0, or -1 with the reason
// in err: a file that is not there, or out of memory.
int magma_entry_from_args(magma_entry *e, const magma_args *a, char *err, size_t err_len);

// Gives a command line read (magma_args_read) its model: when the command takes a GGUF first and the
// argument there is a name of the map at path, or serve or benchmark is given none, the argument becomes that
// entry's GGUF. Its files are added where the command takes them, and for those two its options, each only
// where the command line sets neither it nor an option that excludes it. A name wins over a file of
// the working folder, which ./name still gives. *m keeps the texts a points to and must outlive it;
// zeroed by the caller, freed with magma_models_free. 0, or -1 with the reason in err.
int magma_models_apply(magma_models *m, const char *path, magma_args *a, char *err, size_t err_len);

// The commands on the map at path; each returns the exit code.
int magma_models_ls(const char *path, FILE *out);
int magma_models_add_cmd(const char *path, const magma_args *a, FILE *out);
int magma_models_default_cmd(const char *path, const char *name, FILE *out);
// Removes the entry and the files magma made for it that no other entry names; a GGUF magma downloaded
// goes only after a yes.
int magma_models_rm_cmd(const char *path, const char *name, FILE *in, FILE *out);
