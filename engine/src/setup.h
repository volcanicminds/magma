// magma setup: from nothing to a model that magma serve <name> starts at its fastest, by questions whose
// defaults do everything: the model found on the Mac or downloaded, its copy aligned to 4 KiB, this
// Mac's hardware profile, the drafter, the read-ahead's matrices, the expert cache's size and the
// server's options, all kept in the map of models (models.h). What is done already is skipped, so
// the command goes on where it was stopped and changes one answer when run again.
//
// magma uninstall: what setup and the other commands made in magma's folder, deleted.
#pragma once
#include <stdio.h>

// map is the map of models' path; given a name of the map, a GGUF's path or NULL to ask; yes takes
// every default without asking. The user's own files are never changed: what is made for a model goes to
// magma's folder. The long steps run as children of this binary (magma profile, ahead, tokenize,
// replay, recommend) and of curl. 0; 1 on a failure, with the reason; 2 when the answers end.
int magma_setup(const char *map, const char *profile_path, const char *given, int yes, const char *argv0, FILE *in,
                FILE *out);

// Deletes the files magma made in its folder and, only after a yes that yes does not give, the models it
// downloaded; a file magma does not know keeps the folder. Then, for a program Homebrew installed, asks
// and hands over to brew uninstall, not returning; for any other prints how it is removed. Same returns.
int magma_uninstall(const char *map, int yes, FILE *in, FILE *out);
