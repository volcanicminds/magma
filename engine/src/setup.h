// magma setup: from nothing to a model that magma serve <name> starts at its fastest, by questions whose
// defaults do everything: the model found on the Mac or downloaded, its copy aligned to 4 KiB, this
// Mac's hardware profile, the drafter, the read-ahead's matrices, the expert cache's size and the
// server's options, all kept in the map of models (models.h), and at last, the first time, a benchmark. What is done already is skipped, so
// the command goes on where it was stopped and changes one answer when run again.
//
// It starts by asking GitHub for magma's latest release, and says so when that is newer than this one.
//
// magma uninstall: what setup and the other commands made in magma's folder, deleted.
#pragma once
#include <stdio.h>

// map is the map of models' path; given a name of the map, a GGUF's path or NULL to ask; yes takes
// every default without asking. The user's own files are never changed: what is made for a model goes to
// magma's folder. The long steps run as children of this binary (magma profile, ahead, tokenize,
// replay, recommend, benchmark) and of curl. 0; 1 on a failure, with the reason; 2 when the answers end.
int magma_setup(const char *map, const char *profile_path, const char *given, int yes, const char *argv0, FILE *in,
                FILE *out);

// Whether url, the address of a release's page, ends in /vX.Y.Z with a version newer than ours, an X.Y.Z
// that -dev makes older than its release: 1 and X.Y.Z in out, else 0. An address of any other form is 0,
// so nothing of a server's answer is printed but three numbers.
int magma_release_newer(const char *url, const char *ours, char out[32]);

// Deletes the files magma made in its folder and, only after a yes that yes does not give, the models it
// downloaded; a file magma does not know keeps the folder. Then, for a program Homebrew installed, asks
// and hands over to brew uninstall, not returning; for any other prints how it is removed. Same returns.
int magma_uninstall(const char *map, int yes, FILE *in, FILE *out);
