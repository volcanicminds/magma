// The version magma names itself by. A release sets it to its tag's number; main carries the next one
// with -dev.
#pragma once
#define MAGMA_VERSION "0.2.7-dev"

// Where magma is published: its releases, and the issues magma benchmark opens.
#define MAGMA_REPO "github.com/volcanicminds/magma"

// The end of a refusal for a tensor type this version has no code for.
#define MAGMA_TYPE_UNREAD \
    "which magma " MAGMA_VERSION " cannot read; a newer version may: https://" MAGMA_REPO "/releases"
