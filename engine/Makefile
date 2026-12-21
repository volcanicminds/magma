# Builds the engine into build/ (git ignored). Kernels are compiled from kernels/*.metal when the
# tool starts, so a kernel change needs no rebuild; their folder is fixed at build time.
# The tool needs the Metal device, which a sandbox may hide.
CC := xcrun clang
# The folders magma wizard searches for models when the environment's MAGMA_MODEL_DIRS is unset.
MODEL_DIRS ?= $(abspath $(CURDIR)/../models):$(HOME)/.lmstudio/models:$(HOME)/.ollama/models
# The hardware profile of this Mac (magma profile): machine data, git ignored.
DEFS := -DMAGMA_KERNEL_DIR='"$(CURDIR)/kernels"' -DMAGMA_PROFILE_PATH='"$(CURDIR)/profile.txt"' \
        -DMAGMA_MODEL_DIRS='"$(MODEL_DIRS)"'
WARN := -Wall -Wextra -Werror
# The oldest macOS the binary starts on: 15.0, the
# first with MTLResidencySet and Metal language 3.2; with -Werror an API newer than that, used
# without an availability check, fails the build.
MIN := -mmacosx-version-min=15.0
# No fused multiply-add: the decoded weights must match llama.cpp's to the bit, and the CPU
# reference must give the same numbers on every build.
# kernels/ holds the headers shared by the C side and the Metal kernels.
CFLAGS := -std=gnu17 -O2 -ffp-contract=off $(MIN) $(WARN) $(DEFS) -Ikernels
OBJCFLAGS := -std=gnu17 -O2 $(MIN) $(WARN) -fobjc-arc $(DEFS) -Ikernels
OBJS := build/main.o build/selftest.o build/syscheck.o build/gguf.o build/model.o build/weights.o build/gpu.o \
        build/quant.o build/ref.o build/kernels.o build/kcheck.o build/fwd.o build/refgpu.o build/kld.o \
        build/cache.o build/experts.o build/profile.o build/hwprobe.o build/budget.o build/unicode.o \
        build/unicode_data.o build/tokenizer.o build/json.o build/chat.o build/sampler.o build/reply.o \
        build/http.o build/server.o build/states.o build/ple.o build/qsacheck.o build/draft.o build/opts.o \
        build/wizard.o build/dflash.o build/dfref.o build/anthropic.o build/schema.o \
        build/schemagbnf.o build/grammar.o
HDRS := $(wildcard src/*.h) $(wildcard kernels/*.h)
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/build/module-cache

build/magma: $(OBJS) check_opts.sh
	sh check_opts.sh src
	$(CC) $(MIN) -o $@ $(OBJS) -framework Metal -framework Foundation -framework IOKit -framework Accelerate

# The copy of a GGUF file realigned to 4 KiB, apart from the engine: make build/realign_gguf.
build/realign_gguf: tools/realign_gguf.c build/gguf.o $(HDRS) | build
	$(CC) $(CFLAGS) -Isrc -o $@ tools/realign_gguf.c build/gguf.o

build/%.o: src/%.c $(HDRS) | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/%.o: src/%.m $(HDRS) | build
	$(CC) $(OBJCFLAGS) -c -o $@ $<

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: clean
