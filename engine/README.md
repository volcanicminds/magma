# magma, the engine

magma is the Volcanic Minds inference engine for Apple silicon; magma is the molten rock inside a volcano. This folder holds its sources. The [README at the top of the repository](../README.md) explains how to get a model, run the engine and call its server; this page is for people who read or change the code.

The engine is written in C, with a thin Objective-C layer over Metal (`src/gpu.m`), and Metal kernels. It runs the `qwen35moe` and `qwen4exp` models from GGUF files. The routed experts are not loaded whole: they are read from the SSD into a cache of expert slots in memory the engine owns, within a memory budget fixed at start.

## Build

```sh
make -C engine
```

The build uses `-Werror` and targets macOS 15.0 or later. Every link first runs `check_opts.sh`, which fails when an option is read anywhere but `src/opts.c`. The kernels are compiled from `kernels/` when the engine starts, so a kernel change needs no rebuild. The binary finds `kernels/` and `text/` from its own place (`src/paths.h`).

Run the binary where the Metal GPU is visible: a sandbox that hides the device makes it stop with `no Metal device`.

## Layout

| Files in `src/` | What they do |
|---|---|
| `main.c`, `opts.c` | commands, the one registry of options |
| `setup.c`, `models.c`, `wizard.c`, `ask.c`, `paths.c`, `fileio.c` | `magma setup` and `uninstall`, the map of the user's models, the settings wizard, their questions, the folders, the small files kept in them |
| `gguf.c`, `model.c`, `weights.c` | the GGUF reader, the models' tensors, the weights handed to Metal without copies |
| `fwd.c`, `kernels.c`, `gpu.m` | the GPU forward, the kernels' dispatches, the Metal interface |
| `headscreen.c` | the fast mode's output head: 1-bit codes of its rows tell which can hold the best logits, and only those are multiplied |
| `experts.c`, `cache.c`, `budget.c` | the expert weights and their cache, the memory budget |
| `benchmark.c` | `magma benchmark`: a model measured on this Mac, its results checked, and its report, published only after the user's ok |
| `check.c` | the short check of `magma kl <gguf>` and `magma benchmark`: five short texts against a less compressed copy's distributions, kept in `text/check`, and the values each known file gets |
| `profile.c`, `hwprobe.c`, `syscheck.c` | the Mac's hardware profile and the checks made before a model loads |
| `ple.c` | the n-gram block of `qwen4exp` on the CPU |
| `dflash.c`, `draft.c` | the DFlash 2 drafter and the drafts from the context's n-grams |
| `server.c`, `http.c`, `anthropic.c`, `states.c` | the server, its OpenAI and Anthropic endpoints, prompt states on disk |
| `chat.c`, `reply.c`, `tokenizer.c`, `unicode.c`, `json.c`, `sampler.c` | chat prompts, replies and tool calls, tokens, sampling |
| `schema.c`, `schemagbnf.c`, `grammar.c` | tool schemas turned into grammars, and the grammars' matcher |
| `ref.c`, `refgpu.c`, `quant.c`, `dfref.c` | the CPU reference the kernels are checked against |
| `realign.c`, `dfconvert.c`, `aheadfit.c` | a model's copy aligned to 4 KiB, with the experts of some layers from a second file if asked, a DFlash 2 drafter's checkpoint converted to the GGUF magma reads, the read-ahead's matrices fitted on a text |
| `selftest.c`, `kcheck.c`, `kld.c`, `qsacheck.c` | the checks |

`text/` holds the texts `magma ahead` and `magma benchmark` read. In `kernels/`, the files named `ggml*` hold kernels taken from llama.cpp, `rtile.metal` holds the register tile of the fast mode, `headscreen.metal` its output head's, `dflash.metal` the drafter's kernels and `ops.metal` the smaller kernels of the engine's own. The headers are shared between the C code and the kernels.

## Checks

`engine/build/magma selftest` needs no model. Each comparison in it is also run against a planted defect, which it must catch. `magma kernels <gguf>` compares the matrix products on a model's own weights with the CPU reference. `magma kl <gguf> <base file>` measures the KL divergence and perplexity against the logits that llama.cpp's `llama-perplexity --kl-divergence-base` writes. After a change to a kernel or to the arithmetic of the forward, run all three.

`magma help` lists every command, including those that time kernels and replay routes, and `magma help <command>` its options. Two commands read files that no tool in this repository writes: `replyparse` and `toolgrammar`.

## Tools

| File | What it does |
|---|---|
| `tools/gen_unicode.py` | writes `src/unicode_data.c` from llama.cpp's Unicode tables |
| `tools/msl_floor.m` | tells which Metal language versions compile the kernels |

## Reference source

The code ported from llama.cpp follows the commits named at the top of each file: `d7b2896` of [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) (tag `prism-b12128-d7b2896`) for the first model, and upstream [llama.cpp](https://github.com/ggml-org/llama.cpp) at `fac2b15` for `qwen4exp`, the chat template of Qwen4 and the tool grammars. The licences are in `THIRD_PARTY_NOTICES.md`.
