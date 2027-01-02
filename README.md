# magma

An inference engine for Apple silicon Macs, written in C, Objective-C and Metal with no dependencies beyond the system's frameworks. It runs mixture-of-experts language models larger than the Mac's memory: the dense weights stay on the GPU and the routed experts are read from the SSD into a cache that follows the memory macOS leaves free. It serves an OpenAI-compatible and an Anthropic-compatible API, so chat clients, the OpenAI SDKs and Claude Code can use it as a local model.

magma has been tested only on a MacBook Pro with M1 Pro and 16 GB of memory, on macOS 27.2: on any other Mac, expect to be the first to try it.

You need a Mac with Apple silicon, macOS 15 or later, the Xcode Command Line Tools (`xcode-select --install`) and about 30 GB of free SSD space: the setup below keeps 23 GB of them, and the saved conversations up to 4 more.

## Features

- Mixture-of-experts models larger than the Mac's memory, from GGUF files: the experts the text uses stay in a cache, the others are read from the SSD.
- Two quantizations in one model: `magma mix` takes some layers' experts from another GGUF of the same model, or from an EXL3 one at 2 or 3 bits. The default model is made this way ([how](#the-exl3-experts), [the formats](#quantizations)).
- Read-ahead of the experts: magma guesses which ones the next layer will use and reads them early, with matrices fitted to the model on your Mac.
- Speculative decoding for Qwen4 models: a DFlash 2 drafter proposes 7 tokens at a time and the model checks them. The text may differ slightly from the one written without the drafter, and between two runs of the same prompt; `--exact` keeps them all equal.
- Memory that adapts: the cache grows and shrinks with what macOS leaves free, `--memory` sets a ceiling, and after 15 minutes without requests the cache goes back to the system.
- Long contexts, measured up to 256K tokens, with Qwen4's KV cache at 8 bits from 32K up. The server takes the context's memory as the conversation grows, 32,768 tokens at a time, so a long limit does not slow down a short conversation.
- Conversations that resume: a prompt that continues the last one is read only in its new part, and prompt states on disk do the same after another conversation or a restart.
- OpenAI-compatible and Anthropic-compatible chat APIs, with streaming.
- Tool calls held to the declared tools and their parameters while the model writes them.
- A limit on thinking, 8,192 tokens unless `--reasoning-budget` says otherwise.
- Local by design: the server answers only on the Mac's loopback address, and the network is used only by `setup`, to download the model and its drafter and to ask GitHub whether a newer magma is out, and by `benchmark`, if you say ok to sharing its report.

The server handles one request at a time and reads text only. Images, `response_format` other than text, stop strings and a `tool_choice` other than `auto` are refused with an error, and so is a request sent while the Mac is too hot.

## Performance

magma 0.2.7 against [Splash](https://github.com/paperniuk/splash) 1.9.1-m1 and [llama.cpp](https://github.com/ggml-org/llama.cpp) at commit `a730967`, all on Qwen4-35B-A3B and an M1 Pro with 16 GB. magma runs its default model, IQ2_S with [EXL3 experts](#the-exl3-experts), which the other two cannot open; they run the plain IQ2_S file. magma was measured on 2 January 2027, llama.cpp on 27 December and Splash on 22 December. The prompts are code of 7,936 (8K), 130,816 (128K) and 261,888 (256K) tokens, followed by 256 tokens decoded greedily.

| Context | | magma | Splash | llama.cpp |
| --- | --- | --- | --- | --- |
| 8K | Prompt read, tokens a second | 567 | 490 | 298 |
| | Decode, tokens a second | 92 | 65 | 29 |
| | Rise in wired memory, GB | 10.27 | 10.72 | 12.65 |
| 128K | Prompt read, tokens a second | 550 | 472 | 204 |
| | Decode, tokens a second | 93 | 40 | 12 |
| | Rise in wired memory, GB | 10.30 | 11.38 | 10.91 |
| 256K | Prompt read, tokens a second | 530 | 451 | 182 |
| | Decode, tokens a second | 73 | 38 | 11 |
| | Rise in wired memory, GB | 10.31 | 10.94 | 11.08 |

On the same plain IQ2_S file as the others, magma 0.2.0, the last version measured on it, read 516, 507 and 483 tokens a second and decoded 78, 71 and 58.

Each figure is the middle of the range over repeated runs, which differ by less than 5%, or by up to 8% for the decode at 256K, where Splash wrote two different texts and magma decoded both. llama.cpp's 256K is a single run.

magma and Splash used a DFlash 2 drafter, with memory budgets of 10.4 to 10.5 GB and 11.1 GB. The speed of a drafter depends on the text and the two engines write slightly different ones, so magma was made to decode Splash's; on its own text it decoded 60 tokens a second at 8K, where the drafter guessed less, and 94 at 128K.

llama.cpp has the fastest settings found for it in 26 trials on this Mac: the KV cache at 8 bits and no drafter, which made it slower here (28 tokens a second at 8K with drafts of 3 tokens, 21 with 7). At 8K the whole model is in GPU memory. At 128K that no longer fits, so it runs with its own cache of experts (`--moe-cache-fit`), set to 4,500 MiB at 128K and 2,000 MiB at 256K, sizes that decoded about twice as fast as the ones it picks by itself. Leaving the experts of six layers to the CPU decoded faster still at 128K, 18 tokens a second against 15 in a trial with a short prompt, but read the prompt 2.7 times slower.

All runs used a GPU wired limit raised to 13,312 MiB, and magma's the same files that `magma setup` prepares. Other prompts, Macs and macOS's default limit have not been measured.

## Quick start

```sh
# Install with Homebrew
brew tap volcanicminds/magma https://github.com/volcanicminds/magma
brew install volcanicminds/magma/magma

# Optional, on a Mac with 16 GB: let the GPU use up to 13 GiB, until the next reboot
sudo sysctl iogpu.wired_limit_mb=13312

# Prepare a model
magma setup

# Start its server on http://127.0.0.1:8080
magma serve
```

To update it later, run `brew update`, then `brew upgrade volcanicminds/magma/magma`; the models already set up stay as they are. `setup` says when a newer version is out.

Or build it from source, and write `engine/build/magma` wherever this page says `magma`:

```sh
git clone https://github.com/volcanicminds/magma.git
cd magma
make -C engine
```

`setup` asks which model to use, one already on the Mac or a download, and where to put it. The first download is [our file of Qwen4-35B-A3B](https://huggingface.co/volcanicminds/Qwen4-35B-A3B-IQ2_S-EXL3-magma), 24.3 GB; the others are the same model at plain IQ2_S, 24.5 GB, and Ornith-1.5-35B-A3B, 11.5 GB. It then takes every step that makes the model faster, about 5 minutes after the download: it aligns the file, adds the drafter, measures the Mac, fits the read-ahead's matrices and sizes the expert cache. It ends with the server's memory, context, port, access from Docker and prompt states, which keep the last conversations on disk, 4 GB at most, so that one that comes back does not wait for its prompt. The first time, it then offers to measure the model's speed with `magma benchmark`. Enter takes the answer in brackets, and `setup --yes` takes them all but skips the benchmark.

Run `setup` again to change an answer, to prepare another model or to go on after an interruption: what is done is not done again.

With the server running, from another terminal:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hello in Italian, one word."}], "max_tokens": 200}'
```

## Good to know

- **Models.** The ones magma was tried with are in [Tested models](#tested-models). `setup` also takes the path of another GGUF of the same architectures (`qwen4exp`, `qwen35moe`) and fits its matrices to it; the drafter is for Qwen4 models only.
- **Where things are.** Everything magma makes is in `~/.magma` (`MAGMA_HOME` names another folder), the downloads too unless you name another place. Models are looked for in `~/.magma/models`, `models/`, `~/.lmstudio/models` and `~/.ollama/models`, or in `MAGMA_MODEL_DIRS`. A model of yours is never changed: magma works on an aligned copy, if you want one.
- **Moving the folder.** The binary finds its files from its own place, so the clone can be moved. To install it elsewhere, copy `engine/build/magma` to `<folder>/bin`, and `engine/kernels` and `engine/text` to `<folder>/share/magma/`.
- **GPU memory limit.** macOS caps the memory the GPU can use. On a Mac with 16 GB, `sudo sysctl iogpu.wired_limit_mb=13312` raises the cap to 13 GiB, the value behind the figures above, and `sudo sysctl iogpu.wired_limit_mb=0` brings macOS's default back. Give the command before `magma setup`, which measures the Mac with the limit it finds. A reboot resets it: the server then refuses to start until you give the command again, or run `setup` again and have the measures repeated.
- **Quicker replies.** Much of the wait is the model thinking. This system message shortens it: "Think only as long as the task needs, without checking twice what is already settled. Give the answer with no preamble and no recap, but leave out nothing that the reader needs: when the question asks for an explanation, cover every point that matters." On 24 prompts, half code and half questions, asked three times to the default model, the replies took 25% fewer tokens and as many were right (66 of 72, 65 without it); in the round with the drafter on, they took about 15% less time on average, though 9 of the 24 took longer. Asking only to be brief saves more, but explanations then lose points that matter.
- **Checking the engine.** `magma selftest` runs its tests on this Mac.
- **Measuring your Mac.** `magma benchmark` measures how fast the default model, or the one you name, reads and writes on this Mac, in a minute or two; stop the server first. Then it checks that the model answers as it should: on five short texts (code, Italian, English, a conversation with tools, and text written a few tokens at a time) it compares the model's choices with those of a less compressed copy. The report gives for each text the figures measured and the expected ones, and ends with one verdict: everything within the limits, or the results differ. If they differ, the Mac may compute something wrong, so please share that report. The check knows the default model and the plain IQ2_S file; for any other the report says that the results were not checked. It shows a short report and keeps a copy in `~/.magma/benchmarks`. The report holds no folder and no name of yours. At the end it asks whether to share it. If you answer `ok`, it becomes a public issue of this repository under your GitHub name: at once with GitHub's `gh` command, when it is installed and signed in, otherwise from your browser, where the page opens already written and you press its button. Any other answer sends nothing. The shared reports are [among the issues](https://github.com/volcanicminds/magma/issues?q=is%3Aissue+in%3Atitle+Benchmark).
- **Removing it.** `magma uninstall` deletes what magma made in `~/.magma`, asks before deleting a model it downloaded and removes the Homebrew program; a clone is yours to delete. `brew uninstall magma` alone leaves `~/.magma`, tens of GB with a model.

## More than one model

`setup` keeps each model under a short name of your choice, with its files and its server's options.

| Command | What it does |
| --- | --- |
| `magma ls` | lists the models and marks the default one |
| `magma setup <name or gguf>` | prepares a model, or changes one's answers |
| `magma add <gguf> [<name>] [options]` | adds a model as it is, with the server options given |
| `magma default <name>` | makes a model the default, the one `magma serve` starts when given no name |
| `magma rm <name>` | removes a model and the files made for it |
| `magma benchmark [<name or gguf>]` | measures a model on this Mac with its options |
| `magma serve [<name or gguf>] [options]` | starts the server on a model with its options; those given here win |

## API

The server listens only on a loopback address and checks no API key. Control tags written inside messages, tool results or tool definitions are read as plain text.

| Method and path | What it does |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat completions, with `"stream": true` for server-sent events |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages |
| `GET /v1/models`, `GET /health` | the model being served, readiness |
| `POST /tokenize`, `POST /detokenize` | text to token ids and back |

Qwen4 thinks before it answers; `"chat_template_kwargs": {"enable_thinking": false}` turns that off. A request that names no sampling values gets the ones Qwen recommends: temperature 1.0 and top-p 0.95 with thinking, 0.7 and 0.8 without, top-k 20 in both. Values in the request win, then those given to `magma serve`. A request can also carry llama.cpp's three penalties, `repeat_penalty` (or `repetition_penalty`), `frequency_penalty` and `presence_penalty`, counted over the last 64 tokens or over `repeat_last_n`. None is applied unless asked for: Qwen suggests a presence penalty of 1.5 without thinking, which here made replies about 5% slower with the drafter and did not lower repetition on replies of 500 tokens. OpenAI clients take `http://127.0.0.1:8080/v1` as base URL.

## Main server options

`magma help serve` lists them all; `magma help` shows the everyday commands, `magma help advanced` the others.

| Option | Effect |
| --- | --- |
| `--port <port>` | the port, by default 8080 |
| `-c <positions>` | the context, by default 32,768 |
| `--memory <GiB>` | the most the engine holds; by default it follows the free memory |
| `--state-dir <dir>` | keeps prompt states on disk, so a resumed conversation skips its prompt; `setup` proposes `~/.magma/states`. Keep the folder private |
| `--no-draft` | turns the drafter off |

## Tested models

These files have been run with magma on an M1 Pro with 16 GB. Each name links to the page the file is downloaded from.

| Model | magma | Download | 8K, read / decode | 128K, read / decode | 256K, read / decode | Closeness to the original | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B, IQ2_S with EXL3 experts](https://huggingface.co/volcanicminds/Qwen4-35B-A3B-IQ2_S-EXL3-magma) | 0.2.7 | 24.3 GB | 567 / 92 | 550 / 93 | 530 / 73 | 92.2% | the model `setup` proposes ([what it is](#the-exl3-experts)) |
| [Qwen4-35B-A3B, IQ2_S](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) | 0.2.0 | 24.5 GB | 516 / 78 | 507 / 71 | 483 / 60 | 90.2% | `magma setup qwen4-iq2s` |
| [Qwen4-35B-A3B QUASAR, IQ2_S](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) | 0.1.4 | 13.4 GB | 502 / 72 | 491 / 61 | 468 / 54 | 92.0% | separate n-gram table; needs magma 0.1.4 |
| [Qwen4-35B-A3B GSQ-RCO, IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 0.1.4 (128K: 0.1.3) | 13.4 GB | 514 / 70 | 483 / 57 | 478 / 54 | 91.4% | separate n-gram table |
| [Qwen4-35B-A3B GSQ-RCO, IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 0.1.4 | 15.5 GB | 502 / 63 | 495 / 56 | 470 / 47 | 93.1% | separate n-gram table |
| [Swift-Qwen4-35B-A3B, IQ2_S](https://huggingface.co/bartowski/ukisai_Swift-Qwen4-35B-A3B-GGUF) | 0.1.4 | 24.5 GB | 521 / 71 | 507 / 64 | 482 / 55 | not measured | fine-tune of Qwen4-35B-A3B |
| [Ornith-1.5-35B-A3B, IQ2_S](https://huggingface.co/bartowski/Ornith-1.5-35B-A3B-GGUF) | 0.1.4 | 11.5 GB | 563 / 50 | 176 / 25 | 100 / 17 | not measured | no drafter, which is for Qwen4 models only |

Speeds are in tokens a second: the prompt read, then the decode. The magma column is the version they were measured on, the latest there is for each model. All were taken from 23 December 2026 to 2 January 2027, with code prompts of 7,936 (8K), 130,816 (128K) and 261,888 (256K) tokens, 256 tokens decoded, a memory budget of 10.4 GB at 8K and 10.5 GB beyond, and the GPU wired limit at 13,312 MiB. At each length every model decoded the same text, one that Splash wrote. [Performance](#performance) has two of them at 256K, which is why the default model's decode differs there. At 128K and beyond Ornith's context takes the memory its experts would use, so it reads more of them from the SSD and slows down more than the others.

Closeness to the original is how often the model's most likely next token is also the first choice of Qwen4-35B-A3B at Q5_K_M, a much less compressed copy, over 15,345 tokens of code. It measures how much of the original the compression keeps. How well each model does a task has not been compared here.

The QUASAR and GSQ-RCO files come without the n-gram table that Qwen4 needs. The figures above were taken with the table inside the plain IQ2_S file (`magma setup qwen4-iq2s`), which `--ple` names. `setup` does not prepare these files yet, so they are added by hand, with the drafter that `setup` made for Qwen4:

```sh
magma add <QUASAR or GSQ-RCO gguf, part 00001> quasar \
  --ple <Qwen4-35B-A3B-IQ2_S.gguf> \
  --dflash ~/.magma/drafters/qwen4-35b-a3b-dflash2-q4_k.gguf
magma ahead quasar
magma serve quasar
```

### The EXL3 experts

The default model is the plain IQ2_S file with other experts, in EXL3, which come from two copies of the same model by Mia-AiLab. Layers 0 to 38 have them [at 2 bits a weight](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw) and the last one, layer 39, [at 3 bits](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw). All the experts take 8.2 GB against the plain file's 10.1, so more of them stay in memory, and the 2-bit ones are quicker to unpack when several tokens are checked together. The scales of the 2-bit ones are then refitted, one factor for each channel, on Italian, English, code and conversations with tools, to bring their results nearer to those of 4-bit experts.

The file also holds a second copy, at 3 bits, of 1,024 of the 9,984 experts in layers 0 to 38, 1.2 GB in all. They were chosen by how often prose, code and agents' work use them and by how much their layer gains from more bits. magma reads them when it starts, the most useful first, into at most a sixth of the memory it has for the experts, and keeps them there; the others come from the SSD at 2 bits when the text needs them. A memory budget of 10.5 GB holds nearly all of them with 8K tokens of context, 843 with 128K and 630 with 256K. Those left out are used at 2 bits like the rest. This file needs magma 0.2.6 or later.

It was compared with the plain file beyond code, both against the same model with 4-bit experts, by how often the first choice is the same:

| Text | Plain IQ2_S | Default model |
| --- | --- | --- |
| Italian prose | 77.7% | 81.9% |
| English prose | 84.1% | 87.2% |
| Conversations with tools | 80.7% | 85.1% |

On four coding tasks run three times each, the plain file and the default of 0.2.1 both passed 11 runs of 12. With so few runs only a large difference would show.

The 1,024 experts at 3 bits are new in 0.2.6. The default of 0.2.5 had five whole layers at 3 bits instead. In the same memory and with all 1,024 held, the mean KL divergence is now 18% lower on code, 14% on the Italian text and 10% on conversations, and on the English one the difference is within the error of the measure. With 468 held, about what a budget of 6.4 GB allows, it is 7% lower on code and 12% on the Italian text. The file is 1.2 GB larger. Models already set up stay as they are: to add the new one, run `magma setup` and choose the first download. `magma rm <name>` removes the old one.

`magma mix` puts the experts of whole layers in a file, so it cannot add those 1,024. It can make the mix that 0.2.5 had, without the refit, from the plain file, three of the 2-bit copy's twelve parts (12.9 GB) and two of the 3-bit copy's thirteen (8.5 GB):

```sh
for n in 10 11 12; do
  curl -L --create-dirs -o exl3-2/model-000$n-of-00012.safetensors \
    https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw/resolve/6d9443886679227410c938d8654bedc0a6cfd12c/model-000$n-of-00012.safetensors
done
for n in 11 13; do
  curl -L --create-dirs -o exl3-3/model-000$n-of-00013.safetensors \
    https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw/resolve/4a31d1e49db5238f681422d20cdde046bf132a46/model-000$n-of-00013.safetensors
done
magma mix <Qwen4-35B-A3B-IQ2_S.gguf> exl3-2 0-38 2bit.gguf
magma mix 2bit.gguf exl3-3 16,33,37-39 2-3bit.gguf
magma setup 2-3bit.gguf
```

The result takes 23.1 GB and needs none of the files it was made from, `2bit.gguf` included.

## Quantizations

A GGUF named after one quantization usually holds several, one for each kind of matrix, and `magma mix` can add others by layer. magma reads these for the experts, the part of the model that is streamed from the SSD. The sizes are those of Qwen4-35B-A3B, which has 10,240 experts of 3.1 million weights each. The last column is how many of them a cache of 6 GB holds, about what a memory budget of 10.5 GB leaves at 128K tokens of context: the others are read from the SSD when the text needs them.

| Format | Bits a weight | One expert | One layer, 256 experts | All 40 layers | Experts in a 6 GB cache |
| --- | --- | --- | --- | --- | --- |
| IQ1_S | 1.5625 | 0.61 MB | 157 MB | 6.3 GB | 95% |
| IQ1_M | 1.75 | 0.69 MB | 176 MB | 7.0 GB | 85% |
| EXL3, 2 bits | 2 | 0.79 MB | 201 MB | 8.1 GB | 75% |
| IQ2_XXS | 2.0625 | 0.81 MB | 208 MB | 8.3 GB | 72% |
| IQ2_XS | 2.3125 | 0.91 MB | 233 MB | 9.3 GB | 64% |
| IQ2_S | 2.5625 | 1.01 MB | 258 MB | 10.3 GB | 58% |
| Q2_K | 2.625 | 1.03 MB | 264 MB | 10.6 GB | 57% |
| EXL3, 3 bits | 3 | 1.18 MB | 302 MB | 12.1 GB | 50% |
| IQ3_XXS | 3.0625 | 1.20 MB | 308 MB | 12.3 GB | 49% |
| IQ3_S | 3.4375 | 1.35 MB | 346 MB | 13.8 GB | 43% |
| IQ4_XS | 4.25 | 1.67 MB | 428 MB | 17.1 GB | 35% |
| Q4_0 | 4.5 | 1.77 MB | 453 MB | 18.1 GB | 33% |
| Q4_K | 4.5 | 1.77 MB | 453 MB | 18.1 GB | 33% |

More bits keep more of the original model and take more reads from the SSD. The default model has EXL3 at 2 bits in 39 layers and at 3 bits in the last, 8.2 GB of experts in all, and a second copy at 3 bits of the 1,024 experts where it helps most. EXL3 is read for the experts only, at 2 or 3 bits. At 2 bits its experts stay closer to the original than those of the plain IQ2_S file, which take a quarter more space, and they are quicker to unpack when several tokens are checked together.

The other tensors, which stay in GPU memory, can be in any of the GGUF formats above, or in Q5_K (5.5 bits), Q6_K (6.56), Q8_0 (8.5), BF16 (16) and F32 (32). F16 and IQ4_NL are read where Qwen4 has them, in its n-gram part. Q3_K, Q4_1, Q5_0, Q5_1 and the ternary formats are not read: `magma` names the first tensor it cannot use and stops.

## Open WebUI

In Open WebUI's admin settings, under Connections, add an OpenAI-compatible one with the address below. The API key can stay empty. The model you serve then appears in the list of models.

| Open WebUI | Server | Address |
| --- | --- | --- |
| in Docker Desktop | `magma serve --docker` | `http://host.docker.internal:8080/v1` |
| installed with `pip` or `uvx` | `magma serve --port 8081` | `http://127.0.0.1:8081/v1` |

`--docker` lets the server answer programs in containers on this Mac. `setup` asks about it: after a yes, `magma serve` is enough. The second row changes the port because Open WebUI takes 8080 for itself.

## Claude Code

Claude Code needs a context of at least 65,536 tokens. Start the server in a terminal of its own, then Claude Code in another:

```sh
magma serve --port 8080 -c 65536
```

```sh
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536 ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local \
  ANTHROPIC_MODEL=magma ANTHROPIC_DEFAULT_HAIKU_MODEL=magma claude
```

## License

MIT (`LICENSE`), copyright Volcanic Minds, written by Davide Morra. Code that follows llama.cpp and ggml (MIT) and Splash (Apache-2.0) is credited in `THIRD_PARTY_NOTICES.md` and in the files it is in. The models and the drafter keep their own licences: Apache-2.0 for Qwen4-35B-A3B and its drafter, MIT for Ornith.
