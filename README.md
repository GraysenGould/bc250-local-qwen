# bc250-local

Run large Mixture-of-Experts models on an **AMD BC-250** (Cyan Skillfish APU,
16 GB unified memory) with an Ollama-style CLI. It builds a pinned
[llama.cpp](https://github.com/ggml-org/llama.cpp) with the Vulkan backend,
downloads pinned, checksummed GGUF files, and serves an OpenAI-compatible API.

**Models bigger than memory.** Qwen4 35B-A3B at 4-bit is 32 GB, twice the
BC-250's RAM, but only 8 of its 256 experts per layer run for each token. The
experts live on the SSD, and a fixed **expert cache in GPU memory** holds the
hot ones:

- The cache (8 GiB by default, about 47% of the 17 GB of experts) is allocated
  once by the GPU driver. The OS cannot swap it out or reclaim it.
- Which experts stay cached is decided only by the cache's own policy, by how
  often and how recently each expert was used. The Linux page cache plays no
  part.
- A miss is read from the GGUF with `O_DIRECT`, in parallel, and uploaded into
  the cache. The memory-mapped file is never read for experts.
- Every expert runs on the GPU. The rest of the server runs in a systemd scope
  with `MemorySwapMax=0`, so none of it is swapped either.
- Qwen4's 11.5 GB n-gram "engram" table (the second GGUF shard) is read
  lazily from disk.

This is implemented as a llama.cpp patch,
[`0001-moe-cache-ssd-backing-store.patch`](src/bc250_local/patches/0001-moe-cache-ssd-backing-store.patch),
which `bc250-local setup` applies on top of the pinned commit. On a BC-250
with a SATA SSD, generation runs at about 10 tokens/s (3-bit) or 8.5 tokens/s
(4-bit) with a 94–95% expert hit rate; see [Performance](#performance). Under
memory pressure from other programs, the cache and its hit rate stay the same.

## Install

```bash
pipx install git+https://github.com/GraysenGould/bc250-local-qwen.git
bc250-local doctor     # checks Vulkan, memory, disk, build tools
bc250-local setup      # clones and builds the pinned llama.cpp with Vulkan (~10 min)
```

Build dependencies (`setup` tells you if any are missing):

```bash
sudo dnf install git cmake gcc-c++ ninja-build glslc vulkan-headers vulkan-loader-devel   # Fedora
sudo apt install git cmake g++ ninja-build glslc libvulkan-dev                             # Debian/Ubuntu
```

## Use

```bash
bc250-local pull qwen4                 # 32 GB download, SHA-256 verified
bc250-local run qwen4                  # interactive chat (/think off|low|high|xhigh, /clear, /bye)
bc250-local run qwen4 "Explain mmap"   # one-shot; also reads a prompt from stdin
bc250-local run qwen4 --think off --verbose   # no reasoning, print tokens/s
bc250-local serve qwen4                # foreground OpenAI-compatible server
bc250-local serve qwen4 -d             # background server
bc250-local ps                         # running models
bc250-local stats                      # expert hit rate: GPU cache vs RAM vs SSD
bc250-local stop                       # unload
bc250-local list                       # available / downloaded models
bc250-local rm qwen4                   # delete the download
```

`run` starts the server in the background and leaves it loaded after you exit,
like Ollama. Only one model runs at a time; starting another stops the first.

The API is at `http://127.0.0.1:11435/v1`, model name `qwen4-35b-a3b`:

```bash
curl http://127.0.0.1:11435/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hi"}],
       "chat_template_kwargs":{"reasoning_effort":"low"}}'
```

Options: `--ctx N` (context length, default 32768), `--port`, `--host`, and
`--llama-arg=...` (repeatable) to pass any extra llama-server flag, e.g.
`--llama-arg=--moe-cache-mib=4096`.

## Expert hit rate

For every expert a generated token uses, the patched server records whether
it was already in the expert cache (**hit**) or had to be read from the SSD
(**SSD fetch**). The expert hit rate is hits / (hits + SSD fetches).
`bc250-local stats` shows totals since the server started, and `run --verbose`
shows them for each reply:

```
Expert cache:                 8.0 GiB (GPU, pinned)
Expert lookups:               483038
  cache hits:                     458215   94.9%
  SSD fetches:                     24823    5.1%
Expert hit rate:              94.9%
SSD reads:                    40628 MiB in 137.0 s (297 MiB/s)
```

A warning is printed if any expert was read through the page cache
(`fallback`) or a batch skipped the cache (`bypass`). Neither should happen.
Batches are limited to 32 tokens (`-ub 32`) so prompts also go through the
cache.

To try a different cache size, pass `--llama-arg=--moe-cache-mib=N`. Leave
about 2 GB of RAM for the rest of the system.

## Models

| Name (aliases) | Source | Size |
|---|---|---|
| `qwen4-35b-a3b` (`qwen4`, `qwen4:35b`) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-IQ4_XS, rev `85a5118` | 32.0 GB |
| `qwen4-35b-a3b-q3` (`qwen4:3bit`, `qwen4:q3`) | same repo, UD-Q3_K_XL | 30.9 GB |

The two quants share the 11.5 GB engram shard, so pulling the second one
downloads only 19–21 GB.

Models are defined in [`src/bc250_local/registry.py`](src/bc250_local/registry.py):
repository, revision, file sizes and SHA-256, plus the llama-server flags.

## Performance

Measured on a BC-250 (16 GB, Fedora 44, kernel 6.19) with a KingFast 120 GB
SATA SSD and the default 8 GiB expert cache. Each model was started cold and
given the same six prompts (prose, code, JSON, history, math, story), with
thinking off, up to 300 tokens per reply and a fixed seed.

| | 3-bit (`qwen4:3bit`, UD-Q3_K_XL) | 4-bit (`qwen4`, UD-IQ4_XS) |
|---|---:|---:|
| **Generation, overall** | **10.2 tok/s** | 8.5 tok/s |
| Generation, per prompt | 7.9 – 14.1 tok/s | 6.7 – 12.1 tok/s |
| Expert hit rate | 94.8% | 94.0% |
| Read from SSD | 37.3 GB in 123 s | 47.5 GB in 167 s |
| Prompt processing (short prompts, cold cache) | 2.3 – 8.2 tok/s | 1.7 – 6.8 tok/s |
| Load time | 66 s | 69 s |
| Routed experts (layers 0–39) | 15.0 GiB, 53% fit in cache | 16.3 GiB, 49% fit in cache |
| Other GPU weights | 2.6 GiB | 2.3 GiB |
| Server swap, page-cache fallbacks, bypasses | 0, 0, 0 | 0, 0, 0 |

Both answered the JSON and math prompts correctly; this is a spot check, not a
quality evaluation. Speed rises over a session as the cache learns the hot
experts.

**The SSD is the bottleneck.** At a 95% hit rate a token still misses about
16 of its 320 experts (8 per layer across 40 layers), about 25 MB of reads.
This drive delivers at most about 330 MiB/s of random reads (measured with
`O_DIRECT` at 0.5–8 MiB per read and 1–32 reads in parallel; the SATA link
runs at the full 6 Gb/s), and the server reads at 290–300 MiB/s. That is about
80 ms of each roughly 100 ms token. The GPU cannot overlap it, because each
layer's router picks its experts only after the previous layer finishes.

The 3-bit model is about 20% faster because its experts are 8% smaller (Unsloth's
UD-Q3_K_XL keeps part of each expert at 4-bit). More of them fit in the
cache and each miss reads less, so SSD traffic drops by about 22%.

What would help most:

- A faster SSD. A good SATA SSD reads about 500 MB/s, roughly 1.5× faster
  generation.
- A higher hit rate. Each point of hit rate removes about 20% of SSD traffic,
  so a larger cache (`--llama-arg=--moe-cache-mib=N`) helps if memory allows.

## Files and environment

| What | Where | Override |
|---|---|---|
| Models | Hugging Face cache (`~/.cache/huggingface/hub`) | `HF_HOME` |
| llama.cpp source and build | `~/.local/share/bc250-local/llama.cpp` | `BC250_LOCAL_HOME` |
| Server logs, PID files | `~/.local/state/bc250-local` | `XDG_STATE_HOME` |
| API address | `127.0.0.1:11435` | `BC250_LOCAL_HOST`, `BC250_LOCAL_PORT` |
| llama-server binary | built by `setup` | `BC250_LOCAL_LLAMA_SERVER` |

Models live in the standard Hugging Face cache, so files downloaded with
`hf download` are found automatically.

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/bc250-local doctor
```

## Earlier BC-250 research

The repository also keeps the earlier BC-250 experiments that informed the
defaults: Qwen3.5-9B speculative/lossy decoding
([log](BC250_DECODING_LOG.md), [results](results/bc250-final.md)), Gemma 4
26B-A4B for Hermes ([setup](gemma/BC250.md), [results](results/gemma-bc250.md)),
and the [Hermes integration](HERMES_BC250_SETUP.md). Those scripts are run from
the repository root and are not part of the `bc250-local` package.

## License

[MIT](LICENSE)
