# bc250-local

Run large Mixture-of-Experts models on an **AMD BC-250** (Cyan Skillfish APU,
16 GB unified memory) with an Ollama-style CLI. It builds a pinned
[llama.cpp](https://github.com/ggml-org/llama.cpp) with the Vulkan backend,
downloads pinned, checksummed GGUF files, and serves an OpenAI-compatible API.

**Models bigger than memory.** Qwen4 35B-A3B at 4-bit is 32 GB, twice the
BC-250's RAM. Only ~3B parameters are active per token, so the expert weights
stay in the model file on the SSD and RAM acts as a cache for them:

- `--load-mode mmap` maps the GGUF instead of copying it into memory. The Linux
  page cache keeps the experts that are actually used in RAM and evicts cold
  ones under pressure.
- `--cpu-moe` keeps routed experts in that mmapped host memory, while
  attention, shared experts and the KV cache run on the GPU.
- `--moe-cache-mib` keeps a GPU-side cache of hot experts.
- Qwen4's 11.5 GB n-gram "engram" table (the second GGUF shard) is read
  lazily from disk (`--lazy-mode on`, `-ot per_layer_token_embd=CPU`).

A fast NVMe SSD matters: cache misses are SSD reads.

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

## Models

| Name (aliases) | Source | Size |
|---|---|---|
| `qwen4-35b-a3b` (`qwen4`, `qwen4:35b`) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-IQ4_XS, rev `85a5118` | 32.0 GB |

Models are defined in [`src/bc250_local/registry.py`](src/bc250_local/registry.py):
repository, revision, file sizes and SHA-256, plus the llama-server flags.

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
