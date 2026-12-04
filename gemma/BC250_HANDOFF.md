# BC-250 compact handoff

## Completed migration (2026-09-15)

- User requested pulling remote changes, resolving conflicts, replacing Qwen with the
  Gemma model from the Mac experiments, and **only light benchmarking**. Do not run
  a full-context benchmark or thermal tests.
- User requested no constant progress updates; report when work is complete.
- Upstream pulled through `0e66834`; README merged automatically. `.gitignore`
  conflict resolved by keeping both `.runtime/` and `.gemma-runtime/` ignored.
- Pre-pull uncommitted BC-250 work was restored and is still uncommitted. Recovery
  stash is retained; its SHA is in ignored `.runtime/pre-gemma-stash.txt`.
- Actual Mac model is **Gemma 4 26B-A4B**, not 36B. Mac Swift/Metal expert caching
  does not run on Linux. BC-250 uses llama.cpp Vulkan; measured results are below.
- Download: `unsloth/gemma-4-26B-A4B-it-GGUF`, revision
  `c099eb48e663fd284577b04978a94ffccb261841`, file
  `gemma-4-26B-A4B-it-UD-IQ4_XS.gguf`, 13,597,177,568 bytes. Expected SHA256:
  `babd1e389d386352f71600765d37390f7dc993fbfad6725caccf996ffe34aecf`.
  Download and SHA256 verification completed successfully; fragments removed.
- Qwen weights retained for recovery; completed download fragments removed to
  make disk space. Old benchmark results must remain preserved.
- Current Hermes config backup path is in `.runtime/pre-gemma-config-backup.txt`.
  Never print `.hermes/.env` secrets. Do not send Telegram test messages.
- Gemma loading, short probes, Hermes tool use and gateway restart all passed.

## Existing infrastructure

- llama.cpp pinned `7cf1c54a96d4e950ffa614b94babf762803a8de7`; Vulkan build under
  `.runtime/llama.cpp/build`, existing patches under `patches/`.
- Model endpoint: `127.0.0.1:8092/v1`, alias `gemma-4-26b-a4b`. One slot.
  Configured and loaded context 65,536, Q4 KV, zero CPU expert layers;
  allocation/startup validation is distinct from long-context quality validation.
- Cap sliding-window checkpoints at **two**. Default 32 grew memory pressure;
  observed checkpoints were ~106 MiB each. Do not silently remove this cap.
- Hermes: `~/.hermes/hermes-agent`, venv there; `~/.hermes/config.yaml`.
  Main and compression model aliases both point to Gemma. Existing compression
  trigger 32,768; max output 8,192; request timeout 1,800 seconds.
- Active/enabled user services: `gemma-bc250-hermes`, `hermes-gateway`, `hermes-browser`.
  `qwen-bc250-hermes` is inactive/disabled.
  Gateway dependency drop-in: `~/.config/systemd/user/hermes-gateway.service.d/bc250-backend.conf`.
- Browser CDP `127.0.0.1:9222`, native browser tools through agent-browser.
- Preserve personal memory/persona, browser and terminal setup. Subagents inherit
  main model; no additional model is needed. No Qwen DFlash draft works with Gemma.

## Verification and results

- Original CPU-expert short Mac prompt: 33.06 tokens/s. Final all-Vulkan 64K Q4
  KV short prompt: **57.12 tokens/s**, 61 input/512 output tokens. The final
  agent configuration does not use speculative decoding or an SSD expert pool.
- Eight CPU expert layers measured 19.20 tokens/s; four measured 30.77. All-GPU
  placement measured 57.48 tok/s at 32K Q8 and 57.12 tok/s at 64K Q4 KV.
- Final Hermes isolated file/terminal task passed in **28.62 s**, two tool calls and
  three model calls, ~4K prompt. Native browser navigation/title check passed.
- Browser restart required removing stale singleton links from an old hostname,
  after verifying the old PID and profile browser were gone. Browser now works.
- Final idle snapshot: ~0.70 GiB available, ~0.54 GiB zram swap used machine-wide.
- No full-context quality/latency benchmark or large compression workload ran.
  Compression settings resolved correctly. No new HumanEval/10% quality claim.
- Summary: `results/gemma-bc250.md`. Deployment evidence:
  `results/hermes-gemma-bc250-setup.json`; raw probes:
  `results/gemma-bc250-light-final.json`; Hermes transcript:
  `results/hermes-gemma-bc250-agent.json`. Setup: `gemma/BC250.md`.
- No required migration work remains. Changes are local/uncommitted; no push.

The short benchmark reuses the Mac coastal-wetlands prompt at 512 output tokens,
temperature 0.2, top-k 64, top-p 0.95, seed 20260721. Other two probes are capped
at 16 and 256 tokens. No large prompt or thermal workload is authorized here.
