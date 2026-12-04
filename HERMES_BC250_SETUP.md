# Hermes on the BC-250

**Historical Qwen setup:** the Gemma migration supersedes the model and backend
service described below. See [the current handoff](gemma/BC250_HANDOFF.md).
The validation results here refer to Qwen, not Gemma.

Configured on 2026-09-14. Hermes lives in `~/.hermes/hermes-agent` (version
0.20.0); its live configuration is `~/.hermes/config.yaml`.

Run `hermes` as usual. The CLI and the existing Telegram gateway now use
`qwen3.5-9b-dflash-lossless` at `http://127.0.0.1:8092/v1`.

## Model and context

The backend uses the existing Qwen3.5-9B Q4_K_M target and DFlash Q4_K_M draft,
Vulkan offload, four draft tokens, strict verification (`BC250_LOSSY_GAP=0`),
greedy generation, and thinking disabled. The native GGUF Jinja template and
llama.cpp parser provide OpenAI-compatible structured tool calls and tool results.
The target and draft caches keep their original f16 precision.

Both server and Hermes have **65,536 tokens**, with one inference slot so the
context is not divided between parallel requests. Concurrent calls queue.
Hermes has an **8,192-token response cap** and an explicit **32,768-token
compression trigger**. The explicit token cap matters: this Hermes version
raises percentage-only compression thresholds for small-context models.
Compression uses the same local model and context window. Model request/stale
timeouts are 1,800 seconds; compression has a 900-second model timeout and
600-second inactivity / 1,200-second overall context-operation limits.

The previous setup used the unrecognized `ollama` provider name, a 64,000-token
configured limit, and cached Ollama entries advertising 65,536 and 262,144 tokens.
The new distinct alias and explicit context setting avoid inheriting those entries.
Old model cache entries remain available for the old Ollama setup.

Automatic title generation is disabled because its separate inference call
evicted the conversation prefix during testing and caused a full prompt reread.
Normal conversation prefix caching remains active. Server-side context shifting
is disabled so oversized inputs fail instead of silently discarding history.

Lossless speculative verification and conversation compression are separate:
Hermes still summarizes old conversation turns when its context fills.

## Persistent services

All three services are active under the user's systemd manager:

* `qwen-bc250-hermes.service`: backend; enabled at login/boot with existing linger.
* `hermes-browser.service`: dedicated headless Chromium, with its own profile at
  `~/.hermes/browser-profile`; CDP listens on `127.0.0.1:9222`.
* Existing `hermes-gateway.service`: retains its messaging configuration and now
  starts after the backend and browser. The backend startup check verifies the
  model alias, full context, and single slot before declaring readiness.

The inference API listens only on `127.0.0.1:8092`. Its CORS origins are restricted
to localhost. Port 8091 remains available for the original experiment harness.
Do not run a second GPU model simultaneously unless memory use has been checked.

```bash
hermes
systemctl --user status qwen-bc250-hermes hermes-browser hermes-gateway
journalctl --user -u qwen-bc250-hermes -f
systemctl --user restart qwen-bc250-hermes
```

Service definitions are copied into `systemd/` in this repository. Their live
copies are in `~/.config/systemd/user/`; the gateway dependency is the drop-in
`hermes-gateway.service.d/bc250-backend.conf`. The backend launcher is
`serve-qwen-bc250-hermes.sh`.

## Agent capabilities and validation

The existing local terminal, file editing, code execution, memory, skills, todo,
and session tools remain configured. The Python code-execution tool was tested
successfully (`results/hermes-bc250-code-execution.json`).

Browser tools use Hermes' built-in `browser_navigate`, snapshot, click, fill,
and related tools against the dedicated Chromium service. In this Hermes
version, `browser.backend: 'off'` disables the browser-use CLI override and
selects these built-in tools; it does **not** disable browser capabilities.
`agent-browser` 0.37.1 is installed separately in `~/.hermes/browser-runtime`,
with its native Linux binary linked at `~/.local/bin/agent-browser`. This avoids
changing the Hermes checkout or depending on the JavaScript launcher's Node
version. The native tool successfully navigated to `https://example.org` and
returned its title and accessibility snapshot.

The original browser-use interface worked when called directly, but the model
wasted calls generating comments and raw Python `document.title` references.
Those failures are retained in `results/hermes-bc250-browser-agent-before.json`.
The built-in browser tools provide a simpler model interface; the temporary
browser instruction overlay was removed from the final configuration.
The model endpoint is text-only: browser DOM extraction works, while screenshot
vision would require a separate vision backend. Optional paid search/image
services still require their own credentials; browser navigation works locally.

A real CLI coding session created `sum_squares.py`, wrote three unit tests,
executed them, and inspected passing output. Independent execution also passed
all three. That deliberately bounded eight-iteration fixture reached its limit
after Hermes' verification-on-stop mechanism requested additional ad-hoc checks;
the complete transcript and caveat are in `results/hermes-bc250-coding-smoke.json`.

**The final agent test passed cleanly with the built-in browser tools.** Hermes
made one terminal call (three unit tests passed) and one `browser_navigate`
call (navigated from example.org to example.com), then returned the correct
URL and title and stopped normally. There were two model API calls, no tool
errors, and no iteration-budget exhaustion. The transcript is in
`results/hermes-bc250-agent-final.json`; the final settings and service audit
are in `results/hermes-bc250-setup.json`.

Long context and compression checks are reproducible with:

```bash
python3 verify_hermes_bc250_context.py
PYTHONPATH="$HOME/.hermes/hermes-agent" \
  "$HOME/.hermes/hermes-agent/venv/bin/python" verify_hermes_bc250_compression.py
```

These send real inference requests; run them while the model is otherwise idle.
The compression check uses a temporary Hermes home and synthetic conversation,
preserving the real user's conversation and memory.

The actual compression test resolved the expected 65,536 / 32,768 / 8,192
context/trigger/output settings and summarized 101 messages into 23. The test
marker and expected sum survived, with no API error or fallback. Results:
`results/hermes-bc250-compression.json`.

The capacity test successfully recovered both markers from a **62,034-token
input**. An **81,012-token** request returned HTTP 400 with the explicit
65,536-token limit; no silent truncation occurred. The full API result, timing,
and overflow response are saved in `results/hermes-bc250-context.json`.
This capacity test reused 13,312 tokens from an earlier canceled padding probe;
the remaining 48,722 tokens took 355 seconds to process. Its 16-token marker
answer decoded at 15.82 tok/s. This is a capacity/retrieval check, not a stable
throughput benchmark.

The original 72.39 tok/s lossless benchmark used short coding prompts and a 4K
allocation. Full Hermes prompts are much larger: approximately 21K tokens in
the first CLI test, with roughly 85 seconds of cold prompt processing. Long
context generation is slower; the short benchmark rate is not an agent latency
guarantee. Subsequent turns reuse the cached prefix when it is available.

## Restore the previous connection

The untouched original configuration is backed up at
`~/.hermes/config.yaml.bak.20260914_212124_pre-dflash`. To revert, restore that
file to `~/.hermes/config.yaml`, remove the gateway's `bc250-backend.conf`
drop-in, disable/stop the two new services, reload systemd, and restart the
gateway. The original Ollama service and models were preserved.

The integration follows the installed Hermes code and the upstream
[custom endpoint configuration](https://github.com/NousResearch/hermes-agent/blob/main/website/docs/integrations/providers.md)
and [llama.cpp function-calling interface](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md).
Browser runtime installation follows [agent-browser's upstream instructions](https://github.com/vercel-labs/agent-browser).
