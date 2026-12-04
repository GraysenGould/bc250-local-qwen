"""Interactive and one-shot chat against a running server (OpenAI chat completions API)."""
import json
import sys
import time
import urllib.request

from . import stats

DIM, RESET = ("\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "")
EFFORTS = ("off", "low", "high", "xhigh")

HELP = """Commands:
  /think off|low|high|xhigh   set reasoning effort
  /clear                      forget the conversation
  /bye                        exit"""


def complete(url: str, model: str, messages: list[dict], think: str, verbose: bool) -> str:
    body = {"model": model, "messages": messages, "stream": True,
            "chat_template_kwargs": ({"enable_thinking": False} if think == "off"
                                     else {"reasoning_effort": think})}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    answer, thinking, timings = [], False, None
    before = stats.read(model)
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            timings = chunk.get("timings") or timings
            if not chunk.get("choices"):
                continue
            delta = chunk["choices"][0].get("delta", {})
            if r := delta.get("reasoning_content"):
                if not thinking:
                    print(DIM, end="")
                    thinking = True
                print(r, end="", flush=True)
            if c := delta.get("content"):
                if thinking:
                    print(RESET + "\n", end="")
                    thinking = False
                answer.append(c)
                print(c, end="", flush=True)
    print(RESET if thinking else "", flush=True)
    if verbose and timings:
        print(f"{DIM}prompt: {timings['prompt_n']} tok @ {timings['prompt_per_second']:.1f} tok/s | "
              f"output: {timings['predicted_n']} tok @ {timings['predicted_per_second']:.1f} tok/s{RESET}")
    if verbose:
        time.sleep(0.3)  # the server rewrites the counters at most every 250 ms
    if verbose and (d := stats.delta(before, stats.read(model))):
        print(f"{DIM}{stats.one_line(d)}{RESET}")
    return "".join(answer)


def repl(url: str, model: str, think: str, verbose: bool) -> None:
    messages: list[dict] = []
    print(f"Chatting with {model}. Type /? for help, /bye to exit.")
    while True:
        try:
            text = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text in ("/bye", "/exit", "/quit"):
            return
        if text in ("/?", "/help"):
            print(HELP)
            continue
        if text == "/clear":
            messages.clear()
            print("Cleared.")
            continue
        if text.startswith("/think"):
            level = text.split()[-1]
            if level in EFFORTS:
                think = level
                print(f"Reasoning effort: {think}")
            else:
                print("Usage: /think " + "|".join(EFFORTS))
            continue
        messages.append({"role": "user", "content": text})
        try:
            messages.append({"role": "assistant",
                             "content": complete(url, model, messages, think, verbose)})
        except KeyboardInterrupt:
            print(RESET + "\n[interrupted]")
            messages.pop()
