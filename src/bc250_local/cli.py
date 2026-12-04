"""bc250-local: run local LLMs on an AMD BC-250, Ollama-style."""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__, chat, models, paths, runtime, server, stats
from .registry import MODELS, resolve


def gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


def cmd_setup(a):
    runtime.setup(jobs=a.jobs, clean=a.clean)


def cmd_pull(a):
    models.pull(resolve(a.model))


def cmd_list(a):
    rows = [("NAME", "SIZE", "STATUS", "DESCRIPTION")]
    for m in MODELS.values():
        if models.local_files(m):
            status = "ready" if models.is_verified(m) else "downloaded"
        else:
            have = models.downloaded_bytes(m)
            status = f"{100 * have / m.size:.0f}% downloaded" if have else "-"
        rows.append((m.name, gb(m.size), status, m.description))
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)) + "  " + r[3])


def _ensure_pulled(m):
    if models.local_files(m) is None:
        print(f"{m.name} is not downloaded yet.")
        models.pull(m)


def cmd_run(a):
    m = resolve(a.model)
    _ensure_pulled(m)
    r = server.start(m, a.host, a.port, a.ctx, a.extra)
    if a.prompt or not sys.stdin.isatty():
        text = " ".join(a.prompt) if a.prompt else sys.stdin.read()
        chat.complete(r.url, m.name, [{"role": "user", "content": text}], a.think, a.verbose)
    else:
        chat.repl(r.url, m.name, a.think, a.verbose)
    print(f"{m.name} stays loaded at {r.url}/v1. Unload it with: bc250-local stop", file=sys.stderr)


def cmd_serve(a):
    m = resolve(a.model)
    _ensure_pulled(m)
    if a.detach:
        r = server.start(m, a.host, a.port, a.ctx, a.extra)
        print(f"{m.name} serving at {r.url}/v1 (log: {r.log})")
    else:
        server.serve_foreground(m, a.host, a.port, a.ctx, a.extra)


def cmd_ps(a):
    rs = server.running()
    if not rs:
        print("No models running.")
        return
    print(f"{'NAME':<16}{'PID':<9}{'STATUS':<10}URL")
    for r in rs:
        status = {200: "ready", 503: "loading"}.get(server.health(r.url), "starting")
        print(f"{r.model:<16}{r.pid:<9}{status:<10}{r.url}/v1")


def cmd_stop(a):
    rs = server.running()
    if a.model:
        name = resolve(a.model).name
        rs = [r for r in rs if r.model == name]
    if not rs:
        print("Nothing to stop.")
    for r in rs:
        server.stop(r)
        print(f"Stopped {r.model}")


def cmd_stats(a):
    names = [resolve(a.model).name] if a.model else [r.model for r in server.running()]
    if not names:
        raise SystemExit("No models running. Start one with `bc250-local run` or `serve`.")
    for name in names:
        s = stats.read(name)
        print(f"{name}")
        print(stats.report(s) if s else "  no expert statistics yet (generate some tokens first)")


def cmd_rm(a):
    m = resolve(a.model)
    r = server.find(m)
    if r:
        server.stop(r)
    models.remove(m)


def cmd_doctor(a):
    ok = True

    def line(good, label, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else '!!'}] {label}{': ' + detail if detail else ''}")

    print("System")
    try:
        out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=30).stdout
        gpus = sorted(set(re.findall(r"deviceName\s*=\s*(.+)", out)))
        line(bool(gpus), "Vulkan GPU", ", ".join(g.strip() for g in gpus) or "none found")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        line(False, "Vulkan GPU", "vulkaninfo not found (install vulkan-tools)")
    mem = dict(re.findall(r"(\w+):\s+(\d+) kB", Path("/proc/meminfo").read_text()))
    line(True, "Memory", f"{int(mem['MemTotal']) / 2**20:.1f} GiB total, "
                         f"{int(mem['MemAvailable']) / 2**20:.1f} GiB available")
    hf_cache = models.cache_dir()
    probe = hf_cache if hf_cache.exists() else Path.home()
    free = shutil.disk_usage(probe).free
    line(True, "Model storage", f"{hf_cache} ({gb(free)} free)")

    print("Runtime")
    missing = runtime.missing_tools()
    line(not missing or paths.LLAMA_SERVER.exists(), "Build tools",
         "all found" if not missing else "missing " + ", ".join(missing))
    commit = runtime.installed_commit()
    built = paths.LLAMA_SERVER.exists()
    line(built, "llama-server", str(paths.LLAMA_SERVER) if built else "not built; run `bc250-local setup`")
    for patch in runtime.PATCHES:
        applied = built and subprocess.run(
            ["git", "-C", str(paths.LLAMA_SRC), "apply", "--reverse", "--check", str(patch)],
            capture_output=True).returncode == 0
        line(applied, f"patch {patch.stem}", "applied" if applied else "missing; run `bc250-local setup`")
    if built and commit != runtime.LLAMA_COMMIT:
        line(False, "llama.cpp version", f"{(commit or '?')[:10]} != pinned {runtime.LLAMA_COMMIT[:10]}; "
                                          "run `bc250-local setup`")

    print("Models")
    for m in MODELS.values():
        files = models.local_files(m)
        need = m.size - models.downloaded_bytes(m)
        if files:
            line(True, m.name, "verified" if models.is_verified(m) else "downloaded, not yet verified")
        else:
            line(free > need, m.name, f"not downloaded; needs {gb(need)} more" +
                 ("" if free > need else " (not enough disk space)"))
    for r in server.running():
        print(f"  [..] running: {r.model} at {r.url}/v1")
    print("All good." if ok else "Some checks need attention.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="bc250-local", description=__doc__)
    p.add_argument("--version", action="version", version=f"bc250-local {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    s = sub.add_parser("setup", help="build the pinned llama.cpp with Vulkan")
    s.add_argument("-j", "--jobs", type=int)
    s.add_argument("--clean", action="store_true", help="rebuild from scratch")
    s.set_defaults(func=cmd_setup)

    s = sub.add_parser("pull", help="download and verify a model")
    s.add_argument("model")
    s.set_defaults(func=cmd_pull)

    s = sub.add_parser("list", aliases=["ls"], help="list models")
    s.set_defaults(func=cmd_list)

    def server_opts(s):
        s.add_argument("model")
        s.add_argument("--host", default=paths.HOST)
        s.add_argument("--port", type=int, default=paths.PORT)
        s.add_argument("--ctx", type=int, help="context length in tokens")
        s.add_argument("--llama-arg", dest="extra", action="append", default=[], metavar="ARG",
                       help="extra llama-server argument (repeatable), e.g. --llama-arg=--moe-cache-mib=4096")

    s = sub.add_parser("run", help="chat with a model (starts it if needed)")
    server_opts(s)
    s.add_argument("prompt", nargs="*", help="one-shot prompt; omit for interactive chat")
    s.add_argument("--think", choices=chat.EFFORTS, default="high", help="reasoning effort")
    s.add_argument("--verbose", action="store_true", help="print token rates")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="serve a model on an OpenAI-compatible API")
    server_opts(s)
    s.add_argument("-d", "--detach", action="store_true", help="run in the background")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("ps", help="list running models")
    s.set_defaults(func=cmd_ps)

    s = sub.add_parser("stop", help="stop a running model (all if none given)")
    s.add_argument("model", nargs="?")
    s.set_defaults(func=cmd_stop)

    s = sub.add_parser("stats", help="expert hit rate: GPU cache vs RAM vs SSD")
    s.add_argument("model", nargs="?")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("rm", help="delete a downloaded model")
    s.add_argument("model")
    s.set_defaults(func=cmd_rm)

    s = sub.add_parser("doctor", help="check the system, runtime and models")
    s.set_defaults(func=cmd_doctor)

    a = p.parse_args(argv)
    try:
        a.func(a)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
