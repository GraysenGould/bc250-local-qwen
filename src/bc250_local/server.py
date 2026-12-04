"""Start, find and stop llama-server processes."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import models, paths, runtime, stats
from .registry import Model


@dataclass
class Running:
    model: str
    pid: int
    host: str
    port: int
    log: str

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


def _no_swap_prefix() -> list[str]:
    """Run llama-server in a systemd scope that may not use swap, so the OS never pages it out."""
    if shutil.which("systemd-run") and os.environ.get("BC250_LOCAL_NO_SCOPE") != "1":
        probe = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "-p", "MemorySwapMax=0", "true"],
                               capture_output=True)
        if probe.returncode == 0:
            return ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemorySwapMax=0"]
    print("warning: could not disable swap for the server (systemd-run --user unavailable)", file=sys.stderr)
    return []


def command(model: Model, host: str, port: int, ctx: int | None, extra: list[str]) -> list[str]:
    s = model.sampling
    cmd = [str(runtime.require_server()), "-m", str(models.model_path(model)),
           "--alias", model.name, "--host", host, "--port", str(port),
           "-c", str(ctx or model.ctx), "-np", "1", "-ngl", "99", "-fa", "on",
           "--jinja", "--metrics", *model.args]
    for flag, key in (("--temp", "temperature"), ("--top-p", "top_p"),
                      ("--top-k", "top_k"), ("--min-p", "min_p")):
        if key in s:
            cmd += [flag, str(s[key])]
    return cmd + extra


def environment(model: Model) -> dict:
    f = stats.stats_file(model.name)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.unlink(missing_ok=True)
    return {**os.environ, "LLAMA_MOE_STATS_FILE": str(f)}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def health(url: str) -> int | None:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code  # 503 while loading
    except OSError:
        return None


def running() -> list[Running]:
    out = []
    if paths.RUN.exists():
        for f in sorted(paths.RUN.glob("*.json")):
            try:
                r = Running(**json.loads(f.read_text()))
            except (ValueError, TypeError):
                continue  # not a server record
            if _alive(r.pid):
                out.append(r)
            else:
                f.unlink(missing_ok=True)
    return out


def find(model: Model) -> Running | None:
    return next((r for r in running() if r.model == model.name), None)


def serve_foreground(model: Model, host: str, port: int, ctx: int | None, extra: list[str]) -> None:
    cmd = _no_swap_prefix() + command(model, host, port, ctx, extra)
    print(f"Serving {model.name} at http://{host}:{port}/v1 (OpenAI-compatible). Ctrl+C to stop.",
          flush=True)
    os.execvpe(cmd[0], cmd, environment(model))


def start(model: Model, host: str, port: int, ctx: int | None, extra: list[str],
          timeout: float = 1800) -> Running:
    """Start a background server for `model`, stopping any other model first (16 GB is shared)."""
    current = find(model)
    if current:
        return current
    for other in running():
        print(f"Stopping {other.model} to free memory")
        stop(other)
    if health(f"http://{host}:{port}") is not None:
        raise SystemExit(f"Port {port} is already in use. Pick another with --port.")

    cmd = _no_swap_prefix() + command(model, host, port, ctx, extra)
    paths.RUN.mkdir(parents=True, exist_ok=True)
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    log = paths.LOGS / f"{model.name}.log"
    with open(log, "wb") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=environment(model),
                                stdin=subprocess.DEVNULL, start_new_session=True)
    r = Running(model.name, proc.pid, host, port, str(log))
    (paths.RUN / f"{model.name}.json").write_text(json.dumps(r.__dict__) + "\n")

    print(f"Loading {model.name} ...", end="", flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            (paths.RUN / f"{model.name}.json").unlink(missing_ok=True)
            tail = Path(log).read_text(errors="replace").splitlines()[-25:]
            raise SystemExit("\nllama-server exited during load:\n" + "\n".join(tail) + f"\n\nFull log: {log}")
        if health(r.url) == 200:
            print(" ready", flush=True)
            return r
        time.sleep(1)
        print(".", end="", flush=True)
    stop(r)
    raise SystemExit(f"\nTimed out waiting for the server. Log: {log}")


def stop(r: Running, wait: float = 30) -> None:
    try:
        os.killpg(r.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + wait
    while _alive(r.pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    if _alive(r.pid):
        os.killpg(r.pid, signal.SIGKILL)
    (paths.RUN / f"{r.model}.json").unlink(missing_ok=True)
