"""Where bc250-local keeps its files (XDG locations, overridable by env vars)."""
import os
from pathlib import Path


def _xdg(var: str, default: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / default)


DATA = Path(os.environ.get("BC250_LOCAL_HOME") or _xdg("XDG_DATA_HOME", ".local/share") / "bc250-local")
STATE = _xdg("XDG_STATE_HOME", ".local/state") / "bc250-local"

LLAMA_SRC = DATA / "llama.cpp"
LLAMA_BUILD = LLAMA_SRC / "build"
LLAMA_SERVER = Path(os.environ.get("BC250_LOCAL_LLAMA_SERVER") or LLAMA_BUILD / "bin/llama-server")

RUN = STATE / "run"        # one JSON file per running server
LOGS = STATE / "logs"
VERIFIED = STATE / "verified"  # sha256 markers so models are hashed only once

HOST = os.environ.get("BC250_LOCAL_HOST", "127.0.0.1")
PORT = int(os.environ.get("BC250_LOCAL_PORT", "11435"))
