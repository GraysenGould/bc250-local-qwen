"""Fetch and build the pinned llama.cpp with the Vulkan backend."""
import os
import shutil
import subprocess
from pathlib import Path

from . import paths

# Tested on the BC-250. Qwen4 needs llama.cpp >= ggml-org/llama.cpp#33626.
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_COMMIT = "0570c970176489f4e89d9168822e1b0516a349d0"
TARGETS = ("llama-server", "llama-bench")
# Applied in order on top of LLAMA_COMMIT; 0001 adds the expert RAM/SSD hit-rate counters.
PATCHES = sorted((Path(__file__).parent / "patches").glob("*.patch"))

INSTALL_HINT = """\
Install the build dependencies, then rerun `bc250-local setup`:
  Fedora:        sudo dnf install git cmake gcc-c++ ninja-build glslc vulkan-headers vulkan-loader-devel
  Debian/Ubuntu: sudo apt install git cmake g++ ninja-build glslc libvulkan-dev
To use a compiler that isn't on PATH, set CXX (and CC) before running setup."""


def missing_tools() -> list[str]:
    missing = [t for t in ("git", "cmake", "glslc") if not shutil.which(t)]
    cxx = os.environ.get("CXX") or "c++"
    if not shutil.which(cxx):
        missing.append(f"C++ compiler ({cxx})")
    if not any(Path(p, "vulkan/vulkan.h").exists() for p in ("/usr/include", "/usr/local/include")):
        missing.append("Vulkan headers")
    return missing


def installed_commit() -> str | None:
    if not (paths.LLAMA_SRC / ".git").exists():
        return None
    out = subprocess.run(["git", "-C", str(paths.LLAMA_SRC), "rev-parse", "HEAD"],
                         capture_output=True, text=True)
    return out.stdout.strip() or None


def setup(commit: str = LLAMA_COMMIT, jobs: int | None = None, clean: bool = False) -> None:
    missing = missing_tools()
    if missing:
        raise SystemExit("Missing: " + ", ".join(missing) + "\n\n" + INSTALL_HINT)

    paths.DATA.mkdir(parents=True, exist_ok=True)
    src = str(paths.LLAMA_SRC)
    if not (paths.LLAMA_SRC / ".git").exists():
        print(f"Cloning llama.cpp into {src}")
        subprocess.run(["git", "clone", "--filter=blob:none", LLAMA_REPO, src], check=True)
    if installed_commit() != commit:
        subprocess.run(["git", "-C", src, "fetch", "--quiet", "origin"], check=True)
    # Reset to the pinned commit (dropping earlier patches), then apply ours.
    subprocess.run(["git", "-C", src, "checkout", "--quiet", "--force", commit], check=True)
    for patch in PATCHES:
        subprocess.run(["git", "-C", src, "apply", str(patch)], check=True)
    print(f"llama.cpp at {commit[:10]} with {len(PATCHES)} patch(es)")

    build = str(paths.LLAMA_BUILD)
    if clean and paths.LLAMA_BUILD.exists():
        shutil.rmtree(build)
    cfg = ["cmake", "-S", src, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
           "-DGGML_VULKAN=ON", "-DGGML_NATIVE=ON", "-DLLAMA_BUILD_TESTS=OFF",
           "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_OPENSSL=OFF"]
    if shutil.which("ninja"):
        cfg += ["-G", "Ninja"]
    subprocess.run(cfg, check=True)
    jobs = jobs or os.cpu_count() or 4
    subprocess.run(["cmake", "--build", build, "--target", *TARGETS, "-j", str(jobs)], check=True)
    print(f"Built {paths.LLAMA_SERVER}")


def require_server() -> Path:
    if not paths.LLAMA_SERVER.exists():
        raise SystemExit("llama.cpp is not built yet. Run: bc250-local setup")
    return paths.LLAMA_SERVER
