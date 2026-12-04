"""Download, verify, locate and remove models (stored in the shared Hugging Face cache)."""
import hashlib
import json
import os
from pathlib import Path

from . import paths
from .registry import Model


def _hub():
    try:
        import huggingface_hub
    except ImportError:
        raise SystemExit("huggingface_hub is missing. Reinstall bc250-local (pipx install .)")
    return huggingface_hub


def local_files(model: Model) -> list[Path] | None:
    """Paths of the model's files in the HF cache, or None if any is missing or incomplete."""
    hub = _hub()
    found = []
    for f in model.files:
        p = hub.try_to_load_from_cache(model.repo, f.path, revision=model.revision)
        if not isinstance(p, str) or os.path.getsize(p) != f.size:
            return None
        found.append(Path(p))
    return found


def cache_dir() -> Path:
    _hub()
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE)


def downloaded_bytes(model: Model) -> int:
    """Bytes on disk for this model, counting partial downloads."""
    cache = cache_dir() / ("models--" + model.repo.replace("/", "--")) / "blobs"
    wanted = {f.sha256 for f in model.files}
    total = 0
    if cache.exists():
        for blob in cache.iterdir():
            if blob.name.split(".")[0] in wanted:
                total += blob.stat().st_size
    return total


def _marker(model: Model) -> Path:
    return paths.VERIFIED / f"{model.name}-{model.revision[:12]}.json"


def is_verified(model: Model) -> bool:
    return _marker(model).exists() and local_files(model) is not None


def verify(model: Model, force: bool = False) -> None:
    files = local_files(model)
    if files is None:
        raise SystemExit(f"{model.name} is not fully downloaded. Run: bc250-local pull {model.name}")
    if is_verified(model) and not force:
        return
    for f, p in zip(model.files, files):
        print(f"Verifying {p.name} ...", flush=True)
        h = hashlib.sha256()
        with open(p, "rb") as stream:
            while chunk := stream.read(16 << 20):
                h.update(chunk)
        if h.hexdigest() != f.sha256:
            raise SystemExit(f"Checksum mismatch for {f.path}: got {h.hexdigest()}. "
                             f"Delete it with `bc250-local rm {model.name}` and pull again.")
    paths.VERIFIED.mkdir(parents=True, exist_ok=True)
    _marker(model).write_text(json.dumps({"files": [str(p) for p in files]}) + "\n")
    print("Checksums OK")


def pull(model: Model) -> None:
    hub = _hub()
    print(f"Pulling {model.name} ({model.size / 1e9:.1f} GB) from {model.repo}")
    hub.snapshot_download(model.repo, revision=model.revision,
                          allow_patterns=[f.path for f in model.files])
    verify(model)


def model_path(model: Model) -> Path:
    """The first shard; llama.cpp loads the remaining shards from the same directory."""
    verify(model)
    return local_files(model)[0]


def remove(model: Model) -> None:
    hub = _hub()
    info = hub.scan_cache_dir()
    revs = [r.commit_hash for repo in info.repos if repo.repo_id == model.repo
            for r in repo.revisions if r.commit_hash == model.revision]
    if not revs:
        print(f"{model.name} is not downloaded")
        return
    strategy = info.delete_revisions(*revs)
    strategy.execute()
    _marker(model).unlink(missing_ok=True)
    print(f"Removed {model.name}, freed {strategy.expected_freed_size / 1e9:.1f} GB")
