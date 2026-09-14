#!/usr/bin/env python3
"""Build an MLX-compatible Qwen3.5-9B native-MTP drafter."""

import argparse
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download, snapshot_download
from mlx_vlm.split_mtp import split_mtp


ROOT = Path(__file__).resolve().parent
TARGET = "mlx-community/Qwen3.5-9B-4bit"
TARGET_REVISION = "8b2b98c00a6b4d291155e4890773ca8f769aee53"
MTP_REPO = "guru87/Qwen3.5-9B-MTP"
MTP_REVISION = "6f392c0a0ba97eb878283c8e938297eaa31c4cb0"
SOURCE_DIR = ROOT / "models" / "Qwen3.5-9B-MTP-source"
OUTPUT_DIR = ROOT / "models" / "Qwen3.5-9B-4bit-mtp-drafter"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-bits", type=int, choices=[4, 8])
    args = parser.parse_args()
    output = ROOT / "models" / f"Qwen3.5-9B-mtp-q{args.q_bits}" if args.q_bits else OUTPUT_DIR
    if (output / "config.json").is_file() and (output / "model.safetensors").is_file():
        print(f"MTP drafter already prepared: {output}")
        return

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    target_dir = Path(snapshot_download(TARGET, revision=TARGET_REVISION, allow_patterns=["config.json"]))
    shutil.copy2(target_dir / "config.json", SOURCE_DIR / "config.json")
    hf_hub_download(MTP_REPO, "mtp.safetensors", revision=MTP_REVISION, local_dir=SOURCE_DIR)
    kwargs = {"q_bits": args.q_bits, "q_group_size": 64} if args.q_bits else {}
    split_mtp(str(SOURCE_DIR), str(output), block_size=3, **kwargs)
    print(f"Prepared MTP drafter: {output}")


if __name__ == "__main__":
    main()
