"""Download and verify the pinned Linux Gemma GGUF; reuse the BC-250 runtime."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
pin = json.loads((root / 'gemma/bc250-source-pins.json').read_text())
model = root / 'models' / pin['filename']
model.parent.mkdir(exist_ok=True)
if not model.exists():
    url = (f"https://huggingface.co/{pin['repository']}/resolve/"
           f"{pin['revision']}/{pin['filename']}")
    subprocess.run([sys.executable, str(root / 'download_bc250.py'),
                    url, str(model), '48'], check=True, cwd=root)
if model.stat().st_size != pin['bytes']:
    raise SystemExit('Model size mismatch; preserve the file for diagnosis before retrying.')
with model.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
if digest != pin['sha256']:
    raise SystemExit(f'Model checksum mismatch: {digest}')
print(f'Verified {model.name}: {digest}', flush=True)
if not (root / '.runtime/llama.cpp/build/bin/llama-server').exists():
    raise SystemExit('Run ./setup-bc250.sh and ./build-bc250.sh to install the Vulkan runtime.')
