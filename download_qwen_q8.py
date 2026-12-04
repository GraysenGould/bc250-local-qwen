"""Download the pinned Q8 GGUF with bounded-memory parallel ranges and SHA verification."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request

REVISION = '3885219b6810b007914f3a7950a8d1b469d598a5'
NAME = 'Qwen3.5-9B-Q8_0.gguf'
URL = f'https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/{REVISION}/{NAME}'
SIZE = 9527502048
SHA = '809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4'


def main():
    target = Path('models') / NAME
    if target.exists():
        raise FileExistsError(target)
    partial = target.with_suffix('.parallel.part')
    if shutil.disk_usage(target.parent).free < SIZE + 2 * 1024**3:
        raise RuntimeError('Insufficient disk space with 2 GiB reserve')
    fd = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
    block = 32 * 1024**2
    try:
        os.ftruncate(fd, SIZE)

        def fetch(start):
            end = min(SIZE, start + block) - 1
            for attempt in range(10):
                try:
                    req = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'})
                    with urllib.request.urlopen(req, timeout=60) as response:
                        expected = f'bytes {start}-{end}/{SIZE}'
                        if response.status != 206 or response.headers.get('Content-Range') != expected:
                            raise RuntimeError(f'Wrong range: {response.headers.get("Content-Range")}')
                        position = start
                        while data := response.read(1024**2):
                            if position + len(data) > end + 1:
                                raise RuntimeError('Range exceeded')
                            view = memoryview(data)
                            while view:
                                n = os.pwrite(fd, view, position)
                                position += n
                                view = view[n:]
                        if position != end + 1:
                            raise RuntimeError('Incomplete range')
                    return end - start + 1
                except Exception:
                    if attempt == 9:
                        raise
                    time.sleep(min(5, attempt + 1))

        done = 0
        begin = time.monotonic()
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [pool.submit(fetch, start) for start in range(0, SIZE, block)]
            for index, future in enumerate(as_completed(futures), 1):
                done += future.result()
                if index % 8 == 0 or done == SIZE:
                    print(f'{done/SIZE:.1%}, {done/1024**2/(time.monotonic()-begin):.1f} MiB/s', flush=True)
        os.fsync(fd)
    finally:
        os.close(fd)
    digest = hashlib.sha256()
    with partial.open('rb') as f:
        while data := f.read(1024**2):
            digest.update(data)
    if digest.hexdigest() != SHA:
        raise RuntimeError(f'SHA mismatch: {digest.hexdigest()}')
    partial.rename(target)
    Path('results/qwen-q8-provenance.json').write_text(json.dumps(dict(
        repo='unsloth/Qwen3.5-9B-GGUF', revision=REVISION, filename=NAME,
        size_bytes=SIZE, sha256=SHA, verified=True, url=URL), indent=2) + '\n')
    print(f'Verified {target}: {SHA}', flush=True)


if __name__ == '__main__':
    main()
