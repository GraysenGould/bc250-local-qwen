#!/usr/bin/env python3
"""Fetch a pinned GitHub tree as individually hash-verified source files."""
import concurrent.futures, hashlib, json, pathlib, sys, urllib.request, urllib.parse, time
repo, revision, destination = sys.argv[1:]
root = pathlib.Path(destination)
def request(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                return response.read()
        except Exception:
            if attempt == 4: raise
            time.sleep(attempt + 1)
root.mkdir(parents=True, exist_ok=True)
tree = json.loads(request(f'https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1'))
assert not tree.get('truncated'), 'Incomplete source tree'
assert tree['sha'] == revision, 'Revision mismatch'
(root / '.source-tree.json').write_text(json.dumps(tree))
prefixes = ('Sources/', 'src/', 'cmake/', 'include/')
if repo == 'drumih/turbo-fieldfare':
    prefixes += ('Scripts/', 'Tests/', 'docs/benchmark-prompts/', 'docs/COMMUNITY_BENCHMARKS.md')
files = [x for x in tree['tree'] if x['type'] == 'blob' and
         (x['path'].startswith(prefixes) or
          '/' not in x['path'] and x.get('size', 0) < 1_000_000)]
def fetch(item):
    name = item['path']; path = root / name
    assert not pathlib.PurePosixPath(name).is_absolute() and '..' not in pathlib.PurePosixPath(name).parts
    def valid(data):
        return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == item['sha']
    if path.is_file() and valid(path.read_bytes()): return
    data = request(f'https://raw.githubusercontent.com/{repo}/{revision}/{urllib.parse.quote(name)}')
    assert valid(data), f'Hash mismatch: {name}'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
with concurrent.futures.ThreadPoolExecutor(16) as pool:
    for _ in pool.map(fetch, files): pass
print(repo, revision, len(files), 'verified files', flush=True)
