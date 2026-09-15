#!/usr/bin/env python3
"""Build the pinned macOS Gemma runtime and resume its bounded model installer."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'gemma'
RUNTIME = ROOT / '.gemma-runtime'
PINS = json.loads((HERE / 'source-pins.json').read_text())
PATCH = HERE / 'patches/q8-kv-and-fixed-expert-cache.patch'
DYNAMIC_PATCH = HERE / 'patches/dynamic-cache-and-full-context.patch'


def run(args, cwd=ROOT, **kwargs):
    subprocess.run([str(x) for x in args], cwd=cwd, check=True, **kwargs)


def fetch(pin, destination):
    run([sys.executable, HERE / 'fetch_sources.py', pin['repo'], pin['revision'], destination])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-model', action='store_true')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    stamp = {'revision': PINS['runtime']['revision'],
             'patch_sha256': hashlib.sha256(PATCH.read_bytes()).hexdigest()}
    marker = RUNTIME / '.q8-ready.json'
    if marker.exists():
        if json.loads(marker.read_text()) != stamp:
            raise SystemExit('Runtime patch differs from the installed build; update the checkout before rebuilding.')
    else:
        fetch(PINS['runtime'], RUNTIME)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(fetch, pin, RUNTIME / 'Dependencies' / pin['name'])
                       for pin in PINS['dependencies']]
            for future in futures:
                future.result()
        run(['patch', '-p1', '--forward', '-i', PATCH], cwd=RUNTIME)
        marker.write_text(json.dumps(stamp, indent=2) + '\n')
    dynamic_stamp = {'patch_sha256': hashlib.sha256(DYNAMIC_PATCH.read_bytes()).hexdigest()}
    dynamic_marker = RUNTIME / '.dynamic-ready.json'
    if dynamic_marker.exists():
        if json.loads(dynamic_marker.read_text()) != dynamic_stamp:
            raise SystemExit('Dynamic patch differs from the installed sources; update the checkout before rebuilding.')
    else:
        run(['patch', '-p1', '--forward', '-i', DYNAMIC_PATCH], cwd=RUNTIME)
        dynamic_marker.write_text(json.dumps(dynamic_stamp, indent=2) + '\n')
    # Mac-only CLI build: omit app/server packages and optional Xet/HTTP-client
    # backends. Source revisions stay pinned; Crypto uses Apple's CryptoKit.
    for manifest in (HERE / 'manifests').glob('*.swift'):
        if manifest.stem in ('runtime', 'installer'):
            continue
        dependency = RUNTIME / 'Dependencies' / manifest.stem
        for target in dependency.glob('Package*.swift'):
            target.write_bytes(manifest.read_bytes())
    (RUNTIME / 'Package.swift').write_bytes((HERE / 'manifests/runtime.swift').read_bytes())
    installer = RUNTIME / 'installer'
    installer.mkdir(exist_ok=True)
    if not (installer / 'Sources').exists():
        (installer / 'Sources').symlink_to('../Sources')
    (installer / 'Package.swift').write_bytes((HERE / 'manifests/installer.swift').read_bytes())
    run(['swift', 'build', '-c', 'release', '--product', 'TurboFieldfareRepack'], cwd=installer)
    run(['swift', 'build', '-c', 'release', '--product', 'TurboFieldfareCLI'], cwd=RUNTIME)
    if args.test:
        # Swift 6.4's CLT build system can omit the Swift Testing macro plugin.
        swift = Path(subprocess.check_output(['xcrun', '--find', 'swift'], text=True).strip())
        plugin = swift.parent.parent / 'lib/swift/host/plugins/testing/libTestingMacros.dylib'
        macro_args = ['-Xswiftc', '-load-plugin-library', '-Xswiftc', str(plugin)] if plugin.exists() else []
        run(['bash', 'Scripts/test.sh', '-c', 'release', *macro_args, '--filter',
             'DynamicExpertCacheTests|Q8KVCacheTests|KVCacheManagerTests|PreadExpertStreamerTests'], cwd=RUNTIME)
    model = ROOT / 'models/gemma4.gturbo'
    if not args.skip_model and not (model / 'manifest.json').is_file():
        command = [installer / '.build/release/TurboFieldfareRepack', '--output', model]
        if Path(str(model) + '.resume.json').exists():
            command.append('--resume')
        env = dict(os.environ)
        env.setdefault('GEMMA_DOWNLOAD_WORKERS', '32')
        run(command, cwd=RUNTIME, env=env)


if __name__ == '__main__':
    main()
