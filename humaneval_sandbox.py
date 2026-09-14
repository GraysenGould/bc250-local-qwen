"""HumanEval scoring with macOS Seatbelt, resource limits and isolated Python.

Deny network, process creation, file writes, and reads outside Python/system
libraries. No model output executes in the agent/benchmark interpreter.
"""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
REVISION = "6d43fb980f9fee3c892a914eda09951f772ad10d"
URL = f"https://raw.githubusercontent.com/openai/human-eval/{REVISION}/data/HumanEval.jsonl.gz"


def load_tasks():
    path = ROOT / "data/HumanEval.jsonl.gz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    raw = path.read_bytes()
    tasks = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    assert len(tasks) == 164
    return tasks, hashlib.sha256(raw).hexdigest()


def extract_code(text, task):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = blocks[-1] if blocks else text
    tree = ast.parse(code)
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name == task["entry_point"] for n in tree.body):
        raise ValueError("No full entry-point function; prompt asks for full code")
    return code


def profile():
    # Resolve symlinks so the Homebrew interpreter and linked stdlib can load.
    python_root = str(Path(sys.base_prefix).resolve())
    quote = json.dumps
    return f'''(version 1)
(deny default)
(allow process-exec (subpath {quote(python_root)}))
(allow sysctl-read)
(allow file-read-metadata)
(allow file-read* (subpath {quote(python_root)})
    (literal "/")
    (subpath "/System/Library") (subpath "/usr/lib")
    (subpath "/opt/homebrew/Cellar")
    (literal "/dev/null") (literal "/dev/urandom")
    (literal "/dev/random"))
'''


def execute(code, timeout=5):
    bootstrap = '''import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
code = sys.stdin.read()
exec(compile(code, '<candidate>', 'exec'), {'__name__': '__main__'})
'''
    try:
        result = subprocess.run(["/usr/bin/sandbox-exec", "-p", profile(),
            str(Path(sys.executable).resolve()), "-I", "-S", "-B", "-c", bootstrap],
            input=code, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout,
            cwd="/private/tmp", env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
        return result.returncode == 0, result.stderr[-2000:]
    except subprocess.TimeoutExpired:
        return False, "timeout"


def score(text, task):
    try:
        code = extract_code(text, task)
    except (SyntaxError, ValueError) as e:
        return {"passed": False, "error": str(e), "code": None}
    # Preserve the benchmark's original imports (typing etc.), but do not
    # provide the canonical solution to generated code or model context.
    imports = "\n".join(ast.get_source_segment(task["prompt"], node)
        for node in ast.parse(task["prompt"]).body
        if isinstance(node, (ast.Import, ast.ImportFrom)))
    passed, error = execute(imports + "\n" + code + "\n" + task["test"]
                            + f"\ncheck({task['entry_point']})\n")
    return {"passed": passed, "error": error, "code": code}


def selftest():
    ok, error = execute("import math, collections, typing\nassert math.sqrt(4)==2")
    assert ok, error
    probes = [
        "open('/Users/graysengould/Dev/local-inference/SPECULATIVE_DECODING_LOG.md').read()",
        "open('/private/tmp/lossy-sandbox-forbidden-write', 'w')",
        "import socket; socket.socket().connect(('127.0.0.1', 80))",
        "import subprocess; subprocess.run(['/usr/bin/true'], check=True)",
        "import os; os.fork()",
    ]
    for probe in probes:
        ok, error = execute(probe)
        assert not ok and ('PermissionError' in error or 'Operation not permitted' in error), (probe, ok, error)
    tasks, digest = load_tasks()
    for task in tasks:
        result = score(task["prompt"] + task["canonical_solution"], task)
        assert result["passed"], (task["task_id"], result["error"])
    print(f"Sandbox escape probes denied; all {len(tasks)} canonical solutions pass. Dataset SHA256 {digest}")


if __name__ == "__main__":
    selftest()
