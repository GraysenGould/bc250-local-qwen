"""Score original HumanEval tests in a disposable rootless, networkless container."""
import ast
import subprocess
from humaneval_sandbox import extract_code, load_tasks

IMAGE = 'docker.io/library/python@sha256:2fe5997d249a808b8eeea52c58a1dbffbba28754dc11699ef5c029f2d818ce79'
BOOTSTRAP = '''import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
exec(compile(sys.stdin.read(), '<candidate>', 'exec'), {'__name__': '__main__'})
'''

def execute(code):
    cmd = ['podman', 'run', '--rm', '-i', '--network=none', '--read-only',
           '--cap-drop=ALL', '--security-opt=no-new-privileges', '--pids-limit=1',
           '--memory=256m', '--memory-swap=256m', '--cpus=1', '--user=65534:65534',
           '--log-driver=none', '--timeout=8', IMAGE, 'python', '-I', '-S', '-B', '-c', BOOTSTRAP]
    try:
        r = subprocess.run(cmd, input=code, text=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, timeout=12)
        if r.returncode == 125:
            raise RuntimeError('Container infrastructure failure: '+r.stderr[-2000:])
        return r.returncode == 0, r.stderr[-2000:]
    except subprocess.TimeoutExpired:
        return False, 'timeout'

def score(text, task):
    try:
        code = extract_code(text, task)
    except (SyntaxError, ValueError) as e:
        return dict(passed=False, error=str(e), code=None)
    imports = '\n'.join(ast.get_source_segment(task['prompt'], n)
                        for n in ast.parse(task['prompt']).body
                        if isinstance(n, (ast.Import, ast.ImportFrom)))
    ok, error = execute(imports + '\n' + code + '\n' + task['test'] +
                        f"\ncheck({task['entry_point']})\n")
    return dict(passed=ok, error=error, code=code)

if __name__ == '__main__':
    probes = ["open('/home/ggould/Dev/local-inference/README.md').read()",
              "open('/forbidden', 'w')", "import socket; socket.create_connection(('1.1.1.1', 80), 1)",
              "import os; os.fork()"]
    for probe in probes:
        ok, error = execute(probe)
        assert not ok, probe
        assert any(x in error for x in ('PermissionError', 'FileNotFoundError', 'OSError', 'BlockingIOError')), error
    tasks, digest = load_tasks()
    for i, task in enumerate(tasks):
        r = score(task['prompt'] + task['canonical_solution'], task)
        assert r['passed'], (task['task_id'], r)
        if (i + 1) % 20 == 0: print(f'{i+1}/164 canonical solutions pass', flush=True)
    print('All canonical solutions pass; isolation probes denied; dataset', digest)
