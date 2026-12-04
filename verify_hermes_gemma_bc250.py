"""Bounded Hermes file/terminal smoke test using an isolated temporary home.

Run with Hermes' venv Python and its checkout on PYTHONPATH.
"""
import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--config-only', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='hermes-gemma-smoke-') as home:
    shutil.copy2(Path.home()/'.hermes/config.yaml', Path(home)/'config.yaml')
    os.environ['HERMES_HOME'] = home
    work = Path(home)/'work'
    work.mkdir()
    os.chdir(work)
    (work/'check.py').write_text(
        'assert sum([1, 2, 3]) == 6\n'
        'assert sorted([3, 1, 2]) == [1, 2, 3]\n'
        'print("GEMMA-BC250-TOOLS-OK")\n')
    from run_agent import AIAgent
    agent = AIAgent(
        model='gemma-4-26b-a4b', provider='custom', api_mode='chat_completions',
        base_url='http://127.0.0.1:8092/v1', api_key='not-needed',
        enabled_toolsets=['terminal', 'file'], max_iterations=4, quiet_mode=True,
        skip_context_files=True, skip_memory=True, skip_background_review=True)
    compressor = agent.context_compressor
    assert compressor.context_length == 65536
    assert compressor.threshold_tokens == 32768
    assert agent.max_tokens == 8192
    assert not compressor.should_compress(32000)
    assert compressor.should_compress(33000)
    report = {'model': agent.model, 'context': compressor.context_length,
              'compression_trigger': compressor.threshold_tokens,
              'configured_max_tokens': agent.max_tokens,
              'scope': 'Configuration resolution and short file/terminal task only.'}
    if not args.config_only:
        agent.max_tokens = 512
        start = time.monotonic()
        result = agent.run_conversation(
            f'Read {work}/check.py using the file tool, then run it using the terminal '
            'tool with python3. Report its exact printed marker and whether it exited '
            'successfully, then stop. Do not edit files or do any additional work.')
        report['wall_seconds'] = time.monotonic()-start
        report['result'] = result
        messages = result.get('messages', [])
        calls = [call for message in messages
                 for call in (message.get('tool_calls') or [])]
        names = [call.get('function', {}).get('name') for call in calls]
        report['tool_names'] = names
        report['passed'] = (
            'terminal' in names and 'read_file' in names
            and 'GEMMA-BC250-TOOLS-OK' in result.get('final_response', '')
            and any(m.get('role') == 'tool'
                    and 'GEMMA-BC250-TOOLS-OK' in str(m.get('content'))
                    and 'exit_code' in str(m.get('content')) for m in messages))
    destination = root/'results'/('hermes-gemma-bc250-config.json' if args.config_only
                                  else 'hermes-gemma-bc250-agent.json')
    destination.write_text(json.dumps(report, indent=2, default=str)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'result'}, indent=2))
    if not args.config_only and not report['passed']:
        raise SystemExit('Hermes tool smoke test did not pass; inspect saved transcript.')
