"""Short Gemma smoke/speed probes only; no long-context or thermal workload."""
import argparse
import json
import time
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--label', default='final')
parser.add_argument('--only', choices=['arithmetic', 'mac-short', 'code'])
args = parser.parse_args()
base = 'http://127.0.0.1:8092'

def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)

probes = [
    ('arithmetic', 'What is 17 multiplied by 19? Reply with only the integer.', 16),
    ('mac-short', json.loads(Path('gemma/prompts/short-explanation.json').read_text())
     [0]['content'], 512),
    ('code', 'Write a Python function merge_intervals(intervals) that merges overlapping '
     'closed integer intervals, accepts unsorted input, handles an empty list, and does '
     'not mutate the input. Include three assert examples. Be concise: no comments, '
     'docstrings, or explanation. Return only Python code.', 256),
]
report = {'label': args.label, 'model': 'gemma-4-26b-a4b',
          'props': request('/props'), 'probes': [],
          'scope': 'Three short prompts; not a quality benchmark or context capacity test.'}
destination = Path('results') / f'gemma-bc250-light-{args.label}.json'
for name, prompt, limit in probes:
    if args.only and name != args.only:
        continue
    start = time.monotonic()
    body = {
        'model': report['model'], 'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0, 'max_tokens': limit, 'cache_prompt': False,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    if name == 'mac-short':
        body.update(temperature=0.2, top_k=64, top_p=0.95, seed=20260721)
    response = request('/v1/chat/completions', body)
    result = {'name': name, 'request': body, 'wall_seconds': time.monotonic()-start,
              'response': response}
    if name == 'arithmetic':
        result['passed'] = response['choices'][0]['message']['content'].strip() == '323'
    report['probes'].append(result)
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'name': name, 'wall_seconds': result['wall_seconds'],
                      'timings': response.get('timings'),
                      'answer': response['choices'][0]['message']['content']}), flush=True)
print(destination, flush=True)
