"""Exercise the live 64K endpoint near its limit; save measured results."""
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

BASE = 'http://127.0.0.1:8092'

def request(path, data=None):
    req = urllib.request.Request(BASE + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)

def main():
    props = request('/props')
    assert props['default_generation_settings']['n_ctx'] == 65536
    assert props['total_slots'] == 1
    assert props['chat_template_caps']['supports_tool_calls']
    # Use the real tokenizer and a marker at each end of a long prompt.
    prefix = 'The first secret marker is MAPLE-7391. Remember it.\n'
    suffix = '\nThe last marker is CEDAR-2846. Return only the first and last secret markers.'
    filler = 'This is padding for a context capacity test. '
    prompt = prefix + filler * 8000 + suffix
    tokens = request('/tokenize', {'content': prompt})['tokens']
    prompt = request('/detokenize', {'tokens': tokens[:62000]})['content'] + suffix
    messages = [{'role': 'user', 'content': prompt}]
    start = time.monotonic()
    result = request('/v1/chat/completions', {
        'model': 'qwen3.5-9b-dflash-lossless', 'messages': messages,
        'temperature': 0, 'max_tokens': 64})
    text = result['choices'][0]['message']['content']
    assert result['usage']['prompt_tokens'] > 60000, result['usage']
    assert 'MAPLE-7391' in text and 'CEDAR-2846' in text, text
    report = {'context_length': 65536, 'long_prompt': result,
              'wall_seconds': time.monotonic() - start}
    # Oversize requests must fail explicitly instead of dropping early context.
    try:
        request('/v1/chat/completions', {
            'model': 'qwen3.5-9b-dflash-lossless',
            'messages': [{'role': 'user', 'content': filler * 9000}],
            'max_tokens': 64, 'temperature': 0})
    except urllib.error.HTTPError as e:
        error = json.load(e)
        assert e.code == 400 and 'context' in json.dumps(error).lower(), error
        report['overflow'] = {'http_status': e.code, 'body': error}
    else:
        raise AssertionError('Oversize context was not rejected')
    output = Path(__file__).resolve().parent / 'results/hermes-bc250-context.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
