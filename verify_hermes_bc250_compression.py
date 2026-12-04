"""Verify Hermes context resolution and real summarization in a temporary home.

Run with the installed Hermes Python and its checkout on PYTHONPATH.
"""
import json,os,tempfile,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='hermes-bc250-compression-') as home:
    shutil.copy2(Path.home()/'.hermes/config.yaml',Path(home)/'config.yaml')
    os.environ['HERMES_HOME']=home
    from run_agent import AIAgent
    a=AIAgent(model='qwen3.5-9b-dflash-lossless',provider='custom',api_mode='chat_completions',base_url='http://127.0.0.1:8092/v1',api_key='not-needed',enabled_toolsets=['terminal','file'],quiet_mode=True,skip_context_files=True,skip_memory=True,skip_background_review=True)
    cc=a.context_compressor
    assert cc.context_length==65536
    assert cc.threshold_tokens==32768
    assert a.max_tokens==8192
    assert not cc.should_compress(32000)
    assert cc.should_compress(33000)
    msgs=[{'role':'system','content':'You are testing context compression. Preserve project facts.'}]
    for i in range(50):
        msgs += [{'role':'user','content':f'Work item {i}: the project codename is MAPLE-7391 and the expected sum is 42. '+('We reviewed the implementation and checked the local tests. '*30)}, {'role':'assistant','content':f'Work item {i} verified. The project codename remains MAPLE-7391; the expected sum is 42. '+('The implementation passed the tests and needs no further changes. '*30)}]
    compressed=cc.compress(msgs,current_tokens=40000,force=True)
    assert not cc._last_summary_error,cc._last_summary_error
    assert not cc._last_summary_fallback_used
    assert cc._previous_summary and 'MAPLE-7391' in cc._previous_summary
    assert len(compressed)<len(msgs)
    result={'context_length':cc.context_length,'compression_trigger':cc.threshold_tokens,'max_output_tokens':a.max_tokens,'before_messages':len(msgs),'after_messages':len(compressed),'summary':cc._previous_summary,'fallback_used':cc._last_summary_fallback_used,'error':cc._last_summary_error}
    (root/'results/hermes-bc250-compression.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
