"""Append only the pinned native MTP head, preserving every target tensor byte."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
from bc250_gguf import read_header, encode_header

ROOT=Path(__file__).resolve().parent
URL='https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF/resolve/9716a636ee4bddc3fed678220b7a33dd2a4160ae/Qwen3.5-9B-Q4_K_M.gguf'
REMOTE_SIZE=5868826976

def main():
    hp=ROOT/'models/mtp-header.bin'
    if not hp.exists():
        with urllib.request.urlopen(urllib.request.Request(URL,headers={'Range':'bytes=0-12582911'}),timeout=60) as r:hp.write_bytes(r.read())
    mh=read_header(hp.read_bytes())
    mt=[t for t in mh['tensors'] if t['name'].startswith('blk.32.')]
    start=mh['data_offset']+min(t['offset'] for t in mt)
    size=REMOTE_SIZE-start;chunk=4*1024*1024
    parts=ROOT/'models/mtp.chunks';parts.mkdir(exist_ok=True)
    def get(i):
        f=parts/str(i);length=min(chunk,size-i*chunk)
        for attempt in range(40):
            have=f.stat().st_size if f.exists() else 0
            if have==length:return
            begin=start+i*chunk+have;end=start+i*chunk+length-1
            try:
                with urllib.request.urlopen(urllib.request.Request(URL,headers={'Range':f'bytes={begin}-{end}'}),timeout=45) as r:
                    assert r.status==206 and r.headers['Content-Range']==f'bytes {begin}-{end}/{REMOTE_SIZE}'
                    with f.open('ab') as w:
                        while b:=r.read(65536):w.write(b)
            except Exception:
                if attempt==39:raise
                time.sleep(2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(get,range((size+chunk-1)//chunk)))
    print('MTP head downloaded:',size,flush=True)
    target=ROOT/'models/Qwen3.5-9B-Q4_K_M.gguf'
    while target.stat().st_size!=5680522464:time.sleep(5)
    with target.open('rb') as f:h=read_header(f.read(16*1024*1024))
    for k,v in h['meta'].items():
        if k.startswith('qwen35.') and k!='qwen35.block_count':assert mh['meta'][k]==v,k
    assert h['meta']['tokenizer.ggml.tokens']==mh['meta']['tokenizer.ggml.tokens']
    data_size=target.stat().st_size-h['data_offset']
    padding=(-data_size)%h['alignment']
    mtbase=min(t['offset'] for t in mt)
    new=h['tensors']+[t|{'offset':data_size+padding+t['offset']-mtbase} for t in mt]
    header=encode_header(h,new,{'qwen35.block_count':33,'qwen35.nextn_predict_layers':1})
    out=ROOT/'models/Qwen3.5-9B-Q4_K_M-with-MTP.gguf'
    original_hash=hashlib.sha256();mtp_hash=hashlib.sha256()
    with out.open('wb') as w,target.open('rb') as f:
        w.write(header);f.seek(h['data_offset'])
        while b:=f.read(8*1024*1024):w.write(b);original_hash.update(b)
        w.write(b'\0'*padding)
        for i in range((size+chunk-1)//chunk):
            b=(parts/str(i)).read_bytes();w.write(b);mtp_hash.update(b)
    manifest=dict(source_url=URL,remote_range=[start,REMOTE_SIZE-1],mtp_bytes=size,
                  mtp_sha256=mtp_hash.hexdigest(),target_tensor_data_sha256=original_hash.hexdigest(),
                  original_target_tensor_count=len(h['tensors']),added_mtp_tensor_count=len(mt),output=str(out))
    (ROOT/'results/bc250-mtp-provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest),flush=True)

if __name__=='__main__':main()
