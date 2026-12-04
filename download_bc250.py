import concurrent.futures, urllib.request, pathlib, time, sys
url,out,workers=sys.argv[1:];p=pathlib.Path(out)
size=int(urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=30).headers['Content-Length'])
chunk=4*1024*1024;parts=p.with_suffix('.chunks');parts.mkdir(exist_ok=True)
def get(i):
 end=min(size,(i+1)*chunk)-1;f=parts/str(i);expected=end-i*chunk+1
 for attempt in range(40):
  existing=f.stat().st_size if f.exists() else 0
  if existing==expected:return
  start=i*chunk+existing
  try:
   req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
   with urllib.request.urlopen(req,timeout=45) as r:
    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':raise RuntimeError('wrong range')
    with f.open('ab') as w:
     while data:=r.read(65536):w.write(data)
  except Exception as e:
   if attempt==39:raise
   time.sleep(min(5,attempt+1))
 raise RuntimeError('incomplete')
with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as pool:
 for n,_ in enumerate(pool.map(get,range((size+chunk-1)//chunk)),1):
  if n%64==0:print(f'{out}: {n*chunk/size:.0%}',flush=True)
with p.open('wb') as w:
 for i in range((size+chunk-1)//chunk):w.write((parts/str(i)).read_bytes())
print(out,'complete',size,flush=True)
