"""Minimal GGUF metadata reader; preserve raw metadata and tensor bytes on copy."""
import io
import struct

def read_header(data):
    f=io.BytesIO(data)
    def num(fmt):
        return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
    def string():return f.read(num('Q')).decode()
    types={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def value(t):
        if t==8:return string()
        if t==9:
            subtype=num('I');length=num('Q')
            return [value(subtype) for _ in range(length)]
        return num(types[t])
    assert f.read(4)==b'GGUF'
    version=num('I');nt=num('Q');nk=num('Q');meta={};raw={}
    for _ in range(nk):
        start=f.tell();key=string();typ=num('I');meta[key]=value(typ);raw[key]=data[start:f.tell()]
    tensors=[]
    for _ in range(nt):
        name=string();nd=num('I');dims=[num('Q') for _ in range(nd)];typ=num('I');offset=num('Q')
        tensors.append(dict(name=name,dims=dims,type=typ,offset=offset))
    alignment=meta.get('general.alignment',32);offset=(f.tell()+alignment-1)//alignment*alignment
    return dict(version=version,meta=meta,raw=raw,tensors=tensors,data_offset=offset,alignment=alignment)

def string(s):
    b=s.encode();return struct.pack('<Q',len(b))+b

def encode_header(h,tensors,updates=None):
    raw=h['raw'].copy()
    for k,v in (updates or {}).items():raw[k]=string(k)+struct.pack('<II',4,v)
    b=b'GGUF'+struct.pack('<IQQ',h['version'],len(tensors),len(raw))+b''.join(raw.values())
    for t in tensors:
        b+=string(t['name'])+struct.pack('<I',len(t['dims']))
        b+=struct.pack('<'+'Q'*len(t['dims']),*t['dims'])+struct.pack('<IQ',t['type'],t['offset'])
    return b+b'\0'*((-len(b))%h['alignment'])
