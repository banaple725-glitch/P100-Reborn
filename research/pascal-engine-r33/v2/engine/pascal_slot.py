"""Read the server's text sequence v4 and its partial recurrent checkpoints.
Only straight, single-sequence, non-transposed FP16 KV is accepted.
Offsets point into the original file; no token or state data goes into the execution report.
"""
from dataclasses import dataclass
from pathlib import Path
from array import array
from struct import Struct
import json
import sys

def require(ok,what):
    if not ok:raise ValueError('incompatible sequence snapshot: '+what)

class Reader:
    def __init__(self,file):
        self.file=file
        self.size=file.seek(0,2)
        file.seek(0)
    def take(self,fmt):
        layout=Struct('<'+fmt)
        raw=self.file.read(layout.size)
        require(len(raw)==layout.size,'truncated field')
        return layout.unpack(raw)
    def expect(self,fmt,*values):
        require(self.take(fmt)==values,'expected '+str(values)+' at byte '+str(self.file.tell()-Struct('<'+fmt).size))
    def span(self,n):
        pos=self.file.tell()
        require(n>=0 and pos+n<=self.size,'out of bounds region')
        self.file.seek(n,1)
        return pos

@dataclass
class Sequence:
    source:Path
    ids:array
    keys:list
    values:list
    index:list
    checkpoints:dict

def open_sequence(path,pattern,ple_layer):
    require(sys.byteorder=='little' and array('i').itemsize==4,'host encoding')
    sparse=pattern.count('S')
    recurrence=[i for i,k in enumerate(pattern) if k=='G']
    require(sparse and ple_layer in recurrence and len(recurrence)+sparse==len(pattern),'layer pattern')
    path=Path(path).resolve(strict=True)
    with path.open('rb') as f:
        r=Reader(f)
        r.expect('II',0x67677371,4)
        packed,=r.take('I')
        r.expect('iI',-1,1)
        n,=r.take('I')
        require(1<=n<=327680 and n+4==packed,'packed token count')
        ids=array('i')
        ids.fromfile(f,n)
        r.expect('I',0)
        def cache(index):
            r.expect('II',1,n)
            cell=Struct('<iIiiii')
            data=f.read(n*cell.size)
            require(len(data)==n*cell.size,'cell metadata')
            for j,(position,count,x,y,token,seq) in enumerate(cell.iter_unpack(data)):
                require(position==j and count==1 and seq==0 and token==ids[j],'text cell layout at '+str(j))
            r.expect('IIII',0,sparse,0,0)
            rows=[]
            width=512 if index else 1024
            for _ in range(sparse if index else 2*sparse):
                r.expect('iQ',1,width)
                rows.append(r.span(width*n))
            return rows
        def recurrent(count):
            r.expect('IiIII',1,count-1,0,0,len(pattern))
            history=[]
            for i in recurrence:
                r.expect('iQ',0,98304)
                history.append(r.span(98304))
                if i==ple_layer:
                    r.expect('Q',9*32768)
                    ple=r.span(9*32768)
            states=[]
            for _ in recurrence:
                r.expect('iQ',0,2097152)
                states.append(r.span(2097152))
            return dict(history=history,state=states,ple=ple)
        kv=cache(False)
        checkpoints={n:recurrent(n)}
        index=cache(True)
        if f.tell()<r.size:
            r.expect('II',0x504b4353,1)
            items,=r.take('I')
            for _ in range(items):
                count,start,end,length=r.take('qiiQ')
                require(0<count<=n and end+1==count and 0<=start<=end,'recurrent interval')
                pos=f.tell()
                r.expect('Ii',0xaf143cd8,0)
                checkpoints[count]=recurrent(count)
                require(f.tell()-pos==length,'recurrent appendix length')
                r.expect('QQ',0,0)
        require(f.tell()==r.size,'trailing state')
    return Sequence(path,ids,kv[:sparse],kv[sparse:],index,checkpoints)

def bind_prefix(a,pattern,ple_layer,ids):
    path=a.snapshot.resolve(strict=True)
    meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    inputs=meta['inputs']
    model,size,mtime=inputs['target']
    info=a.model.stat()
    require(inputs['kv_type']=='f16' and not inputs.get('draft'),'FP16 target-only snapshot')
    require(info.st_size==size and info.st_mtime_ns==mtime and Path(model).resolve()==a.model.resolve(),
            'model fingerprint')
    require(path.stat().st_size==meta['bytes'],'file length')
    seq=open_sequence(path,pattern,ple_layer)
    n=a.position
    require(meta['saved_tokens']==len(seq.ids) and n in seq.checkpoints,'missing aligned recurrent checkpoint')
    require(seq.ids[:n].tolist()==ids[:n],'input prefix mismatch')
    require(n>=2 and n%4==0,'aligned four-token index prefix required')
    ckpt=seq.checkpoints[n]
    # All three cache families refer to this exact same prefix.
    row=[n,ids[n-1],ids[n-2],ckpt['ple']]
    for h,state in zip(ckpt['history'],ckpt['state']):row.extend((h,state))
    (a.out/'prefix.map').write_text(' '.join(map(str,row))+'\n',encoding='ascii')
    return seq
