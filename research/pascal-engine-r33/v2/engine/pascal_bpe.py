#!/usr/bin/env python3
"""Tokenizer for byte-level Qwen GGUF metadata. No model tensors or native bindings."""
from pathlib import Path
from functools import lru_cache
from heapq import heappop, heappush
import sys

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str((here.parent/'share/pascal_moe' if here.name=='bin' else here.parent)/'backend'))
from p60_model import GGUF


def alphabet():
    # Printable Latin-1 bytes keep their value. The other byte values,
    # including the three whitespace controls, use successive code points.
    extra=iter(range(256,512))
    return tuple(chr(i if 33<=i<=126 or 161<=i<=172 or 174<=i<=255 else next(extra))
                 for i in range(256))


class Vocabulary(GGUF):
    symbols=alphabet()
    raw={c:i for i,c in enumerate(symbols)}
    stop_pieces=('<|endoftext|>','<|im_end|>','<|fim_pad|>','<|repo_name|>','<|file_sep|>')
    metadata={'model','pre','tokens','token_type','merges','add_bos_token','add_eos_token',
              'bos_token_id','eos_token_id','eot_token_id','eom_token_id','clean_spaces'}

    def __init__(self,path):
        self.size=Path(path).stat().st_size
        fields={}
        with open(path,'rb') as self.f:
            if self.f.read(4)!=b'GGUF' or self.number('I')!=3:
                raise ValueError('GGUF v3 required')
            self.number('Q')  # tensors
            for _ in range(self.number('Q')):
                key=self.string()
                name=key.removeprefix('tokenizer.ggml.')
                read=key.startswith('tokenizer.ggml.') and name in self.metadata
                value=self.field(self.number('I'),read)
                if read:fields[name]=value
        self.profile=fields.get('pre')
        if (fields.get('model')!='gpt2' or self.profile not in ('qwen35','qwen4')
                or fields.get('clean_spaces',False)):
            raise ValueError('standalone vocabulary supports qwen35 or qwen4 byte BPE')
        self.tokens=fields['tokens']
        self.kinds=fields['token_type']
        self.ids={word:i for i,word in enumerate(self.tokens)}
        self.n=len(self.tokens)
        if (len(self.ids)!=self.n or len(self.kinds)!=self.n or
                not set(self.kinds).issubset((1,3,4,5)) or
                not all(b in self.ids for b in self.symbols)):
            raise ValueError('incomplete byte vocabulary')
        self.merges=fields['merges']
        self.begin=fields['bos_token_id'] if fields.get('add_bos_token') else None
        self.end=fields['eos_token_id'] if fields.get('add_eos_token') else None
        stop={fields[k] for k in ('eos_token_id','eot_token_id','eom_token_id') if k in fields}
        stop.update(self.ids[s] for s in self.stop_pieces if s in self.ids and self.kinds[self.ids[s]]==3)
        self.stops=sorted(stop)
        if not stop or not all(0<=i<self.n for i in [*stop,self.begin,self.end] if i is not None):
            raise ValueError('missing or invalid stop metadata')
        self.pairs=None

    def setup(self):
        # Preserve the byte input of these two GGUF loader profiles. Only
        # the letter-run rule consumes combining marks. Numeric characters
        # are independent pieces. Whitespace before a word stays attached.
        import regex
        rules=[r"(?i:'(?:re|ve|ll|[stdm]))",r'[^\p{L}\p{N}\n\r]?[\p{M}\p{L}]+',
               r'\p{N}',r' ?[^\p{N}\p{L}\p{M}\s]+[\n\r]*',r'\s*[\r\n]+',r'\s+(?!\S)',r'\s+']
        self.words=regex.compile('|'.join(rules))
        def special(types):
            labels=[w for w,k in zip(self.tokens,self.kinds) if k in types and w]
            return regex.compile('|'.join(map(regex.escape,sorted(labels,key=len,reverse=True)))) if labels else None
        self.special=special((3,4))
        self.user=special((4,))
        ranks={}
        for rank,entry in enumerate(self.merges):
            left,sep,right=entry.partition(' ')
            if not sep or not left or not right:raise ValueError('invalid merge pair')
            ranks.setdefault((left,right),rank)
        self.pairs=ranks
        self.merges=None

    def segment(self,text):
        word=''.join(map(self.symbols.__getitem__,text.encode('utf8')))
        if len(word)==1 or (self.profile in ('qwen4','o200k_harmony') and word in self.ids):
            return (self.ids[word],)
        # Heap keys implement lowest rank then leftmost surviving pair.
        # Stale pairs are rejected by adjacency and length, without moving
        # the other list nodes or re-scanning the whole word.
        parts=list(word)
        n=len(parts)
        before=list(range(-1,n-1))
        after=list(range(1,n+1))
        work=[]
        def add(i):
            if i<0 or after[i]>=n:return
            j=after[i]
            rank=self.pairs.get((parts[i],parts[j]))
            if rank is not None:heappush(work,(rank,i,j,len(parts[i])+len(parts[j])))
        for i in range(n-1):add(i)
        while work:
            _,i,j,length=heappop(work)
            if not parts[i] or not parts[j] or after[i]!=j or len(parts[i])+len(parts[j])!=length:continue
            parts[i]+=parts[j]
            parts[j]=''
            after[i]=after[j]
            if after[i]<n:before[after[i]]=i
            add(before[i]);add(i)
        ids=[]
        for part in parts:
            if not part:continue
            if part in self.ids:ids.append(self.ids[part])
            else:ids.extend(self.ids[b] for b in part)
        return tuple(ids)

    def encode(self,content,special=True):
        if not content:raise ValueError('empty input')
        if self.pairs is None:self.setup()
        text=content.decode('utf8')
        split=self.special if special else self.user
        ids=[]
        if special and self.begin is not None:ids.append(self.begin)
        # The cache exists only for this request and holds no device state.
        lookup=lru_cache(maxsize=8192)(self.segment)
        def ordinary(lo,hi):
            pos=lo
            for m in self.words.finditer(text,lo,hi):
                if m.start()!=pos:raise ValueError('unhandled Unicode boundary')
                ids.extend(lookup(m[0]))
                pos=m.end()
            if pos!=hi:raise ValueError('unhandled Unicode suffix')
        start=0
        if split:
            for m in split.finditer(text):
                ordinary(start,m.start())
                ids.append(self.ids[m[0]])
                start=m.end()
        ordinary(start,len(text))
        if special and self.end is not None:ids.append(self.end)
        return ids

    def decode(self,ids):
        out=bytearray()
        for i in ids:
            if not 0<=i<self.n:raise ValueError('token outside vocabulary')
            kind=self.kinds[i]
            if kind==4:out.extend(self.tokens[i].encode('utf8'))
            elif kind==1:out.extend(self.raw[b] for b in self.tokens[i])
        return bytes(out)

    def apply(self,mode,content):
        if mode=='decode':return self.decode(map(int,content.split()))
        if mode not in ('info','encode','suffix'):raise ValueError('unknown vocabulary operation')
        lines=[str(self.n),' '.join(map(str,self.stops))]
        if mode!='info':lines.append(' '.join(map(str,self.encode(content,mode=='encode'))))
        return ('\n'.join(lines)+'\n').encode('ascii')


if __name__=='__main__':
    if len(sys.argv)!=3:sys.exit('usage: p60_codec encode|suffix|info|decode model.gguf')
    mode,model=sys.argv[1:]
    sys.stdout.buffer.write(Vocabulary(model).apply(mode,b'' if mode=='info' else sys.stdin.buffer.read()))
