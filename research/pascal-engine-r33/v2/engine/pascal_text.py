"""Connect the complete text block range to its GGUF embedding, vocabulary and EOS."""
from pathlib import Path
import math
import os
import subprocess

def codec(a,exe,mode,content):
    if hasattr(a,'_bpe'):return a._bpe.apply(mode,content)
    if os.environ.get('P60_TEXT_CODEC')=='gguf-bpe':
        from pascal_bpe import Vocabulary
        if not hasattr(a,'_bpe'):a._bpe=Vocabulary(a.model)
        return a._bpe.apply(mode,content)
    tool=exe.with_name('p60_codec').resolve(strict=True)
    env=os.environ.copy()
    lib=Path(env.get('P60_VOCABULARY_LIBDIR',Path(__file__).resolve().parents[2]/'round28'/'build-qwen4-r24-r28-rank-packs'/'bin'))
    if lib.is_dir():env['LD_LIBRARY_PATH']=str(lib)+os.pathsep+env.get('LD_LIBRARY_PATH','')
    with (a.out/'codec.log').open('ab') as log:
        return subprocess.run([str(tool),mode,str(a.model)],env=env,input=content,
                              stderr=log,stdout=subprocess.PIPE,check=True).stdout

def prepare(a,exe,m,table):
    prompt=a.prompt_file.read_bytes() if a.prompt_file else a.prompt.encode('utf-8')
    n,stops,ids=codec(a,exe,'encode',prompt).decode('ascii').splitlines()
    n=int(n)
    stops,ids=map(lambda s:[int(i) for i in s.split()],(stops,ids))
    extra=[]
    for role,kind,shape in [('embedding','f16',[m.hidden,n]),('vocab_output','f16',[m.hidden,n]),
                            ('vocab_norm','f32',[m.hidden])]:
        name=m.extensions['decoder']['vocabulary'][role]
        t=m.tensors[name]
        count=math.prod(shape)*(2 if kind=='f16' else 4)
        offset=m.extensions['data_start']+t['offset']
        if t['type']!=kind or t['ne']!=shape or t['bytes']!=count or t['layout']!='ggml_dim0_contiguous':
            raise ValueError('unexpected text tensor '+name)
        if offset<0 or offset+count>a.model.stat().st_size:raise ValueError('out of file '+name)
        if role!='embedding':extra.append(f'{role} {kind} {offset} {count}')
    with table.open('a',encoding='ascii') as f:f.write('\n'.join(extra)+'\n')
    return token_request(a,m,n,stops,ids)

def token_request(a,m,n,stops,ids,cached=0):
    if m.norm.get('type')!='rms' or not math.isfinite(m.norm['epsilon']) or m.norm['epsilon']<=0:
        raise ValueError('output normalization')
    if not ids or not stops or a.max_tokens<1 or cached<0 or cached+len(ids)+a.max_tokens-1>m.context:
        raise ValueError('prompt and requested text exceed context or are empty')
    if any(not 0<=x<n for x in stops+ids):raise ValueError('invalid vocabulary ID')
    request=a.out/'prompt.ids'
    request.write_text(f"{n} {m.norm['epsilon']} {a.max_tokens} {len(stops)} {len(ids)}\n"+
            ' '.join(map(str,stops))+'\n'+' '.join(map(str,ids))+'\n',encoding='ascii')
    return ['--greedy',str(request),str(a.out/'output.ids')],len(ids),stops,n

def finish(a,exe,data,stops,n):
    raw=(a.out/'output.ids').read_bytes()
    ids=list(map(int,raw.split()))
    if (not 0<len(ids)<=a.max_tokens or not all(0<=i<n for i in ids) or
        any(i in stops for i in ids[:-1]) or len(ids)<a.max_tokens and ids[-1] not in stops):
        raise ValueError('invalid generated sequence')
    data['codec']=os.environ.get('P60_TEXT_CODEC','llama-vocabulary')
    if hasattr(a,'_bpe'):data['codec_profile']=a._bpe.profile
    reply=a._bpe.answer(ids) if hasattr(getattr(a,'_bpe',None),'answer') else codec(a,exe,'decode',raw)
    (a.out/'output.txt').write_bytes(reply)
    # A restored prefix contributes to logical position but never to work
    # completed during this call. All front ends publish the same counters.
    cached=data.setdefault('cached_tokens',0)
    known=data['prompt_tokens']
    if not 0<=cached<known:raise ValueError('invalid state handoff')
    steps=known+len(ids)-1
    data.update(recomputed_tokens=known-cached,evaluated_rows=steps-cached,
                intervals=len(ids)-1,request_limit=a.max_tokens,capacity=a.context)
    if 'decode_tok_s' in data and 'decode_ms' in data:
        data['greedy_window']=dict(steps=len(ids)-1,duration_ms=data['decode_ms'],tok_s=data['decode_tok_s'])
    data.update(binding='resident text model',rows=steps,positions=steps,generated=len(ids),
                stop='eog' if ids[-1] in stops else 'limit',sampler='greedy',vocab=n,first_layer_route_diagnostics=False)
    print('PASCAL_TEXT',data['prompt_tokens'],len(ids),data['stop'],flush=True)
    print(reply.decode('utf-8',errors='replace'),flush=True)
