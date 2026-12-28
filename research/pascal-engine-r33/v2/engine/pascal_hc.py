"""Bind GGUF hyper-connection weights to the independent native CUDA component."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'backend'))
from p60_model import model
from p60_export import write_bank
from pascal_layer import execution_summary

def tensors(s,layer,part,extent):
    if s.architecture!='qwen4exp' or s.hidden!=2048 or not 0<=layer<len(s.layers):
        raise ValueError('unsupported hyper-connection shape or layer')
    if part not in ('attn','ffn') or s.norm['type']!='rms':
        raise ValueError('unknown HC operation')
    roles=[('norm','f32',[8192]),('down_inject','f16',[8192,260]),('up','f16',[256,8192])]
    offsets=[]
    for name,kind,shape in roles:
        a=s.tensors[f'blk.{layer}.hc_{part}_{name}.weight']
        if a['type']!=kind or a['layout']!='ggml_dim0_contiguous' or a['ne']!=shape:
            raise ValueError(f'HC {name} shape, precision or layout')
        start=s.extensions['data_start']+a['offset']
        if start<0 or start+a['bytes']>extent:raise ValueError('HC matrix outside the model')
        offsets.append(start)
    return offsets

def recurrent_offsets(s,layer,extent):
    if s.layers[layer].attention!='GDN':
        raise ValueError('recurrent command requires a GDN layer')
    roles=[('attn_qkv_gate.weight','f16',[2048,12288]),('ssm_beta_alpha.weight','f16',[2048,64]),
           ('ssm_conv1d.weight','f32',[4,8192]),('ssm_dt.bias','f32',[32]),('ssm_a','f32',[32]),
           ('ssm_norm.weight','f32',[128]),('ssm_out.weight','f16',[4096,2048])]
    offsets=[]
    for key,kind,shape in roles:
        a=s.tensors[f'blk.{layer}.{key}']
        dims=list(a['ne'])
        while len(dims)>len(shape) and dims[-1]==1:dims.pop()
        if a['type']!=kind or a['layout']!='ggml_dim0_contiguous' or dims!=shape:
            raise ValueError(f'GDN {key} shape, precision or layout: {dims} {a["type"]}')
        start=s.extensions['data_start']+a['offset']
        if start<0 or start+a['bytes']>extent:raise ValueError('GDN tensor outside the model')
        offsets.append(start)
    return offsets + tensors(s,layer,'ffn',extent)

def sparse_offsets(s,layer,extent):
    l=s.layers[layer]
    state=l.state
    if (l.attention!='QSA' or (l.heads,l.kv_heads,l.dim,l.value_dim)!=(16,2,256,256) or
        (state['ratio'],state['representatives'],state['index_heads'],state['index_width'])!=(4,512,4,128)):
        raise ValueError('unavailable sparse shape')
    parts=[('indexer.k_proj','f16',[2048,128]),('indexer.q_proj','f16',[2048,512]),
           ('indexer.k_norm','f32',[128]),('indexer.q_norm','f32',[128]),
           ('attn_k_norm','f32',[256]),('attn_q_norm','f32',[256]),
           ('attn_q','f16',[2048,8192]),('attn_v','f16',[2048,512]),('attn_k','f16',[2048,512]),
           ('attn_output','f16',[4096,2048])]
    offsets=[]
    for key,kind,dims in parts:
        a=s.tensors[f'blk.{layer}.{key}.weight']
        if a['ne']!=dims or a['type']!=kind or a['layout']!='ggml_dim0_contiguous':
            raise ValueError(f'QSA {key} shape, precision or layout')
        start=s.extensions['data_start']+a['offset']
        if start<0 or start+a['bytes']>extent:raise ValueError('QSA matrix outside the model')
        offsets.append(start)
    return offsets+tensors(s,layer,'ffn',extent)

def sparse_config(a,s,n,count):
    dim=s.rope['dimension_count']
    sections=tuple(s.rope['dimension_sections'])
    base=s.rope['freq_base']
    if dim!=64 or sections!=(11,11,10,0) or base!=10000000:
        raise ValueError(f'unsupported rotary profile {dim}, {base}, {sections}')
    if s.rope.get('scaling.type','none')!='none':raise ValueError('unsupported rotary scaling')
    end=a.position+n
    cap=a.capacity or end
    if a.position<0 or cap<end or cap>327680:raise ValueError('sparse cache capacity')
    spans=getattr(a,'prefix_spans',[])
    if spans and (len(spans)!=count or not a.position):raise ValueError('inconsistent sparse offsets')
    if not spans and len(a.qsa_cache)!=(count if a.position else 0):raise ValueError('provide one prefix per nonempty sparse layer')
    configs=[]
    for i in range(count):
        if spans:
            path='@slot '+' '.join(map(str,spans[i]))+' '+str(a.snapshot.resolve())
        else:
            path=a.qsa_cache[i].resolve() if a.position else '-'
            if a.position and path.stat().st_size!=a.position*2560:raise ValueError('sparse prefix byte count')
        fields=[a.position,cap,base**(-2.0/dim),*sections,path]
        configs.append(' '.join(map(str,fields))+'\n')
    return iter(configs)

def main(exe):
    p=argparse.ArgumentParser(description='One four-plane HC branch over contiguous FP32 residual rows')
    p.add_argument('-m','--model',type=Path,required=True)
    p.add_argument('--layer',type=int,required=True)
    p.add_argument('--layers',type=int,default=1,help='number of consecutive hybrid blocks on the same decode stream')
    p.add_argument('--part',required=True,choices=('attn','ffn'))
    p.add_argument('--input-f32',type=Path,required=True)
    p.add_argument('--branch-f32',type=Path)
    p.add_argument('--span',action='store_true',help='bind consecutive HC, GDN or QSA, and MoE layers from the model')
    p.add_argument('--qsa-cache',type=Path,action='append',default=[],help='one raw-and-pooled, K, V FP16 prefix per QSA')
    p.add_argument('--position',type=int,default=0,help='first uncached causal text position')
    p.add_argument('--capacity',type=int,help='sparse cache capacity')
    p.add_argument('--gdn',action='store_true',help='run GDN, residual update and the FFN HC directly')
    p.add_argument('--state',type=Path,help='initial FP32 GDN history and recurrent state, default zero')
    p.add_argument('--publish',action='store_true',help='also write the FP16 CPU activation page')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--moe',action='store_true',help='compute the experts and inject to get the complete GDN layer output')
    p.add_argument('--cards',type=int,default=1,help='fixed device count, or minimum for --max-cards')
    p.add_argument('--max-cards',type=int,default=0,help='enable automatic card selection up to this limit')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.span:a.gdn=a.moe=True
    s=model(a.model,1)
    offsets=tensors(s,a.layer,a.part,a.model.stat().st_size)
    n,rem=divmod(a.input_f32.stat().st_size,32768)
    if not n or rem or a.device<0:p.error('expected whole 8192-float residuals and a valid visible device')
    if a.branch_f32 and a.branch_f32.stat().st_size!=8192*n:p.error('expected one 2048-float branch per input')
    if a.layers<1 or a.layer+a.layers>len(s.layers) or a.layers>1 and not a.moe:p.error('invalid expert span')
    pattern=''.join({'GDN':'G','QSA':'S'}.get(l.attention,'?') for l in s.layers[a.layer:a.layer+a.layers]) if a.gdn else 'H'
    if '?' in pattern or ('S' in pattern and not a.span):p.error('use --span for supported hybrid layers')
    if not 'S' in pattern and (a.qsa_cache or a.position or a.capacity):p.error('unexpected QSA cache')
    state_bytes=(98304+2097152)*pattern.count('G')
    if a.state and (not state_bytes or a.state.stat().st_size!=state_bytes):p.error('invalid GDN initial state')
    if a.gdn and (a.part!='attn' or a.branch_f32):p.error('GDN uses the attention HC and computes its own branch')
    if a.moe and not a.gdn:p.error('--moe needs --gdn')
    if not a.moe and (a.cards!=1 or a.max_cards):p.error('expert placement needs --moe')
    if a.cards<1 or a.max_cards and a.max_cards<a.cards:p.error('invalid card count')
    if a.gdn:
        extent=a.model.stat().st_size
        if 'S' in pattern:configs=sparse_config(a,s,n,pattern.count('S'))
        roles=[(sparse_offsets if label=='S' else recurrent_offsets)(s,a.layer+i,extent) for i,label in enumerate(pattern)]
        stages=[tensors(s,a.layer+i,'attn',extent)+roles[i] for i in range(1,a.layers)]
    a.out.mkdir(parents=True,exist_ok=False)
    extra=[]
    if a.gdn:
        binding=a.out/'recurrent.offsets'
        binding.write_text(' '.join(map(str,roles[0]))+'\n')
        extra=[str(binding),str(a.state or '-')]
        if a.moe:
            bank=a.out/'layer.map'
            write_bank(s,a.layer,a.model.stat().st_size,bank,'NativeStep')
            extra.extend([str(bank),str(a.cards),str(a.max_cards),str(a.layers)])
            if a.span:extra.append(pattern)
            for i,kind in enumerate(pattern):
                if kind=='S':(a.out/f'stage-{i}.qsa').write_text(next(configs))
            for i,row in enumerate(stages,1):
                (a.out/f'stage-{i}.offsets').write_text(' '.join(map(str,row))+'\n')
                write_bank(s,a.layer+i,extent,a.out/f'stage-{i}.map','NativeStep')
    subprocess.run([str(exe),str(a.model),str(a.device),*map(str,offsets),str(s.norm['epsilon']),
                    str(n),str(a.input_f32),'@gdn' if a.gdn else str(a.branch_f32 or '-'),str(a.out),str(int(a.publish)),*extra],check=True)
    execution=execution_summary((a.out/'layer.plan').read_text().splitlines())
    data=dict(architecture=s.architecture,op='hc',layer=a.layer,part=a.part,rows=n,hidden=s.hidden,
              planes=4,weights='f16',input='f32',packet='f16',mixed='f32',publish=a.publish,
              residual=bool(a.branch_f32 or a.gdn),v2=execution,binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
    if a.gdn:data.update(op='hc_gdn_hc',state='f32',layers=a.layers,state_bytes=state_bytes,restored=bool(a.state))
    if a.moe:
        cards=int((a.out/'layer.plan').read_text().splitlines()[0].split()[1])
        data.update(op='hc_gdn_moe',selected=cards,device_residual_links=a.layers-1,automatic=bool(a.max_cards),order='NativeStep')
    if a.span:data.update(op='hc_hybrid_moe',sequence=pattern,position=a.position,
                           qsa_capacity=a.capacity or a.position+n,kv_type='f16',qsa_layers=pattern.count('S'))
    (a.out/'binding.json').write_text(json.dumps(data,indent=2)+'\n')
