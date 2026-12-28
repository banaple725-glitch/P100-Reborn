"""Write a validated tensor map for the standalone SM60 expert library.

The integrated GGML backend uses the original FP16 partial sums where prescribed.
This component consumes hidden states and never pretends to decode a complete model.
"""
from pathlib import Path
import argparse
from p60_model import model,Model

def write_bank(m:Model,index:int,file_bytes:int,out:Path,order="WarpF32"):
    m.validate()
    if not 0<=index<len(m.layers):raise ValueError('layer index')
    z=m.layers[index]
    r=m.route
    if m.activation not in ('silu','gelu_erf','relu') or z.shared_count>1:
        raise NotImplementedError('unsupported activation or multiple independent shared banks')
    block=m.feed(index)
    h,i,s=block.hidden,block.width,block.shared
    def put(role,shape,kinds=('f16',),name=None):
        t=m.tensors[z.weights[role] if name is None else name]
        if t['ne']!=shape or t['layout']!='ggml_dim0_contiguous' or t['type'] not in kinds:
            raise ValueError(f'incompatible tensor {role}')
        n=t['bytes'];off=m.extensions['data_start']+t['offset']
        if off<0 or n<=0 or off+n>file_bytes:raise ValueError('file bounds')
        rows.append(f"{role} {t['type']} {off} {n}")
    if not z.routed:
        if order!='WarpF32':raise ValueError('routed arithmetic on a dense FFN')
        rows=[f'p60-dense-v1 {z.feed}',f'{file_bytes} {index} {h} {i} 0 0 {m.activation}']
        if 'gate_up' in z.weights:
            if z.feed!='gated' or m.extensions.get('gate_up_order')!='gate_then_up':
                raise ValueError('dense gate order')
            put('gate_up',[h,2*i])
        else:
            if z.feed=='gated':put('gate',[h,i])
            put('up',[h,i])
        put('down',[i,h])
        if 'token_embd.weight' in m.tensors:
            ne=m.tensors['token_embd.weight']['ne']
            if len(ne)==2:put('embedding',[h,ne[1]],name='token_embd.weight')
        out.write_text('\n'.join(rows)+'\n',encoding='ascii')
        return
    if bool(z.shared_count)!=bool(s) or z.shared_gate=='sigmoid' and not s:raise ValueError('shared weights')
    if order not in ('WarpF32','PackedRouted','NativeStep'):raise ValueError('unknown arithmetic')
    if order!='WarpF32' and ((h,i,r.experts,r.top_k)!=(2048,512,256,8) or r.groups or r.selection_bias or
                            r.score!='softmax' or r.after!='sum' or r.tie!='lower_id' or m.activation!='silu'):
        raise NotImplementedError('packed tree incompatible with this layer')
    if order=='NativeStep' and (s not in (0,512) or m.tensors[z.weights['router']]['type']!='f32' or
            z.shared_gate=='sigmoid' and m.tensors[z.weights['shared_gate']]['type']!='f32'):
        raise NotImplementedError('native router and shared tree incompatible with this layer')
    rows=['p60-bank-v1 '+order,f'{file_bytes} {index} {h} {i} {s} {int(z.shared_gate=="sigmoid")} {m.activation}',
          f'{r.experts} {r.top_k} {r.score} {r.after} {r.scale} {r.clamp} {r.bias} {r.tie} '
          f'{r.groups} {r.kept_groups} {r.group_score} {int(r.selection_bias)}']
    put('router',[h,r.experts],('f32','f16'))
    if 'gate_up' in z.weights:
        if m.extensions.get('gate_up_order')!='gate_then_up':
            raise NotImplementedError('paired order requires explicit gate_then_up mapping')
        put('gate_up',[h,2*i,r.experts])
    else:
        put('gate',[h,i,r.experts]);put('up',[h,i,r.experts])
    put('down',[i,h,r.experts])
    if r.selection_bias:put('selection_bias',[r.experts],('f32',))
    if s:
        put('shared_act',[h,s]);put('shared_up',[h,s]);put('shared_down',[s,h])
        if z.shared_gate=='sigmoid':put('shared_gate',[h,1],('f32','f16'))
    if 'token_embd.weight' in m.tensors:
        ne=m.tensors['token_embd.weight']['ne']
        if len(ne)==2:put('embedding',[h,ne[1]],name='token_embd.weight')
    out.write_text('\n'.join(rows)+'\n',encoding='ascii')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('gguf',type=Path)
    parser.add_argument('layer',type=int)
    parser.add_argument('out',type=Path)
    parser.add_argument('--order',choices=['WarpF32','PackedRouted','NativeStep'],default='WarpF32')
    parser.add_argument('--mapping',type=Path,help='Explicit model metadata and tensor names for a different GGUF adapter')
    parser.add_argument('--save-mapping',type=Path,help='Write a portable mapping without offsets')
    a=parser.parse_args()
    from p60_descriptor import load_mapping,portable_mapping
    import json
    if a.mapping:m=load_mapping(a.gguf,a.mapping)
    else:m=model(a.gguf,1)
    write_bank(m,a.layer,a.gguf.stat().st_size,a.out,a.order)
    if a.save_mapping:
        a.save_mapping.write_text(json.dumps(portable_mapping(m),ensure_ascii=False,indent=1)+'\n',encoding='utf8')

