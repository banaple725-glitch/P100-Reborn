"""Portable text decoder tensor roles on top of the existing p60-model-v1 bank description."""
import argparse, json, sys
from pathlib import Path
from math import prod
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'backend'))
from p60_model import GGUF,model,allocate_context
from p60_descriptor import semantic_map,portable_mapping

FORMAT='p60-decoder-v2'
PROFILES={
 'GQA':'rms_qk_rope_interleaved_query_sigmoid',
 'GDN':'conv4_l2_delta_rms_silu',
}
ROLES={
 'GQA':dict(norm_before='attn_norm.weight',query_norm='attn_q_norm.weight',key_norm='attn_k_norm.weight',
            norm_after='post_attention_norm.weight',query_gate='attn_q.weight',key_projection='attn_k.weight',
            value_projection='attn_v.weight',attention_output='attn_output.weight'),
 'GDN':dict(norm_before='attn_norm.weight',norm_after='post_attention_norm.weight',qkv_projection='attn_qkv.weight',
            gate_projection='attn_gate.weight',alpha_projection='ssm_alpha.weight',beta_projection='ssm_beta.weight',
            step_bias='ssm_dt.bias',decay_coefficient='ssm_a',conv_taps='ssm_conv1d.weight',
            gdn_norm='ssm_norm.weight',attention_output='ssm_out.weight'),
}
DENSE=('MHA','GQA','MQA')
PLAIN='rms_qk_rope_plain_query'
GATED=PROFILES['GQA']
PLAIN_ROLES={('query_projection' if k=='query_gate' else k):v for k,v in ROLES['GQA'].items()}
VOCAB=dict(embedding='token_embd.weight',vocab_output='output.weight',vocab_norm='output_norm.weight')
ORDER='pre_rms_mixer_residual_rms_moe_residual'
def native_decoder(m):
    if m.architecture!='qwen35moe':raise NotImplementedError('a decoder needs an explicit supported operation profile')
    entries=[]
    for l in m.layers:
        roles=ROLES['GQA' if l.attention in DENSE else l.attention]
        entries.append(dict(index=l.index,operation=GATED if l.attention in DENSE else PROFILES[l.attention],
                            weights={r:f'blk.{l.index}.{field}' for r,field in roles.items()}))
    return dict(order=ORDER,vocabulary=dict(VOCAB),blocks=entries)

def bind_roles(m,d):
    # Never infer a different model's algebra from a matching tensor size.
    if set(d)!={'order','vocabulary','blocks'} or d['order']!=ORDER:
        raise ValueError('decoder operation order')
    def names(values,roles):
        if (not isinstance(values,dict) or set(values)!=set(roles) or
            any(not isinstance(name,str) or name not in m.tensors for name in values.values()) or
            len(set(values.values()))!=len(values)):
            raise ValueError('decoder tensor name or role')
    words=d['vocabulary']
    names(words,VOCAB)
    if words['embedding']!='token_embd.weight':
        if 'token_embd.weight' in m.tensors:raise ValueError('ambiguous embedding')
        # The existing bank exporter consumes this spelling, always with
        # the file-backed tensor's own offset and byte extent.
        m.tensors['token_embd.weight']=m.tensors[words['embedding']]
    if not isinstance(d['blocks'],list) or len(d['blocks'])!=len(m.layers):raise ValueError('decoder layer count')
    for l,item in zip(m.layers,d['blocks']):
        if (not isinstance(item,dict) or set(item)!={'index','operation','weights'} or
            type(item['index']) is not int or item['index']!=l.index):
            raise ValueError(f'unknown block in layer {l.index}')
        op=item['operation']
        if l.attention in DENSE and op in (GATED,PLAIN):
            roles=ROLES['GQA'] if op==GATED else PLAIN_ROLES
        elif l.attention=='GDN' and op==PROFILES['GDN']:
            roles=ROLES['GDN']
        else:raise ValueError(f'unsupported mixer in layer {l.index}')
        names(item['weights'],roles)
        if set(item['weights'].values())&set(l.weights.values()):raise ValueError('overlap with expert weights')
    m.extensions['decoder']=d
    return m

def load(gguf,desc,context,decode,positions=None):
    decoder=None
    if desc:
        data=json.loads(desc.read_text(encoding='utf8'))
        if data.get('format')==FORMAT:
            if set(data)!={'format','model','decoder'}:raise ValueError('decoder fields')
            decoder=data['decoder']
            if not isinstance(decoder,dict):raise ValueError('decoder section')
            data=data['model']
        m=semantic_map(data,gguf if isinstance(gguf,GGUF) else GGUF(gguf))
    else:
        m=model(gguf,context)
        if decode and positions is not None:
            n=positions(m.hidden)
            if not 0<n<=m.max_context:raise ValueError('hidden sequence outside context range')
            m.context=n
            allocate_context(m,n)
    if decoder is not None or decode:
        bind_roles(m,decoder if decoder is not None else native_decoder(m))
    return m

def write_mixer(m,index,bindings,extent,out):
    names=m.extensions['decoder']['blocks'][index]['weights']
    rows=[]
    for role,kind,shape in bindings:
        name=names[role]
        t=m.tensors[name]
        size=prod(shape)*(2 if kind=='f16' else 4)
        if t['type']!=kind or t['ne']!=shape or t['bytes']!=size or t['layout']!='ggml_dim0_contiguous':
            raise ValueError(f'{role} shape or type of {name}')
        off=m.extensions['data_start']+t['offset']
        if off<0 or off+size>extent:raise ValueError('range of '+name)
        rows.append(f'{role} {kind} {off} {size}')
    if set(names)!={r[0] for r in bindings}:raise ValueError('unbound mixer role')
    if out is not None:
        with out.open('a',encoding='ascii') as f:f.write('\n'.join(rows)+'\n')

def describe():
    p=argparse.ArgumentParser(description='Export portable GGUF tensor names and decoder operations, without file offsets')
    p.add_argument('-m','--model',type=Path,required=True)
    p.add_argument('--mapping',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--context',type=int,default=4096,help='context for an unmapped GGUF')
    a=p.parse_args()
    if a.model.is_dir():
        from pascal_safetensors import load_directory,describe as safetensors_description
        m=load_directory(a.model,a.context,a.mapping)
        doc=safetensors_description(m)
    else:
        m=load(a.model,a.mapping,a.context,False)
        doc=portable_mapping(m)
    if not a.model.is_dir() and (m.architecture=='qwen35moe' or 'decoder' in m.extensions):
        if 'decoder' not in m.extensions:bind_roles(m,native_decoder(m))
        doc=dict(format=FORMAT,model=doc,decoder=m.extensions['decoder'])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf8') as f:
        json.dump(doc,f,indent=1,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    print('PASCAL_DESCRIPTION',doc['format'],m.architecture,len(m.layers),m.context)
if __name__=='__main__':describe()
