"""Resolve a text decoder block from the loaded model description.
All matrix offsets come from the current GGUF, even for a derivative model.
"""
from pascal_adapter import write_mixer,DENSE,GATED,PLAIN
from math import sqrt, isfinite

def bind_text_attention(model,index,file_bytes,path):
    layer=model.layers[index]
    if ('decoder' not in model.extensions or layer.attention not in DENSE or layer.dim!=layer.value_dim or
          model.norm['type']!='rms' or layer.state['type']!='f16' or not 0<model.context<=model.max_context):
        raise ValueError('this adapter requires a dense causal text attention layer in an FP16 KV context')
    op=model.extensions['decoder']['blocks'][index]['operation']
    if op not in (GATED,PLAIN):raise ValueError('unknown rotary attention profile')
    gate=op==GATED
    h=model.hidden
    d,q,k=layer.dim,layer.heads,layer.kv_heads
    count,base=model.rope['dimension_count'],model.rope['freq_base']
    eps=model.norm['epsilon']
    if layer.attention!=('MHA' if q==k else 'MQA' if k==1 else 'GQA'):raise ValueError('inconsistent KV head sharing')
    sections=model.rope.get('dimension_sections')
    if not (0<d<=256 and 0<k<=q and q%k==0 and 0<count<=d and count%2==0 and
          isfinite(eps) and eps>0 and isfinite(base) and base>1 and
          ((sections is None and not gate) or (sections and 2*sum(sections)==count)) and layer.state['capacity']>=model.context):
        raise ValueError('invalid rotary or KV geometry')
    meta=model.extensions.get('metadata',{})
    if any(x.startswith('rope.scaling.') and x!='rope.scaling.type' for x in meta) or meta.get('rope.scaling.type','none')!='none':
        raise NotImplementedError('scaled RoPE needs its own position adapter')
    scale=meta.get('attention.scale',0.) or 1./sqrt(d)
    if not isfinite(scale) or scale<=0:raise ValueError('invalid attention scale')
    args=[d,q,k,count,model.context,base,eps,scale]
    bindings=[
        ('norm_before','f32',[h]),
        ('query_norm','f32',[d]),
        ('key_norm','f32',[d]),
        ('norm_after','f32',[h]),
        ('query_gate' if gate else 'query_projection','f16',[h,(2 if gate else 1)*q*d]),
        ('key_projection','f16',[h,k*d]),
        ('value_projection','f16',[h,k*d]),
        ('attention_output','f16',[q*d,h])]
    write_mixer(model,index,bindings,file_bytes,path)
    return ' '.join(map(str,args))+('' if gate else ' plain')
