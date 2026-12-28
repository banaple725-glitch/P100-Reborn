"""Bind the text GDN path from the checkpoint's actual GGUF tensor shapes."""
from pascal_adapter import write_mixer
from math import isfinite

def bind_text_gdn(model,index,file_bytes,path):
    layer=model.layers[index]
    cfg=layer.state
    key=cfg.get('group_count')
    heads=cfg.get('time_step_rank')
    if ('decoder' not in model.extensions or layer.attention!='GDN' or
        not 0<model.context<=model.max_context or model.norm['type']!='rms' or
        type(key) is not int or type(heads) is not int or not 0<key<=heads<=65535 or heads%key or
        cfg.get('conv_kernel')!=4 or cfg.get('state_size')!=128 or cfg.get('accumulator')!='f32' or
        cfg.get('inner_size')!=heads*128):
        raise ValueError('unrecognized recurrent text geometry or state representation')
    width=heads*128
    channels=width+2*key*128
    # The first portable maps carry the GGUF SSM fields without the four
    # derivative names. The same equalities hold for both map generations.
    derived={'key_heads':cfg['group_count'],'key_dim':cfg['state_size'],
             'value_heads':cfg['time_step_rank'],'value_dim':cfg['inner_size']//cfg['time_step_rank']}
    if any(cfg.get(k,v)!=v for k,v in derived.items()):
        raise ValueError('inconsistent recurrent key/value dimensions')
    h=model.hidden
    eps=model.norm['epsilon']
    if not isfinite(eps) or eps<=0:raise ValueError('invalid normalization epsilon')
    bindings=[
        ('norm_before','f32',[h]),
        ('norm_after','f32',[h]),
        ('qkv_projection','f16',[h,channels]),
        ('gate_projection','f16',[h,width]),
        ('alpha_projection','f16',[h,heads]),
        ('beta_projection','f16',[h,heads]),
        ('step_bias','f32',[heads]),
        ('decay_coefficient','f32',[heads]),
        ('conv_taps','f32',[4,channels]),
        ('gdn_norm','f32',[128]),
        ('attention_output','f16',[width,h])]
    write_mixer(model,index,bindings,file_bytes,path)
    # A two-field descriptor has always denoted K16/V32. Keep its
    # spelling so these maps still work with the earlier installed binaries.
    tail='' if (key,heads)==(16,32) else f' {key} {heads}'
    return f"{model.context} {eps}"+tail
