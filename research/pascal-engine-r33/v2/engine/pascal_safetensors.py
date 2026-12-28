"""Safetensors metadata and the biased GQA/MoE profile for Pascal V2."""
import json,math,struct
from pathlib import Path
from p60_model import Model,Layer,Route

def read_index(root):
    index=root/'model.safetensors.index.json'
    files=json.loads(index.read_bytes())['weight_map'] if index.exists() else None
    tensors={}
    for file in sorted(set(files.values()) if files else ['model.safetensors']):
        if Path(file).name!=file or not file.endswith('.safetensors') or any(c.isspace() for c in file):
            raise ValueError('invalid checkpoint filename')
        path=root/file
        size=path.stat().st_size
        with path.open('rb') as stream:
            length,=struct.unpack('<Q',stream.read(8))
            if not 2<=length<=min(100_000_000,size-8):raise ValueError('invalid safetensors header length')
            header=json.loads(stream.read(length))
        intervals=[]
        for name,spec in header.items():
            if name=='__metadata__':continue
            if name in tensors or files and files.get(name)!=file:raise ValueError('checkpoint index mismatch '+name)
            first,end=spec['data_offsets']
            dtype=spec['dtype']
            unit={'U8':1,'BF16':2,'F16':2,'F32':4}[dtype]
            shape=spec['shape']
            if (not all(type(x) is int and x>0 for x in shape) or first<0 or end+8+length>size
                or end-first!=math.prod(shape)*unit):raise ValueError('invalid safetensors extent '+name)
            tensors[name]=dict(file=file,offset=first+8+length,bytes=end-first,type=dtype,ne=shape,layout='row_major')
            intervals.append((first,end))
        at=0
        for first,end in sorted(intervals):
            if first!=at:raise ValueError('non-contiguous storage '+file)
            at=end
        if at+8+length!=size:raise ValueError('safetensors file extent '+file)
    if files and tensors.keys()!=files.keys():raise ValueError('incomplete shard index')
    return tensors

def gpt_oss(root,config,context,tensors):
    c=config
    n,h,m,q,k,d,e,t,v=[c[x] for x in ('num_hidden_layers','hidden_size','intermediate_size',
        'num_attention_heads','num_key_value_heads','head_dim','num_local_experts','num_experts_per_tok','vocab_size')]
    if (h,m,q,k,d,e,t)!=(2880,2880,64,8,64,32,4) or n!=24 or not c['attention_bias'] or c['tie_word_embeddings']:
        raise ValueError('unsupported GQA/MLP geometry for GPT-OSS-20B')
    if (c['quantization_config']['quant_method']!='mxfp4' or c['hidden_act']!='silu'
        or c.get('experts_per_token',t)!=t or len(c['layer_types'])!=n or c['sliding_window']<1):
        raise ValueError('unsupported expert or window contract')
    rope=dict(c['rope_scaling'],theta=c['rope_theta'])
    if (rope['rope_type']!='yarn' or rope.get('truncate',True) or
        not 0<rope['beta_slow']<rope['beta_fast'] or rope['factor']<1 or rope['theta']<=1):
        raise ValueError('expected continuous YaRN')
    def tensor(name,shape,kind='BF16'):
        a=tensors[name]
        if a['type']!=kind or a['ne']!=shape:raise ValueError('wrong shape or precision '+name)
        return name
    words=dict(embedding=tensor('model.embed_tokens.weight',[v,h]),vocab_norm=tensor('model.norm.weight',[h]),
               vocab_output=tensor('lm_head.weight',[v,h]))
    layers=[]
    for i,kind in enumerate(c['layer_types']):
        window={'sliding_attention':c['sliding_window'],'full_attention':0}[kind]
        base=f'model.layers.{i}.'
        weights={}
        def bind(role,name,shape,dt='BF16'):weights[role]=tensor(base+name,shape,dt)
        bind('pre','input_layernorm.weight',[h])
        bind('post','post_attention_layernorm.weight',[h])
        bind('sink','self_attn.sinks',[q])
        for role,rows,cols in [('q',q*d,h),('k',k*d,h),('v',k*d,h),('o',h,q*d),('router',e,h)]:
            stem='mlp.router' if role=='router' else 'self_attn.'+role+'_proj'
            bind(role,stem+'.weight',[rows,cols])
            bind(role+'_bias',stem+'.bias',[rows])
        for role,rows,cols in [('gate_up',2*m,h),('down',h,m)]:
            name='mlp.experts.'+role+'_proj'
            bind(role+'_blocks',name+'_blocks',[e,rows,cols//32,16],'U8')
            bind(role+'_scales',name+'_scales',[e,rows,cols//32],'U8')
            bind(role+'_bias',name+'_bias',[e,rows])
        length=min(context,window) if window else context
        layers.append(Layer(i,'GQA',q,k,d,d,m,0,'none',
            dict(type='fp16_kv',window=window,positions=length,bytes=4*length*k*d,sink=True),weights))
    precision=dict(source_experts='MXFP4_E2M1_E8M0',source_other='BF16',weights='FP16',
        expert_expansion='load-time GPU',kv='FP16',accumulator='FP32',activation='FP32',
        norm_bias_sinks='FP32',routing='FP32')
    spec=Model('gpt_oss',h,c['max_position_embeddings'],context,Route(e,t,'identity','none','softmax'),
        rope,'silu_clamp',dict(type='rms',epsilon=c['rms_norm_eps']),precision,layers,tensors,
        dict(format='safetensors',vocabulary=words,vocab_size=v,decoder='biased_gqa_moe',
            activation=dict(interleaved=True,alpha=1.702,limit=c['swiglu_limit'],linear_offset=1.),
            router_bias='before_topk_and_softmax',eos=c['eos_token_id']))
    spec.validate()
    return spec

def describe(spec):
    doc=spec.encode()
    del doc['tensors']
    return dict(format='p60-decoder-v2',model=doc,decoder=spec.extensions['decoder'])

def load_directory(root,capacity,mapping=None):
    config=json.loads((root/'config.json').read_bytes())
    arch=config['model_type']
    adapters={'gpt_oss':gpt_oss}
    if arch not in adapters:raise ValueError('unsupported directory architecture '+arch)
    spec=adapters[arch](root,config,capacity,read_index(root))
    if mapping and json.loads(mapping.read_bytes())!=describe(spec):raise ValueError('model description mismatch')
    return spec

def write_table(spec,path):
    r=spec.rope
    a=spec.extensions['activation']
    l=spec.layers[0]
    feed=spec.feed(l.index)
    if feed.kind!='routed' or any(spec.feed(layer.index)!=feed for layer in spec.layers):
        raise ValueError('the tensor-parallel bank requires homogeneous routed FFNs')
    with path.open('x',encoding='ascii') as f:
        print('p60-bank-v2',len(spec.layers),feed.hidden,feed.width,feed.banks,
            feed.selected,l.heads,l.kv_heads,l.dim,spec.context,spec.extensions['vocab_size'],
            spec.norm['epsilon'],r['theta'],r['factor'],r['original_max_position_embeddings'],
            r['beta_fast'],r['beta_slow'],a['alpha'],a['limit'],a['linear_offset'],file=f)
        print(*(x.state['window'] for x in spec.layers),file=f)
        def emit(i,roles):
            for role,name in roles.items():
                x=spec.tensors[name]
                print(i,role,x['file'],x['type'],x['offset'],x['bytes'],file=f)
        emit(-1,spec.extensions['vocabulary'])
        for layer in spec.layers:emit(layer.index,layer.weights)

