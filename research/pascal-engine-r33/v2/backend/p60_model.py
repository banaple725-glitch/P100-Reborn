"""Read GGUF v3 shape/tensor metadata without materializing the weights or tokenizer."""
from dataclasses import dataclass,asdict,field
from pathlib import Path
from collections import Counter
import argparse,json,re,struct,math
from typing import Optional
@dataclass(frozen=True)
class Route:
    experts:int
    top_k:int
    score:str
    before:str
    after:str
    scale:float=1
    bias:float=0
    clamp:float=0
    tie:str="lower_id"
    groups:int=0
    kept_groups:int=0
    group_score:str="none"
    selection_bias:bool=False
    logits:str="linear_f32"
    def validate(self):
        if not 1<=self.top_k<=min(64,self.experts) or self.experts>1024:raise ValueError('unsupported K or expert count')
        if self.score not in ('softmax','sigmoid','identity') or self.tie not in ('lower_id','higher_id'):raise ValueError('route score/tie')
        if (self.before,self.score) not in [('softmax','softmax'),('none','sigmoid'),('none','identity')]:raise ValueError('pre-normalization')
        if self.after not in ('none','sum','softmax') or (self.after=='softmax')!=(self.score=='identity'):raise ValueError('post-normalization')
        if self.logits!='linear_f32':raise ValueError('logit projection')
        if self.groups:
            if not 0<self.kept_groups<=self.groups or self.experts%self.groups or self.top_k>self.kept_groups*self.experts//self.groups:raise ValueError('group size')
            if self.group_score not in ('max','sum_best_two') or (self.group_score=='sum_best_two' and self.experts//self.groups<2):raise ValueError('group policy')
        elif self.kept_groups or self.group_score!='none':raise ValueError('missing groups')
        if not all(math.isfinite(x) for x in [self.scale,self.bias,self.clamp]) or min(self.clamp,self.bias)<0:raise ValueError('invalid route scalar')
        if self.after!='sum' and (self.bias or self.clamp):raise ValueError('unsupported denominator')
@dataclass
class Layer:
    index:int
    attention:str
    heads:int
    kv_heads:int
    dim:int
    value_dim:int
    intermediate:int
    shared:int
    shared_gate:str
    state:dict
    weights:dict
    dense_intermediate:int=0
    shared_count:int=0
    feed:str='routed'
    @property
    def routed(self):return self.feed=='routed'
    @property
    def width(self):return self.intermediate if self.routed else self.dense_intermediate

@dataclass(frozen=True)
class Feed:
    kind:str
    hidden:int
    width:int
    shared:int
    activation:str
    banks:int
    selected:int
    source:str
    def matrices(self,active=False):
        """Logical matrix storage after expansion. Excludes router, biases and norm."""
        n=self.selected if active else self.banks
        return 2*self.hidden*((2 if self.kind=='linear' else 3)*self.width*n+3*self.shared)

@dataclass
class Model:
    architecture:str
    hidden:int
    max_context:int
    context:int
    route:Optional[Route]
    rope:dict
    activation:str
    norm:dict
    precision:dict
    layers:list[Layer]
    tensors:dict
    extensions:dict=field(default_factory=dict)
    def feed(self,index):
        layer=self.layers[index]
        route=self.route if layer.routed else None
        source=self.precision.get('source_experts','FP16') if layer.routed else self.tensors[layer.weights['down']]['type']
        return Feed(layer.feed,self.hidden,layer.width,layer.shared,self.activation,
                    route.experts if route else 1,route.top_k if route else 1,source)
    def validate(self):
        if self.route is not None:self.route.validate()
        if bool(self.route)!=any(x.routed for x in self.layers):raise ValueError('router/layer mismatch')
        if self.hidden<=0 or not self.layers or not 0<self.context<=self.max_context:raise ValueError('context or hidden')
        for i,x in enumerate(self.layers):
            if x.index!=i or min(x.heads,x.kv_heads,x.dim,x.value_dim,x.width)<1:raise ValueError(f'layer {i}')
            if x.feed not in ('routed','linear','gated'):raise ValueError('unknown FFN kind')
            if not x.routed and (x.shared or x.shared_count or x.intermediate or x.shared_gate!='none'):
                raise ValueError('routed parameters in dense block')
            if x.attention in ('MHA','GQA','MQA'):
                window=x.state.get('window',0)
                if type(window) is not int or window<0 or type(x.state.get('sink',False)) is not bool:
                    raise ValueError('invalid attention history')
            if x.heads%x.kv_heads:raise ValueError('non-integral GQA ratio')
            if x.attention not in ('MHA','GQA','MQA','GDN','QSA','MLA','SSM'):raise ValueError('unknown attention')
            if x.shared_gate not in ('none','sigmoid') or (x.shared and not x.shared_count):raise ValueError('shared expert policy')
        if self.activation not in ('silu','gelu_erf','relu','silu_clamp'):raise ValueError('activation')
    def encode(self):
        self.validate()
        obj=asdict(self)
        for block in obj['layers']:
            if block['feed']=='routed':block.pop('feed')
        return obj
class GGUF:
    # Type codes are from the version 3 wire format. Reject unknown input.
    fmt={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def number(self,fmt):
        raw=self.f.read(struct.calcsize('<'+fmt))
        return struct.unpack('<'+fmt,raw)[0]
    def string(self,keep=True):
        n=self.number('Q')
        if n>self.size-self.f.tell():raise ValueError('truncated GGUF string')
        if not keep:self.f.seek(n,1);return None
        return self.f.read(n).decode('utf-8')
    def field(self,t,keep=True):
        if t==8:return self.string(keep)
        if t==9:
            item,n=self.number('I'),self.number('Q')
            if n>self.size:raise ValueError('invalid metadata array')
            if not keep and item in self.fmt:self.f.seek(n*struct.calcsize('<'+self.fmt[item]),1);return None
            if not keep:
                for _ in range(n):self.field(item,False)
                return None
            return [self.field(item) for _ in range(n)]
        return self.number(self.fmt[t])
    def __init__(self,path):
        self.size=Path(path).stat().st_size
        self.meta={};self.tensors={}
        with open(path,'rb') as self.f:
            if self.f.read(4)!=b'GGUF' or self.number('I')!=3:raise ValueError('GGUF v3 required')
            tensors,fields=self.number('Q'),self.number('Q')
            for _ in range(fields):
                key=self.string()
                take=not key.startswith(('tokenizer.','general.')) or key in ('general.architecture','general.alignment')
                val=self.field(self.number('I'),take)
                if take:self.meta[key]=val
            for _ in range(tensors):
                name=self.string()
                nd=self.number('I')
                if not 1<=nd<=4:raise ValueError(name)
                ne=[self.number('Q') for i in range(nd)]
                kind=self.number('I');offset=self.number('Q')
                if name in self.tensors or kind not in (0,1) or min(ne)<1:raise ValueError(f'unsupported GGUF tensor {name} type={kind}')
                self.tensors[name]={'ne':ne,'type':['f32','f16'][kind],'layout':'ggml_dim0_contiguous','offset':offset,'bytes':math.prod(ne)*(4 if kind==0 else 2)}
            align=self.meta.get('general.alignment',32)
            self.start=(self.f.tell()+align-1)//align*align
            last=0
            for n,t in sorted(self.tensors.items(),key=lambda x:x[1]['offset']):
                if t['offset']<last or t['offset']%align:raise ValueError('overlapping or unaligned tensor '+n)
                last=t['offset']+t['bytes']
            if self.start+last>self.size:raise ValueError('incomplete weights')
def at(v,i):return v[i] if isinstance(v,list) else v
def allocate_context(m,capacity=None):
    """The evaluated prefix and the allocated cells are different quantities."""
    capacity=m.context if capacity is None else capacity
    if type(capacity) is not int or not m.context<=capacity<=m.max_context:raise ValueError('cache capacity')
    md=m.extensions['metadata']
    for layer in m.layers:
        state=layer.state
        if layer.attention=='GDN':
            state.update(key_heads=state['group_count'],key_dim=state['state_size'],
                         value_heads=state['time_step_rank'],value_dim=state['inner_size']//state['time_step_rank'])
        else:
            window=state.get('window',0)
            rows=min(window,capacity) if window else capacity
            state.update(capacity=capacity,bytes=rows*layer.kv_heads*(layer.dim+layer.value_dim)*2)
            if window or 'positions' in state:state['positions']=rows
            if layer.attention=='QSA':
                if m.architecture!='qwen4exp':raise ValueError('unmapped index cache')
                # GGML hybrid-idx packs the raw key and pooled key side by side
                # in every cache cell. Only representative rows enter scoring.
                row_bytes=state['index_width']*2
                state.update(index_layout='raw_and_pooled',index_row_bytes=2*row_bytes,
                             index_bytes=capacity*2*row_bytes,
                             representative_bytes=math.ceil(m.context/state['ratio'])*row_bytes)
        if layer.index in md.get('ple.layers',[]):
            features=m.tensors[f'blk.{layer.index}.hc_attn_norm.weight']['ne'][0]
            state['ple_bytes']=4*(md['ple.conv_kernel']-1)*md['ple.ngram_size']*features
    m.extensions['allocated_context']=capacity
    return m

def model(path,context,capacity=None):
    f=path if isinstance(path,GGUF) else GGUF(path)
    arch=f.meta['general.architecture']
    if arch not in ('qwen4exp','qwen35moe'):raise NotImplementedError('untested GGUF adapter '+arch)
    md={k[len(arch)+1:]:v for k,v in f.meta.items() if k.startswith(arch+'.')}
    h,n=md['embedding_length'],md['block_count']
    if md.get('nextn_predict_layers',0) or any(z.startswith('mtp.') for z in f.tensors):raise ValueError('expected base model only')
    route=Route(md['expert_count'],md['expert_used_count'],'softmax','softmax','sum',md.get('expert_weights_scale',1.0) or 1.0,clamp=6.103515625e-5)
    layers=[]
    for i in range(n):
        names={name[len(f'blk.{i}.'):]:name for name in f.tensors if name.startswith(f'blk.{i}.')}
        def tensor(role,required=True):
            if role+'.weight' in names:return names[role+'.weight']
            if required:raise KeyError(f'layer {i} lacks {role}')
        e=at(md['expert_feed_forward_length'],i)
        heads=at(md['attention.head_count'],i);kv=at(md['attention.head_count_kv'],i)
        dim=at(md['attention.key_length'],i);vdim=at(md.get('attention.value_length',dim),i)
        shared=at(md.get('expert_shared_feed_forward_length',0),i)
        weights={'router':tensor('ffn_gate_inp'),'down':tensor('ffn_down_exps')}
        both=tensor('ffn_gate_up_exps',False)
        if both:weights.update(gate_up=both)
        else:weights.update(gate=tensor('ffn_gate_exps'),up=tensor('ffn_up_exps'))
        if shared:
            weights.update(shared_gate=tensor('ffn_gate_inp_shexp'),shared_down=tensor('ffn_down_shexp'),
                           shared_up=tensor('ffn_up_shexp'),shared_act=tensor('ffn_gate_shexp'))
        for role,name in weights.items():
            if f.tensors[name]['type']!=('f32' if role in ('router','shared_gate') else 'f16'):raise ValueError('unsupported source precision '+name)
        for role,shape in {'gate':[h,e,route.experts],'up':[h,e,route.experts],'gate_up':[h,e*2,route.experts],
                           'down':[e,h,route.experts],'router':[h,route.experts]}.items():
            if role in weights and f.tensors[weights[role]]['ne']!=shape:raise ValueError(f'layer {i} {role} mismatch')
        recurrent=bool(at(md['attention.recurrent_layers'],i)) if 'attention.recurrent_layers' in md else any('ssm_' in key for key in names)
        layout='MHA' if kv==heads else 'MQA' if kv==1 else 'GQA'
        if recurrent:
            layout='GDN'
            state={k[4:]:v for k,v in md.items() if k.startswith('ssm.')}
            state['accumulator']='f32'
            state['bytes']=4*(state['state_size']*state['inner_size']+(state['conv_kernel']-1)*
                          (state['inner_size']+2*state['group_count']*state['state_size']))
        else:
            state={'type':'f16','capacity':context,'bytes':context*kv*(dim+vdim)*2}
            if 'attention.indexer.top_k' in md:
                layout='QSA'
                ratio=at(md['attention.compress_ratios'],i)
                if ratio<1 or md['attention.indexer.top_k']%ratio:raise ValueError('invalid compression')
                state.update(index_heads=md['attention.indexer.head_count'],index_width=md['attention.indexer.key_length'],
                            rows=md['attention.indexer.top_k'],ratio=ratio,representatives=md['attention.indexer.top_k']//ratio)
        layers.append(Layer(i,layout,heads,kv,dim,vdim,e,shared,'sigmoid' if shared else 'none',state,weights,
                           at(md.get('feed_forward_length',0),i),int(bool(shared))))
    contract={'weights':'f16 matrices plus source f32 parameters including router and shared gate','kv':'f16','state':'f32',
        'gate_up':'warp FP32 ordered FMA','router':'FP32 logits and softmax','down':'original half2 partial chains, FP32 tree',
        'mix':'FP32 ordered by selected rank','dense':'original per-operator MMVF tree','attention':'existing GGML per-kernel contract'}
    out=Model(arch,h,md['context_length'],context,route,{k[5:]:v for k,v in md.items() if k.startswith('rope.')},
              'silu',{'type':'rms','epsilon':md['attention.layer_norm_rms_epsilon']},contract,layers,f.tensors,
              {'metadata':md,'data_start':f.start,'weights_bytes':sum(x['bytes'] for x in f.tensors.values())})
    out.validate()
    return allocate_context(out,capacity)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path');parser.add_argument('context',type=int);parser.add_argument('out')
    parser.add_argument('--capacity',type=int,help='allocated KV cells including generation and engine padding')
    args=parser.parse_args()
    m=model(args.path,args.context,args.capacity)
    Path(args.out).write_text(json.dumps(m.encode(),indent=1)+'\n')
    print(m.architecture,m.hidden,len(m.layers),Counter(x.attention for x in m.layers),len(m.tensors),m.extensions['weights_bytes'])
