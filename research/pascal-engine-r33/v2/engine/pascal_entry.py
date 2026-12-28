"""One GGUF read and one declared decoder profile per installed text request."""
from dataclasses import dataclass
from pathlib import Path
import argparse,sys,hashlib
from pascal_adapter import GGUF,load,DENSE
from p60_model import model,allocate_context

@dataclass(frozen=True)
class TextProfile:
    decoder:str
    mixers:tuple
    default_order:str
    def bind(self,spec,options,args):
        kinds={x.attention for x in spec.layers}
        if not kinds.issubset(self.mixers):
            raise ValueError('unsupported mixer for '+self.decoder)
        if not options.auto:return None
        # Keep explicit card order, kernel order and branch options. Only the
        # hardware planner decides the active subset and bank assignment.
        flags=[]
        if not any((options.choose_range,options.devices,options.choose is not None,options.cards is not None)):
            flags+=['--choose-range','1','16']
        fixed=self.decoder=='decoder' and all(not x.routed for x in spec.layers)
        if not options.order:flags+=['--order','WarpF32' if fixed else self.default_order]
        def has(key):return any(a==key or a.startswith(key+'=') for a in args)
        def enable(*keys):flags.extend(key for key in keys if not has(key))
        enable('--device-vote')
        # This requests a capability. The live selector checks actual
        # topology, layout, target, route order and aligned packet width.
        if (not fixed and self.decoder!='tensor' and spec.route and
                not has('--rank-tiles') and not has('--no-publish-ranks')):
            enable('--publish-ranks')
        if not has('--branch-order') and not fixed:
            flags+=['--branch-order','all' if self.decoder=='tensor' else 'moe']
        if self.decoder=='tensor':
            enable('--tune','--tune-experts','--tune-head','--chain-graphs','--direct-returns','--map-front','--paired-gate','--publish-rms','--return-quads','--post-attention')
        elif self.decoder=='hc':
            enable('--chain-hc')
            if 'QSA' in kinds and options.cards is None and not has('--qsa-panels'):
                flags+=['--qsa-panels','4']
        else:
            if 'GDN' in kinds:enable('--join-history')
            if not fixed and not has('--ranked'):enable('--ranked-view')
            if len(spec.layers)>1:
                enable('--chain-graphs')
                if not fixed and not has('--bank-graph'):enable('--chain-owner')
            if not fixed:
                if not has('--front-cards'):enable('--price-front')
                enable('--map-front','--tune','--tune-experts')
            enable('--stack-projections','--tune-head','--tune-front')
        if has('--compact-vote') and '--tune-head' in flags:flags.remove('--tune-head')
        args.extend(flags)
        return dict(adapter=self.decoder,architecture=spec.architecture,layers=len(spec.layers),
                    mixers=sorted(kinds),defaults=flags,
                    placement='explicit' if options.cards is not None or options.devices else 'topology')

profiles={
    'gpt_oss':TextProfile('tensor',('GQA',),'WarpF32'),
    'qwen35moe':TextProfile('decoder',('GDN',*DENSE),'NativeStep'),
    'qwen4exp':TextProfile('hc',('GDN','QSA'),'NativeStep'),
}
def compiled_dispatch(lines):
    summary={}
    for row in lines:
        if not row.startswith('step_plan '):continue
        _,label,*pairs=row.split()
        summary[label]={k:int(v) for k,v in (item.split('=',1) for item in pairs)}
    return summary

def event_options(parser,device=False,host_inputs=False):
    if host_inputs:
        parser.add_argument('--balance-ranks',action='store_true',help='compare bank subsets by the expected last worker under uniform Top-K without replacement')
        parser.add_argument('--bank-team',type=int,metavar='N',help='cap active expert banks while preserving front and vocabulary placement')
        parser.add_argument('--bank-submit-us',type=float,metavar='US',help='price successive remote bank submissions using measured CPU intervals')
    if host_inputs:parser.add_argument('--map-expert-input',action='store_true',help='use a mapped page for remote expert ranks and activation')
    if host_inputs:parser.add_argument('--publish-ranks',action=argparse.BooleanOptionalAction,help='publish selected ranks and current FP32 activation from the same CTA')
    if host_inputs:parser.add_argument('--early-bound',action='store_true',help='reduce the softmax cut with its FP32 normalizer')
    if host_inputs:parser.add_argument('--rank-tiles',action='store_true',help='use four warps to rank exact survivors of a native 256-way softmax')
    if host_inputs:parser.add_argument('--queue-input',action='store_true',help='release pinned input rows after their last stream read')
    parser.add_argument('--keep-prefix-output',action='store_true',help='retain unused hidden outputs before the final input')
    parser.add_argument('--prefer-local-memory',action='store_true',help='prefer the decode CPU NUMA node when there is no caller policy')
    issue=parser.add_mutually_exclusive_group()
    issue.add_argument('--device-issue',type=int,choices=range(2,17),metavar='N',help='issue N or more event-dependent branches on dedicated device threads')
    issue.add_argument('--parallel-issue',type=int,choices=range(2,17),metavar='N',help='split N or more independent submissions across two host threads')
    parser.add_argument('--arrival-order',action='store_true',help='retire the predicted earlier events first at independent multiway joins')
    parser.add_argument('--branch-order',choices=['all','moe','front','head'],help='compile longer predicted sibling branches first')
    parser.add_argument('--owner-last',choices=['all','moe','front'],help='submit a separable owner branch after its remote siblings')
    if device:parser.add_argument('--device-graph',action='store_true',help='compile eligible cross-device slices, preserving CPU relay edges')
    parser.add_argument('--graph-wait',action='store_true',help='bind eligible input waits and return events to CUDA graphs')
    joins=parser.add_mutually_exclusive_group()
    joins.add_argument('--overlap-joins',type=int,choices=range(2,11),metavar='N',help='let an independent preceding compute graph overlap multiple arrivals')
    joins.add_argument('--join-owner',type=int,choices=range(2,11),metavar='N',help='combine an independent owner graph with the consumer of N or more returns')
    joins.add_argument('--join-events',type=int,choices=range(2,11),metavar='N',help='lower N or more waits into the consumer graph')
    parser.add_argument('--graph-signal',action='store_true',help='publish eligible return events inside CUDA graphs')

def event_environment(a,env):
    for option,key in [('bank_team','P60_BANK_TEAM'),('bank_submit_us','P60_BANK_SUBMIT_US')]:
        env.pop(key,None)
        value=getattr(a,option,None)
        if value is None:continue
        import math
        if not math.isfinite(value) or value<=0 or (option=='bank_team' and value<2):
            raise ValueError('invalid '+option)
        env[key]=str(value)
    env.pop('P60_DISTRIBUTION_COST',None)
    if getattr(a,'balance_ranks',False):env['P60_DISTRIBUTION_COST']='1'
    env.pop('P60_MAP_EXPERT_INPUT',None)
    if getattr(a,'map_expert_input',False):env['P60_MAP_EXPERT_INPUT']='1'
    env.pop('P60_EARLY_BOUND',None)
    if getattr(a,'early_bound',False):
        if a.publish_ranks is False:raise ValueError('early-bound requires publish-ranks')
        a.publish_ranks=True
        env['P60_EARLY_BOUND']='1'
    env.pop('P60_PUBLISH_RANKS',None)
    if getattr(a,'publish_ranks',False):
        if getattr(a,'rank_tiles',False):raise ValueError('choose one rank kernel')
        env['P60_PUBLISH_RANKS']='1'
    env.pop('P60_RANK_TILES',None)
    if getattr(a,'rank_tiles',False):env['P60_RANK_TILES']='1'
    env.pop('P60_QUEUE_INPUT',None)
    if getattr(a,'queue_input',False):env['P60_QUEUE_INPUT']='1' 
    env.pop('P60_KEEP_PREFIX_OUTPUT',None)
    if a.keep_prefix_output:env['P60_KEEP_PREFIX_OUTPUT']='1'
    for name in ('P60_GRAPH_WAIT','P60_GRAPH_SIGNAL'):env.pop(name,None)
    env.pop('P60_JOIN_MIN',None)
    env.pop('P60_JOIN_ROOTS',None)
    env.pop('P60_JOIN_OWNER',None)
    if a.join_owner:
        env['P60_JOIN_MIN']=str(a.join_owner)
        env['P60_JOIN_OWNER']='1'
    if a.join_events:env['P60_JOIN_MIN']=str(a.join_events)
    if a.overlap_joins:
        env['P60_JOIN_MIN']=str(a.overlap_joins)
        env['P60_JOIN_ROOTS']='1' 
    env.pop('P60_OWNER_LAST',None)
    if a.owner_last:env['P60_OWNER_LAST']=a.owner_last
    env.pop('P60_THREADS_LOCAL',None)
    if a.prefer_local_memory:env['P60_THREADS_LOCAL']='1'
    env.pop('P60_PARALLEL_ISSUE',None)
    env.pop('P60_DEVICE_ISSUE',None)
    if a.device_issue:
        env['P60_PARALLEL_ISSUE']=str(a.device_issue)
        env['P60_DEVICE_ISSUE']='1'
    if a.parallel_issue:env['P60_PARALLEL_ISSUE']=str(a.parallel_issue)
    env.pop('P60_ARRIVAL_ORDER',None)
    if a.arrival_order:env['P60_ARRIVAL_ORDER']='1'
    env.pop('P60_BRANCH_ORDER',None)
    if a.branch_order:env['P60_BRANCH_ORDER']=a.branch_order
    env.pop('P60_DEVICE_GRAPH',None)
    if getattr(a,'device_graph',False):env['P60_DEVICE_GRAPH']='1'
    if a.graph_wait:env['P60_GRAPH_WAIT']='1'
    if a.graph_signal or a.graph_wait:env['P60_GRAPH_SIGNAL']='1'

def resolve(argv):
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('-m','--model',type=Path)
    p.add_argument('--mapping',type=Path)
    p.add_argument('--context',type=int)
    p.add_argument('--auto',action='store_true')
    p.add_argument('--order')
    p.add_argument('--cards',type=int)
    p.add_argument('--devices',nargs='+',type=int)
    p.add_argument('--choose',type=int)
    p.add_argument('--choose-range',type=int,nargs=2)
    a,_=p.parse_known_args(argv)
    if a.model is None:return 'decoder',None,None
    if a.model.is_dir():
        from pascal_safetensors import load_directory
        spec=load_directory(a.model,a.context if a.context is not None else 4096,a.mapping)
        profile=profiles[spec.architecture]
        return profile.decoder,spec,profile.bind(spec,a,argv)
    header=GGUF(a.model)
    arch=header.meta['general.architecture']
    profile=profiles.get(arch)
    if not profile:
        if not a.mapping:p.error('a supported decoder mapping is required for '+arch)
        # An external mapped decoder has to pass the full role checks in load.
        profile=TextProfile('decoder',('GDN',*DENSE),'WarpF32')
    capacity=a.context if a.context is not None else 4096
    if profile.decoder=='hc':
        spec=model(header,capacity)
        if a.mapping:
            # HC uses the native tensor layout. A portable bank description
            # is valid only when all original routing and shape roles agree.
            from p60_descriptor import portable_mapping
            mapped=load(header,a.mapping,capacity,False)
            mapped.context=capacity
            allocate_context(mapped,capacity)
            if portable_mapping(mapped)!=portable_mapping(spec):
                p.error('HC description conflicts with its native decoder')
    else:
        spec=load(header,a.mapping,capacity,True)
    return profile.decoder,spec,profile.bind(spec,a,argv)


class SelectionFile:
    """Separate choices visible at compilation from measurements saved later."""
    def __init__(self,path):
        self.path=path
        self.before=hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None

    def record(self,data,archive=None):
        if not self.path:return
        data['registry_before_sha256']=self.before
        if not self.path.is_file():return
        content=self.path.read_bytes()
        if archive:archive.write_bytes(content)
        data['registry_sha256']=hashlib.sha256(content).hexdigest()

def relay_environment(options,env,automatic):
    # Private request directory. Existing directed profiles take precedence.
    env.pop('P60_CALIBRATE_RELAY',None)
    env.pop('P60_RELAY_PROFILE',None)
    if options.links:
        env['P60_RELAY_PROFILE']=str(options.links.resolve(strict=True))
    elif options.auto and automatic:
        env['P60_CALIBRATE_RELAY']=str((options.out/'relay-cost.tsv').resolve())


def placement_environment(a,env,cache,spec,executable,request):
    """Register only shape and policy data. Per-request text and runtime
    buffers never participate in the persistent placement cache."""
    import json
    for name in ('P60_PLAN_FILE','P60_PATH_FILE','P60_PLACEMENT_RECEIPT'):
        env.pop(name,None)
    if not a.auto or not cache or not ('P60_CALIBRATE_RELAY' in env or 'P60_RELAY_PROFILE' in env):return
    root=Path(cache).resolve()/'placement'
    root.mkdir(parents=True,exist_ok=True)
    def stamp(name,parts):
        key=hashlib.sha256(json.dumps(parts,sort_keys=True,separators=(',',':')).encode('utf8'))
        return str(root/(name+'-'+key.hexdigest()[:32]))
    relay=[executable,spec.hidden,spec.route.top_k if spec.route else 0]
    layout=[]
    for b in spec.layers:
        layout.append([b.attention,b.heads,b.kv_heads,b.dim,b.value_dim,b.intermediate,
                       b.shared,b.shared_gate,b.shared_count,b.dense_intermediate,b.state,vars(spec.feed(b.index))])
    config={k:v for k,v in env.items() if k.startswith('P60_') and
            k not in ('P60_CALIBRATE_RELAY','P60_PANEL_REGISTRY','P60_REGISTRY')}
    for key in ('P60_PANEL_TIMES','P60_GDN_TIMES','P60_RELAY_PROFILE'):
        if key in config:config[key]=hashlib.sha256(Path(config[key]).read_bytes()).hexdigest()
    plan=[relay,spec.architecture,spec.context,spec.activation,vars(spec.route) if spec.route else None,layout,
          spec.precision,request,config]
    env['P60_PATH_FILE']=stamp('paths',relay)
    env['P60_PLAN_FILE']=stamp('devices',plan)
    env['P60_PLACEMENT_RECEIPT']=str((a.out/'placement.tsv').resolve())


def calibration_summary(data,env):
    if 'P60_PLACEMENT_RECEIPT' in env:
        path=Path(env['P60_PLACEMENT_RECEIPT'])
        if path.is_file():
            data['cache_hits']={k:bool(int(v)) for k,v in
                    (line.split() for line in path.read_text(encoding='ascii').splitlines())}
    # The TSV stays on the local host. No bus names in the summary.
    if 'P60_CALIBRATE_RELAY' not in env:return
    path=Path(env['P60_CALIBRATE_RELAY'])
    if not path.exists():return  # no directed pair on a single card
    from statistics import median
    header,*rows=path.read_text(encoding='ascii').splitlines()
    values=[v.split() for v in rows]
    if header!='p60-host-paths-v1' or not values:raise ValueError('bad host observation')
    data['relay_calibration']=dict(directed=len(rows),bytes=int(values[0][2]),samples_per_size=11,
        median_us=median(float(v[3]) for v in values),p90_median_us=median(float(v[4]) for v in values),
        payload_bytes_us=median(float(v[5]) for v in values))
