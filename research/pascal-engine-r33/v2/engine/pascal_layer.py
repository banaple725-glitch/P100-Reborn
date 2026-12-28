"""Bind a resident GGUF FFN or decoder span. The model and tensor layout are resolved once per load."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'backend'))
from pascal_adapter import load as load_model,DENSE,PLAIN
from p60_export import write_bank
from p60_model import allocate_context

def model_key(spec):
    desc=spec.encode()
    layout={k:[t['type'],t['ne'],t['layout']] for k,t in desc['tensors'].items()}
    identity=[desc[k] for k in ('architecture','hidden','activation','route','norm','precision')]
    identity.append([[l['attention'],l['weights']] for l in desc['layers']])
    identity.append(layout)
    if 'decoder' in spec.extensions:
        identity.append(spec.extensions['decoder'])
    return hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def execution_summary(lines):
    """Graph numbers are local to a program. Read the deployed groups, not the pre-merge plan."""
    from pascal_entry import compiled_dispatch
    programs=[]
    linked=[]
    owners=[]
    after_rows=0
    banks=[]
    grids=[]
    relay={}
    nodes=captured=0
    for line in lines:
        if line.startswith('node '):
            fields=line.split()
            if fields[1]=='0':programs.append(set())
            info=dict(x.split('=',1) for x in fields[2:] if '=' in x)
            nodes+=1
            if info['capture']=='1':
                captured+=1
                programs[-1].add(int(info['graph']))
        elif line.startswith('causal_grid '):
            grids.append({k:int(v) for k,v in (pair.split('=',1) for pair in line.split()[1:])})
        elif line.startswith('graph_link '):
            _,src,dst,*options=line.split()
            fields=dict(x.split('=',1) for x in options)
            if int(fields.get('owner',0)):owners.append(int(dst))
            if int(fields['captured']):linked.append([int(src),int(dst),int(fields['from']),int(fields['to'])])
        elif line.startswith('row_owner captured=1 '):after_rows+=1
        elif line.startswith('bank '):
            _,device,*rest=line.split()
            bank=dict(device=int(device))
            for pair in rest:
                k,v=pair.split('=',1)
                bank[k]=float(v) if k=='estimated_us' else int(v)
            banks.append(bank)
        elif line.startswith('relay_model '):
            _,policy,*rest=line.split()
            relay={'policy':policy}
            for pair in rest:
                k,v=pair.split('=',1)
                relay[k]=int(v)
    return dict(nodes=nodes,dispatch=compiled_dispatch(lines),causal_grids=grids,captured_nodes=captured,graph_groups=sum(len(x) for x in programs)-len(linked)-len(owners)-after_rows,owner_links=owners,after_rows=after_rows,
                same_stream_links=linked,
                groups_by_program=[len(x) for x in programs],banks=banks,relay=relay)

def main(binary_default=None,registry_default=None,spec=None,auto_plan=None):
    p=argparse.ArgumentParser(description='Run a GGUF expert layer on admitted Pascal devices')
    p.add_argument('-m','--model',type=Path,required=True)
    p.add_argument('--mapping',type=Path)
    p.add_argument('--auto',action='store_true',help='use the installed text adapter and topology planner')
    p.add_argument('--decoder-block',action='store_true',help='bind the complete text attention or GDN block from model metadata')
    p.add_argument('--text-gqa',action='store_true',help='run one complete qwen35moe text GQA decoder block on successive hidden rows')
    p.add_argument('--layer',type=int,required=True)
    p.add_argument('--last-layer',type=int,help='inclusive last layer of a resident consecutive decoder range')
    p.add_argument('--order',choices=['WarpF32','PackedRouted','NativeStep'],default='WarpF32')
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--cards',type=int)
    group.add_argument('--choose',type=int,help='choose this many active cards among the visible Pascal devices')
    group.add_argument('--choose-range',type=int,nargs=2,metavar=('MIN','MAX'),help='select an active card count in this inclusive range using memory and topology estimates')
    p.add_argument('--links',type=Path,help='directed CPU relay profile, keyed by PCI addresses. Use with --choose or --choose-range')
    group.add_argument('--devices',nargs='+',type=int,help='visible ordinals in execution order, first is the owner')
    p.add_argument('--join-history',action='store_true',help='advance four-tap GDN history and prepare Q/K, V and recurrent coefficients in a single FP32 node')
    p.add_argument('--stack-projections',action='store_true',help='load each block’s same-input projection rows into one FP16 matrix with distinct output views')
    p.add_argument('--profile-stages',action='store_true',help='measure owner gaps and corresponding worker panels on each stream during generation')
    p.add_argument('--search-front',action='store_true',help='jointly price eligible owner and worker sets before choosing a placement for each count')
    p.add_argument('--joint-front',action='store_true',help='include measured GDN/GQA projection budgets when choosing device count')
    p.add_argument('--front-times',type=Path,help='optional registry of measured panel throughput for planning only')
    p.add_argument('--spread-experts',action='store_true',help='distribute correlated expert weights at load time under the planned device capacities')
    p.add_argument('--price-front',action='store_true',help='choose the feasible row split from calibrated links, capacity and measured panel timings')
    p.add_argument('--merge-delta',action='store_true',help='consume split FP32 projections during GDN history update')
    p.add_argument('--post-front',action='store_true',help='publish the normalized FP32 input into the worker CPU page from RMSNorm')
    p.add_argument('--direct-front',action='store_true',help='write complete worker projections directly to mapped CPU return pages')
    p.add_argument('--map-front',action='store_true',help='use mapped CPU pages for the front projection exchange')
    p.add_argument('--front-cards',type=int,help='maximum cards for each row-sharded GDN/GQA input projection')
    p.add_argument('--rotary-cache',action='store_true',help='fuse the normalized key rotation with FP16 history append')
    p.add_argument('--bank-graph',action='store_true',help='bind local and CPU-relayed expert segments into a single graph after tuning')
    from pascal_entry import event_options,event_environment
    event_options(p,host_inputs=True)
    p.add_argument('--chain-owner',action='store_true',help='extend same-stream text graphs through the next local expert segment, keeping the route event')
    p.add_argument('--chain-graphs',action='store_true',help='join adjacent decoder blocks on one owner stream after first-position tuning, implies --join-graphs')
    p.add_argument('--join-graphs',action='store_true',help='capture attention with routing, and the expert reduction with the residual')
    returns=p.add_mutually_exclusive_group()
    returns.add_argument('--ranked',action='store_true')
    returns.add_argument('--ranked-view',action='store_true',help='read eight rank rows directly from a CPU relay after worker events')
    p.add_argument('--tune-front',action='store_true',help='choose exact row kernels for resident GQA and recurrent matrix shapes')
    p.add_argument('--publish-votes',action='store_true',help='publish shard winners and final ID into mapped CPU memory')
    p.add_argument('--device-input',action='store_true',help='keep input IDs on the owner and reuse the preceding device vote')
    p.add_argument('--share-packet',action='store_true',help='prepare the common half input for compatible shared FFN projections during decode')
    p.add_argument('--gate-scalar',action='store_true',help='include compatible FP32 shared scalar gates in the resident grid')
    p.add_argument('--gate-grid',choices=['grouped','interleaved'],help='share the gate grid between compatible resident banks')
    p.add_argument('--compact-vote',action='store_true',help='fuse greedy vocabulary projection with local voting')
    p.add_argument('--device-vote',action='store_true',help='tile the full vocabulary and read the pinned shard winners in the origin graph')
    p.add_argument('--balance-head',action='store_true',help='partition vocabulary by same-layout head timings, retaining the equal split on a cold start')
    p.add_argument('--tune-head',action='store_true',help='use the first actual normalized hidden state to tune each vocabulary shard')
    p.add_argument('--tune-experts',action='store_true',help='on a new active bank, bind the exact gate and down kernels')
    p.add_argument('--tune',action='store_true',help='select and persist an exact router projection on cache miss')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--registry',type=Path)
    p.add_argument('--cubin-dir',type=Path,help='directory with the compiled SM60 and SM61 router modules')
    p.add_argument('--binary',type=Path,default=None)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--rows',nargs='+',type=int)
    inputs.add_argument('--input-f32',type=Path,help='row-major FP32 activations, one decode vector per step. Writes output.f32')
    inputs.add_argument('--prompt-file',type=Path,help='UTF-8 text containing the model chat control tokens')
    inputs.add_argument('--prompt',help='raw text, including model-specific control tokens')
    p.add_argument('--max-tokens',type=int,default=64)
    p.add_argument('--context',type=int,help='allocated positions for a complete text request, within the model limit')
    a=p.parse_args()
    if a.auto and auto_plan is None:p.error('--auto requires the installed text command')
    a.decoder_block=a.decoder_block or a.text_gqa
    generate=a.prompt is not None or a.prompt_file is not None
    if generate and (not a.decoder_block or a.layer!=0 or a.last_layer is not None):
        p.error('a text request binds every decoder layer, starting at layer zero')
    if a.join_history and not a.decoder_block:p.error('--join-history requires a decoder')
    if a.stack_projections and not a.decoder_block:p.error('--stack-projections requires a decoder')
    if a.profile_stages and not (generate and a.chain_graphs and (a.front_cards or a.price_front)):
        p.error('--profile-stages needs text, panel placement and layer connections')
    if a.search_front:a.joint_front=True
    if a.joint_front and not (generate and a.price_front and a.stack_projections and a.choose_range):
        p.error('--joint-front requires stacked automatic row placement and a device count range')
    if a.front_times and not a.price_front:p.error('--front-times needs --price-front or text --auto')
    if a.price_front and a.front_cards is None:a.front_cards=2**31-1
    if a.merge_delta:
        if not generate:p.error('--merge-delta needs a text request')
        a.join_history=True
    if a.direct_front or a.post_front or a.merge_delta:a.map_front=True
    if a.map_front and not a.front_cards:p.error('--map-front needs --front-cards or --price-front')
    if a.front_cards is not None:
        if not generate or a.front_cards<2:p.error('--front-cards requires text and at least two cards')
        a.stack_projections=True
    if a.graph_wait:
        if a.profile_stages:p.error('worker timing begins after the input wait and requires explicit boundaries')
        a.graph_signal=True
    if a.graph_signal and not generate:p.error('--graph-signal requires full text')
    if a.bank_graph:
        if not generate or not a.ranked_view:p.error('--bank-graph requires ranked-view text generation')
        if a.graph_signal or a.chain_owner:p.error('worker signals and owner extensions are already covered by --bank-graph')
        a.chain_graphs=True
    if a.chain_owner:
        if not generate:p.error('--chain-owner requires text with first-position binding')
        a.chain_graphs=True
    if a.chain_graphs:a.join_graphs=True
    if a.join_graphs and not a.decoder_block:p.error('--join-graphs requires decoder-block or text')
    if a.tune_front and not a.decoder_block:p.error('--tune-front requires decoder-block or text')
    if a.device_vote and not generate:p.error('--device-vote requires text generation')
    if a.balance_head and not generate:p.error('--balance-head requires text generation')
    if a.tune_head and not generate:p.error('--tune-head requires a complete text request')
    if a.choose_range:
        lo,hi=a.choose_range
        if not 0<lo<=hi:p.error('--choose-range needs positive ordered limits')
        a.choose=lo
    if a.links and a.choose is None:p.error('--links needs automatic device selection')
    if a.choose is not None:a.cards=a.choose
    if a.devices:
        if min(a.devices)<0 or len(set(a.devices))!=len(a.devices):p.error('invalid visible device ordinals')
        a.cards=len(a.devices)
    if a.cards<=0 or (a.rows and (min(a.rows)<0 or max(a.rows)>0xffffffff)):p.error('invalid embedding row or card count')
    # For raw multi-position hidden inputs, bind exactly the requested
    # span instead of allocating just the first KV cell.
    def steps(h):
        return a.input_f32.stat().st_size//(4*h) if a.input_f32 else len(a.rows)
    if a.context is not None and (not generate or a.context<1):
        p.error('--context needs a positive capacity and a text request')
    s=spec or load_model(a.model,a.mapping,(a.context or 4096) if generate else 1,a.decoder_block,None if generate else steps)
    if a.context is not None and a.mapping:
        if a.context>s.max_context:p.error('--context exceeds the model limit')
        s.context=a.context
        allocate_context(s,a.context)
    if generate:a.last_layer=len(s.layers)-1
    if a.layer<0 or a.layer>=len(s.layers):p.error('layer outside the model')
    a.text_gdn=False
    if a.decoder_block:
        kind=s.layers[a.layer].attention
        if kind not in ('GDN',*DENSE) or 'decoder' not in s.extensions:p.error('unsupported full decoder block')
        if a.text_gqa and kind!='GQA':p.error('the selected block is not GQA')
        a.text_gqa=kind in DENSE
        a.text_gdn=kind=='GDN'
    if a.last_layer is not None:
        if not a.decoder_block or not a.layer<=a.last_layer<len(s.layers):p.error('invalid decoder range')
    span=a.last_layer is not None and a.last_layer>a.layer
    feeds=s.layers[a.layer:(a.last_layer if span else a.layer)+1]
    fixed_count=sum(not layer.routed for layer in feeds)
    fixed_only=fixed_count==len(feeds)
    if fixed_only and (a.cards!=1 or a.cubin_dir or a.tune or a.tune_experts or a.ranked or a.ranked_view or
                       a.gate_grid or a.links or a.bank_graph or a.order!='WarpF32'):
        p.error('resident dense layers use a single owner, WarpF32 and no router options')
    if a.chain_graphs and not span:p.error('--chain-graphs needs consecutive blocks')
    key=model_key(s)
    site_build='r31-flatbanks' if a.bank_graph else 'r31-calibrated' if a.front_cards or a.context else 'r31-signal' if a.graph_signal else 'r31-balance' if a.balance_head else 'r31-owner' if a.chain_owner else 'r30-range' if a.choose_range else 'r30-history' if a.join_history else 'r30-columns'
    exe=(a.binary or binary_default or root/'library'/site_build/'p60_component').resolve(strict=True)
    if a.input_f32:
        length=a.input_f32.stat().st_size
        if not length or length%(4*s.hidden):p.error('input length is not a nonempty matrix of FP32 hidden vectors')
        payload=['--input-f32',str(a.input_f32),str(a.out/'output.f32')]
    elif not generate:payload=list(map(str,a.rows))
    a.out.mkdir(exist_ok=False,parents=True)
    table=a.out/'layer.map'
    write_bank(s,a.layer,a.model.stat().st_size,table,a.order if s.layers[a.layer].routed else 'WarpF32')
    if generate:
        from pascal_text import prepare,finish
        payload,prompt_tokens,stops,vocab=prepare(a,exe,s,table)
    from pascal_entry import SelectionFile
    cache=a.registry or registry_default or (root/'registry/r30')
    cache.mkdir(parents=True,exist_ok=True)
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    path=cache/(key+'-'+binary+('-view' if a.ranked_view else '')+'.tsv')
    selection_file=SelectionFile(path)
    env=os.environ.copy()
    env.pop('P60_TEXT_GQA',None)
    env.pop('P60_TEXT_GDN',None)
    env.pop('P60_BLOCK_LIST',None)
    env.pop('P60_CUBIN_DIR',None)
    env.pop('P60_CUBIN_SHA256',None)
    if a.cubin_dir:
        folder=a.cubin_dir.resolve(strict=True)
        images={sm:hashlib.sha256((folder/f'p60_router_sm{sm}.cubin').read_bytes()).hexdigest() for sm in (60,61)}
        env['P60_CUBIN_DIR']=str(folder)
        env['P60_CUBIN_SHA256']=hashlib.sha256(json.dumps(images,sort_keys=True).encode()).hexdigest()
    if a.text_gdn:
        from pascal_gdn import bind_text_gdn
        env['P60_TEXT_GDN']=bind_text_gdn(s,a.layer,a.model.stat().st_size,table)
    if a.text_gqa:
        from pascal_gqa import bind_text_attention
        env['P60_TEXT_GQA']=bind_text_attention(s,a.layer,a.model.stat().st_size,table)
    if span:
        from pascal_gdn import bind_text_gdn
        from pascal_gqa import bind_text_attention
        chain=[]
        for j in range(a.layer+1,a.last_layer+1):
            kind=s.layers[j].attention
            if kind not in ('GDN',*DENSE):raise ValueError('unsupported attention on layer '+str(j))
            entry=table.with_name(table.name+'.'+str(j))
            write_bank(s,j,a.model.stat().st_size,entry,a.order if s.layers[j].routed else 'WarpF32')
            bind=bind_text_gdn if kind=='GDN' else bind_text_attention
            chain.append(f"{j} {kind} {bind(s,j,a.model.stat().st_size,entry)}")
        env['P60_BLOCK_LIST']='\n'.join(chain)
    for var in ('P60_JOIN_GRAPHS','P60_RANKED_VIEW','P60_RANKED_COPY','P60_TUNE_ROUTER','P60_REGISTRY','P60_TUNE_EXPERTS','P60_ORDINALS','P60_AUTO_CARDS','P60_CARD_MAX','P60_RELAY_PROFILE'):env.pop(var,None)
    if a.choose is not None:env['P60_AUTO_CARDS']='1'
    if a.choose_range:env['P60_CARD_MAX']=str(hi)
    from pascal_entry import relay_environment,calibration_summary
    relay_environment(a,env,a.choose is not None and (hi if a.choose_range else a.choose)>1)
    env.pop('P60_JOIN_HISTORY',None)
    if a.join_history:
        gdn_count=sum(s.layers[j].attention=='GDN' for j in range(a.layer,(a.last_layer if span else a.layer)+1))
        if not gdn_count:p.error('--join-history needs a GDN layer')
        env['P60_JOIN_HISTORY']='1'
    env.pop('P60_STACK_PROJECTIONS',None)
    if a.stack_projections:env['P60_STACK_PROJECTIONS']='1'
    env.pop('P60_CHAIN_OWNER',None)
    for k in ('P60_CHAIN_OWNER','P60_GRAPH_SIGNAL','P60_BALANCE_HEAD','P60_FRONT_CARDS','P60_MAP_FRONT','P60_PRICE_FRONT','P60_POST_FRONT','P60_MERGE_DELTA','P60_DIRECT_FRONT'):env.pop(k,None)
    env.pop('P60_DECODER_TRACE',None)
    if a.profile_stages:env['P60_DECODER_TRACE']=str(a.out.resolve())
    env.pop('P60_SEARCH_FRONT',None)
    if a.search_front:env['P60_SEARCH_FRONT']='1'
    env.pop('P60_JOINT_FRONT',None)
    if a.joint_front:env['P60_JOINT_FRONT']='1'
    env.pop('P60_PANEL_TIMES',None)
    if a.front_times:env['P60_PANEL_TIMES']=str(a.front_times.resolve(strict=True))
    env.pop('P60_SPREAD_EXPERTS',None)
    if a.spread_experts:env['P60_SPREAD_EXPERTS']='1'
    if a.price_front:env['P60_PRICE_FRONT']='1'
    if a.map_front:env['P60_MAP_FRONT']='1'
    if a.merge_delta:env['P60_MERGE_DELTA']='1'
    if a.post_front:env['P60_POST_FRONT']='1'
    if a.direct_front:env['P60_DIRECT_FRONT']='1'
    if a.front_cards:env['P60_FRONT_CARDS']=str(a.front_cards)
    env.pop('P60_ROTARY_CACHE',None)
    if a.rotary_cache:env['P60_ROTARY_CACHE']='1'
    env.pop('P60_BANK_GRAPH',None)
    if a.bank_graph:env['P60_BANK_GRAPH']='1'
    event_environment(a,env)
    if a.chain_owner:env['P60_CHAIN_OWNER']='1'
    env.pop('P60_CHAIN_GRAPHS',None)
    if a.chain_graphs:env['P60_CHAIN_GRAPHS']='1'
    if a.join_graphs:env['P60_JOIN_GRAPHS']='1'
    if a.ranked:env['P60_RANKED_COPY']='1'
    if a.ranked_view:env['P60_RANKED_VIEW']='1'
    env.pop('P60_TUNE_FRONT',None)
    if a.tune_front:env['P60_TUNE_FRONT']='1'
    env.pop('P60_DEVICE_INPUT',None)
    if a.device_input:
        if not a.device_vote or a.publish_votes:p.error('--device-input needs a device-resident winner')
        env['P60_DEVICE_INPUT']='1'
    env.pop('P60_DEVICE_VOTE',None)
    if a.device_vote:env['P60_DEVICE_VOTE']='1'
    env.pop('P60_COMPACT_VOTE',None)
    env.pop('P60_SHARE_PACKET',None)
    if a.share_packet:
        if not a.gate_grid:p.error('--share-packet requires a gate grid')
        env['P60_SHARE_PACKET']='1'
    env.pop('P60_GATE_SCALAR',None)
    if a.gate_scalar:
        if not a.gate_grid:p.error('--gate-scalar requires a gate grid')
        env['P60_GATE_SCALAR']='1'
    env.pop('P60_GATE_GRID',None)
    if a.gate_grid:env['P60_GATE_GRID']='2' if a.gate_grid=='interleaved' else '1'
    if a.compact_vote:
        if not a.device_vote:p.error('--compact-vote requires --device-vote')
        if a.tune_head:p.error('--compact-vote replaces the standalone head')
        env['P60_COMPACT_VOTE']='1'
    env.pop('P60_PUBLISH_VOTES',None)
    if a.publish_votes:
        if not a.device_vote:p.error('--publish-votes requires --device-vote')
        env['P60_PUBLISH_VOTES']='1'
    env.pop('P60_BALANCE_HEAD',None)
    if a.balance_head:env['P60_BALANCE_HEAD']='1'
    env.pop('P60_TUNE_HEAD',None)
    if a.tune_head:env['P60_TUNE_HEAD']='1'
    if a.tune:env['P60_TUNE_ROUTER']='1'
    if a.tune_experts:env['P60_TUNE_EXPERTS']='1'
    if a.devices:env['P60_ORDINALS']=','.join(map(str,a.devices))
    env['P60_REGISTRY']=str(path)
    data=dict(model_key=key,architecture=s.architecture,layer=a.layer,order=a.order,devices=a.cards,
              mapped_rank_rows=a.ranked or a.ranked_view,topology_order=a.devices or list(range(a.cards)),binary_sha256=binary,registry=path.name,precision=s.precision,
              binding='one MoE layer',transport='explicit CPU',weights='native GGUF',batch=1)
    # The source manifest also describes GGML operations not used by this
    # standalone binding. Keep its field for old readers and tag our order.
    data['source_precision']=s.precision
    data['execution']=dict(
        routed='WarpF32' if a.order=='WarpF32' else 'PackedRouted',
        router_and_shared='NativeStep' if a.order=='NativeStep' else 'WarpF32',
        transfer='ranked-view' if a.ranked_view else 'ranked' if a.ranked and a.cards>1 and s.hidden%32==0 else 'individual')
    if fixed_only:
        data.update(binding='one dense FFN',transport='local',execution={'projections':'WarpF32',
                    'feed':s.layers[a.layer].feed,'activation':s.activation})
    if a.decoder_block:
        data['execution']['feeds']=['routed' if l.routed else l.feed for l in feeds]
        data['execution'].update(attention='WarpF32',projection='WarpF32',joined_graphs=a.join_graphs)
        data.update(decoder_order=s.extensions['decoder']['order'])
    if generate:data['execution'].update(head='WarpF32',vocabulary_selection='greedy_lower_id')
    if a.cubin_dir:data['cubin_sha256']=images
    if a.input_f32:
        data.update(input='hidden_f32',rows=length//(4*s.hidden),output='output.f32',hidden=s.hidden)
    elif generate:data.update(input='text',prompt_tokens=prompt_tokens,rows=prompt_tokens,output='output.txt')
    else:data.update(input='embedding',rows=len(a.rows))
    if a.text_gqa:
        if data['rows']>s.context:raise ValueError('text sequence exceeds KV allocation')
        data.update(binding='one complete '+s.layers[a.layer].attention+' decoder block',context=s.context,positions=data['rows'],
                    attention=env['P60_TEXT_GQA'],kv_type='f16',attention_reduction='WarpF32')
    if a.text_gdn:
        if data['rows']>s.context:raise ValueError('text sequence exceeds GDN context')
        data.update(binding='one complete GDN decoder block',context=s.context,positions=data['rows'],
                    gdn=env['P60_TEXT_GDN'],history_type='f32',state_type='f32',projection_reduction='WarpF32')
    if span:
        data.update(binding='resident decoder range',last_layer=a.last_layer,
                    blocks=[s.layers[j].attention for j in range(a.layer,a.last_layer+1)],
                    residual='local device event and aliased FP32 buffer',first_layer_route_diagnostics=s.layers[a.layer].routed)
        if 'GDN' in data['blocks']:data.update(state_type='f32',history_type='f32')
        if any(k in DENSE for k in data['blocks']):data.update(kv_type='f16')
    print('PASCAL_LAYER',s.architecture,a.layer,key,flush=True)
    from pascal_entry import placement_environment
    if generate:
        placement_environment(a,env,cache,s,binary,[a.choose_range,a.choose,vocab,prompt_tokens,a.max_tokens,a.order])
    subprocess.run([str(exe),str(a.model),str(table),str(a.out/'layer.plan'),str(a.cards),*payload],env=env,check=True)
    if generate:
        finish(a,exe,data,stops,vocab)
        dense=[l for l in s.layers if l.attention in DENSE]
        delta=[l.state for l in s.layers if l.attention=='GDN']
        data['state_memory']=dict(capacity=s.context,evaluated=data['positions'],
            kv_layers=len(dense),kv_bytes=sum(l.state['bytes'] for l in dense),
            recurrent_layers=len(delta),
            recurrent_bytes=sum(4*(3*(d['inner_size']+2*d['group_count']*d['state_size'])+
                                   d['inner_size']*d['state_size']) for d in delta))
    plan=(a.out/'layer.plan').read_text().splitlines()
    if generate:
        record=next((line for line in plan if line.startswith('native_text ')),None)
        if record:
            r=dict(x.split('=',1) for x in record.split()[1:])
            steps,ms=int(r['steps']),float(r['duration_ms'])
            data['first_ms']=float(r['first_ms'])
            data['greedy_window']=dict(steps=steps,duration_ms=ms,tok_s=1000*steps/ms if ms else 0.)
    data['v2']=execution_summary(plan)
    if fixed_count:
        records=[{k:int(v) for k,v in (x.split('=') for x in line.split()[1:])}
                 for line in plan if line.startswith('fixed_ffn ')]
        if len(records)!=fixed_count:raise ValueError('missing fixed FFN executable binding')
        data['execution']['fixed_ffn']=records
        if len(feeds)==1:data['execution'].update(records[0])
    data['gate_scalar']=a.gate_scalar
    data['share_packet_requested']=a.share_packet
    data['gate_grid_nodes']=sum(x.startswith('gate_grid ') for x in plan)
    if a.profile_stages:
        data['instrumented']=True
        data['stage_profile']=[dict(kv.split('=',1) for kv in x.split()[1:]) for x in plan if x.startswith('stage_time ')]
        data['stage_samples']=next(dict(kv.split('=',1) for kv in x.split()[1:]) for x in plan if x.startswith('stage_profile '))
    if generate:
        vote=next((dict(k.split('=',1) for k in x.split()[1:]) for x in plan if x.startswith('vocabulary_vote ')),None)
        if a.device_vote and (not vote or vote['mode']!='owner'):raise ValueError('binary does not implement --device-vote')
        if vote:data['execution']['final_vote']=vote
        if a.device_input:
            cursor=next(dict(f.split('=',1) for f in x.split()[1:]) for x in plan if x.startswith('input_cursor '))
            data['execution']['input_cursor']={k:float(v) if k=='first_ms' else int(v) for k,v in cursor.items()}
        if a.balance_head:
            costs=next((x for x in plan if x.startswith('head_cost ')),None)
            if not costs:raise ValueError('binary lacks head planning feedback')
            data['execution']['head_cost']={k:float(v) if k.endswith('_us') else int(v)
                for k,v in (x.split('=',1) for x in costs.split()[1:])}
            data['execution']['head_rows']=[int(x.split('count=')[1]) for x in plan if x.startswith('vocab device=')]
    if a.join_history:
        joined=sum(r.startswith('tensor ') and r.split()[2]=='gdn.history.front' for r in plan)
        if joined!=gdn_count:raise ValueError('binary lacks requested fused GDN input')
        data['execution']['joined_history']=joined
    if a.stack_projections:
        stacks=sum(r.startswith('tensor ') and r.split()[2].startswith('projection.stack.') for r in plan)
        if stacks!=(a.last_layer-a.layer+1 if span else 1):raise ValueError('binary lacks requested projection stack')
        data['execution']['stacked_projections']=stacks
    if a.chain_graphs:
        links=[r for r in plan if r.startswith('graph_link ')]
        if len(links)!=a.last_layer-a.layer:raise ValueError('binary lacks the requested cross-block plan')
        data['execution']['chain_graphs']=len(data['v2']['same_stream_links'])
        if a.chain_owner:
            if not all(' owner=' in r for r in links):raise ValueError('binary lacks owner graph links')
            data['execution']['owner_graphs']=len(data['v2']['owner_links'])+data['v2']['after_rows']
            data['execution']['row_owner_graphs']=data['v2']['after_rows']
    if a.spread_experts:
        layouts=[dict(s.split('=',1) for s in line.split()[1:]) for line in plan if line.startswith('expert_layout ')]
        if not layouts:raise ValueError('missing expert layout records')
        data['execution']['expert_layout']=dict(layers=len(layouts),changed=sum(int(x['placed'])>0 for x in layouts),
                 initial=sum(float(x['initial']) for x in layouts),assigned=sum(float(x['assigned']) for x in layouts))
    if a.front_cards:
        splits=[dict(x.split('=',1) for x in line.split()[1:]) for line in plan if line.startswith('row_split ')]
        data['execution']['row_splits']=len(splits)
        data['execution']['front_choice']=[dict(rows=int(s['rows']),owner_rows=int(s['owner_rows']),
            samples=int(s.get('samples',0)),reused=int(s.get('reused',0)),mapped=int(s.get('mapped',0)),auto=int(s.get('auto',0)),
            predicted_us=float(s.get('predicted_us',0)),serial_us=float(s.get('serial_us',0)),
            worker_rows=[int(x) for x in s.get('worker_rows','').split(',') if x])
            for s in (dict((s['rows'],s) for s in splits)).values()]
        data['execution']['front_counts']=[int(s['count']) for s in splits]
        data['execution']['front_merged_layers']=sum(int(s.get('merged_delta',0)) for s in splits)
        data['execution']['front_posted_layers']=sum(int(s.get('post',0)) for s in splits)
        data['execution']['front_direct_parts']=sum(int(s.get('direct',0))*(int(s['count'])-1) for s in splits)
        data['execution']['front_reply_bytes']=sum(int(s['reply_bytes']) for s in splits)
    if a.bank_graph:
        groups=[dict(item.split('=',1) for item in line.split()[1:]) for line in plan if line.startswith('bank_graph ')]
        data['execution']['bank_graph']=dict(blocks=len(groups),**{k:sum(int(q[k]) for q in groups) for k in ('branches','nodes','launches')})
    if a.graph_signal:
        signals=[dict(item.split('=',1) for item in line.split()[1:]) for line in plan if line.startswith('worker_signals ')]
        if len(signals)!=a.last_layer-a.layer+1:raise ValueError('binary lacks worker event binding information')
        data['execution']['worker_signals']={k:sum(int(row[k]) for row in signals) for k in ['captured','total']}
    if a.graph_wait:
        def edges(prefix,fields):
            events=[dict(item.split('=',1) for item in line.split()[1:]) for line in plan if line.startswith(prefix+' ')]
            return {key:sum(int(row[key]) for row in events) for key in fields}
        data['execution']['external_waits']={
            'experts':edges('expert_waits',['captured','total']),
            'projections':edges('panel_waits',['captured','total','owner'])}
    relay=data['v2']['relay']
    if relay:
        data['mapped_rank_rows']=relay['policy']=='shared_ranks'
        data['execution']['transfer']='ranked-view' if relay['mapped'] else 'ranked' if data['mapped_rank_rows'] else 'individual'
    if span:
        sequence=plan
        blocks=[line.split()[1:4] for line in sequence if line.startswith('block ')]
        for line in sequence:
            if line.startswith('decoder_streams '):
                data.update(decoder_streams=int(line.split()[1]),residual='same CUDA stream and aliased FP32 buffer')
                break
        expected=[[str(i),'mixer='+s.layers[i].attention,'steps='+str(data['rows'])] for i in range(a.layer,a.last_layer+1)]
        if blocks!=expected:raise ValueError('executable did not return the requested layer range')
    if a.text_gdn and ' gdn.gated ' not in '\n'.join(plan):
        raise ValueError('binary lacks the recurrent text execution plan')
    if a.text_gqa:
        gate=s.extensions['decoder']['blocks'][a.layer]['operation']!=PLAIN
        target=' gqa.gated ' if gate else ' query_projection '
        if target not in '\n'.join(plan):raise ValueError('binary lacks the text attention execution plan')
    if a.choose is not None:
        ids=[int(x.split()[1]) for x in plan if x.startswith('device ')]
        solver=[x for x in plan if x.startswith('topology ')]
        if a.choose_range:
            records=[]
            for line in plan:
                if not line.startswith('bank_budget '):continue
                fields=dict(item.split('=',1) for item in line.split()[1:])
                records.append({k:float(v) if k.endswith('_us') else int(v) for k,v in fields.items()})
            if not lo<=len(ids)<=hi or [r['count'] for r in records if r['selected']]!=[len(ids)]:
                raise ValueError('binary does not implement card-count selection')
            timing=next((dict(pair.split('=',1) for pair in line.split()[1:]) for line in plan if line.startswith('front_search ')),None)
            if timing:
                data['execution']['front_search']={k:float(v) if k.endswith('_ms') else int(v) for k,v in timing.items()}
            if a.search_front:
                priced=sum(r.get('front_evaluated',0) for r in records)
                if not priced:raise ValueError('binary lacks full projection placement pricing')
                data['execution']['front_placements']=priced
            data.update(devices=len(ids),requested_range=a.choose_range,budget_estimates=records)
        elif len(ids)!=a.cards:raise ValueError('selected card count')
        if not solver:raise ValueError('binary lacks topology planner output')
        data.update(topology_order=ids,selection='auto',planner=solver[0])
        if a.links:data['relay_sha256']=hashlib.sha256(a.links.read_bytes()).hexdigest()
    if a.input_f32 and (a.out/'output.f32').stat().st_size!=length:raise ValueError('output width or step count')
    selection_file.record(data,a.out/'record.tsv')
    calibration_summary(data,env)
    if auto_plan:data['auto_plan']=auto_plan
    (a.out/'binding.json').write_text(json.dumps(data,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':main()
