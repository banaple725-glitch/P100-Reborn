"""Bind a directory-backed V2 decoder and one native single-sequence request."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
from pascal_entry import SelectionFile,relay_environment,calibration_summary,compiled_dispatch,event_options,event_environment
from pascal_safetensors import write_table
from pascal_harmony import Harmony
from pascal_text import token_request,finish

def generate(exe,spec,automatic):
    started=time.perf_counter()
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('-m','--model',type=Path,required=True)
    p.add_argument('--mapping',type=Path)
    p.add_argument('--context',type=int,default=4096)
    p.add_argument('--max-tokens',type=int,default=256)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--registry',type=Path)
    p.add_argument('--links',type=Path)
    p.add_argument('--auto',action='store_true')
    p.add_argument('--order',choices=['WarpF32'],default='WarpF32')
    event_options(p,device=True)
    p.add_argument('--wide-loads',action='store_true',help='use uint4 K and V loads on eligible paired full-history panels')
    p.add_argument('--vector-context',action=argparse.BooleanOptionalAction,default=None,help='group four FP32 query rows and probability rows in vector shared reads')
    p.add_argument('--home-first',action='store_true',help='start routed batches with the half containing local token rows')
    p.add_argument('--tile-directory',action='store_true',help='issue only live 32-row expert tiles from a shared on-device directory')
    p.add_argument('--vector-panel',action='store_true',help='use vector FP32 shared tiles on aligned panel projections')
    p.add_argument('--panel-ahead',action='store_true',help='pipeline FP16 matrix and FP32 input slices in registers')
    p.add_argument('--full-owners',action=argparse.BooleanOptionalAction,default=None,help='use FP16 all-owner KV exchange on complete prompt panels')
    p.add_argument('--window-owners',action=argparse.BooleanOptionalAction,default=None,help='run sliding layers on the token owners and relay only FP16 KV boundaries')
    p.add_argument('--compact-kv-tile',action='store_true',help='16 KiB query and K/V shared staging, use registers for attention probabilities')
    p.add_argument('--stream-mixers',action='store_true',help='overlap causal and rolling attention input, projection and return')
    for flag in ('tune','tune-experts','tune-head','device-vote','chain-graphs','no-graph','direct-returns','map-front','paired-gate','tree-sinks','stage-time','warp-rank','publish-rms','return-quads','merge-down','post-attention','row-relay','prefix-quads','prefill-copy','prefill-async','rank-stride','token-stripes','retain-stripe','fold-rms','keep-input','duplex-returns','slice-input','stream-experts','reuse-kv-tile','overlap-prefix','merge-lanes','warp-prefix','register-prefix','gate-epilogue','kv-ahead','local-pairs'):
        p.add_argument('--'+flag,action='store_true')
    p.add_argument('--prefill-block',type=int,choices=range(0,4097,32),metavar='ROWS',default=None,help='known positions per panel, 0 or a multiple of 32 up to 4096')
    p.add_argument('--gather',type=int,choices=(0,2,4,6,8,10),default=0,help='minimum receiver team for ordered FP32 prefill DMA reduction')
    p.add_argument('--history-parts',type=int,choices=(0,16,32,64,96,128,192,224,256,336,448),default=None,help='parallel partitions of full attention, 0 uses the capacity rule')
    p.add_argument('--history-update',choices=('step','difference','tile','subgroup'),default=None)
    p.add_argument('--history-rows',type=int,choices=(1,2,4),default=None)
    p.add_argument('--compact-vote',action='store_true',help='fuse greedy vocabulary projection with local voting')
    p.add_argument('--gqa-cohort',type=int,choices=(0,1,2,4,8),default=None)
    p.add_argument('--window-cohort',type=int,choices=(0,1,2,4),default=None)
    p.add_argument('--window-parts',type=int,choices=(1,2,4,8,16,32),default=None)
    devices=p.add_mutually_exclusive_group()
    devices.add_argument('--devices',type=int,nargs='+')
    devices.add_argument('--cards',type=int)
    devices.add_argument('--choose',type=int)
    devices.add_argument('--choose-range',type=int,nargs=2)
    p.add_argument('--expert-layout',choices=('channels','experts'),default='channels')
    p.add_argument('--attention-cards',type=int,choices=(1,2,4,8),default=None)
    prompt=p.add_mutually_exclusive_group(required=True)
    prompt.add_argument('--prompt')
    prompt.add_argument('--prompt-file',type=Path)
    prompt.add_argument('--messages',type=Path,help='JSON array of chat messages or object with messages and tools')
    p.add_argument('--raw-harmony',action='store_true',help='input already has the full Harmony template')
    p.add_argument('--reasoning',choices=['low','medium','high'],default='medium')
    p.add_argument('--date',help='date supplied to chat template, YYYY-MM-DD')
    a=p.parse_args()
    if a.device_graph and (a.no_graph or a.graph_wait or a.graph_signal):p.error('device graph owns cross-device dependencies')
    if a.compact_kv_tile:a.reuse_kv_tile=True
    if a.stream_mixers:a.overlap_prefix=True
    if a.local_pairs:a.gate_epilogue=True
    if sum((a.kv_ahead,a.warp_prefix,a.register_prefix,a.overlap_prefix))>1:p.error('choose one prefill attention variant')
    if a.reuse_kv_tile and (a.kv_ahead or a.warp_prefix or a.register_prefix):p.error('choose one K/V tile layout')
    if a.prefill_async:a.prefill_copy=True
    if a.stream_experts:a.slice_input=True
    if a.slice_input or a.overlap_prefix:a.duplex_returns=True
    if a.duplex_returns:a.keep_input=True
    if a.keep_input:a.retain_stripe=True
    if a.retain_stripe:a.token_stripes=True
    if int(a.row_relay)+int(a.prefill_copy)+int(bool(a.gather))+int(a.token_stripes)>1:p.error('choose one prefill return policy')
    if a.context!=spec.context:raise ValueError('context binding')
    a.out.mkdir(exist_ok=False,parents=True)
    n=spec.extensions['vocab_size']
    tok=a._bpe=Harmony(a.model,n)
    tools=None
    if a.messages:
        if a.raw_harmony:p.error('--messages already supplies structured input')
        chat=json.loads(a.messages.read_bytes())
        if isinstance(chat,dict):tools=chat.get('tools');chat=chat['messages']
    else:
        text=a.prompt_file.read_text(encoding='utf8') if a.prompt_file else a.prompt
        chat=[dict(role='user',content=text)]
    if not a.raw_harmony:
        for m in chat:
            if any(label in (m.get('content') or '') for label in tok.specials):
                raise ValueError('reserved control token in ordinary message')
        content=tok.render(chat,a.reasoning,a.date,tools)
    else:content=text.encode('utf8')
    ids=tok.encode(content)
    _,count,stops,n=token_request(a,spec,n,tok.stops,ids)
    if a.attention_cards is None:a.attention_cards=0 if a.auto else 1
    auto_width=a.prefill_block is None
    if a.prefill_block is None:a.prefill_block=(1024 if count>4096 else 512) if a.auto and count>=64 else 0
    if a.vector_panel and a.panel_ahead:p.error("choose one panel projection")
    if a.wide_loads:
        if a.vector_context is False:p.error('--wide-loads requires a vector context')
        a.vector_context=True
    if a.vector_context:
        if a.compact_kv_tile:p.error('choose one KV workspace layout')
        a.reuse_kv_tile=True
    if a.full_owners and a.window_owners is False:p.error('full-owners includes window ownership')
    auto_return=a.auto and bool(a.prefill_block) and count>=4096 and not (a.row_relay or a.gather or a.prefill_copy or a.token_stripes)
    if a.vector_context is None:
        a.vector_context=auto_width and auto_return and not (a.warp_prefix or a.register_prefix or
                a.kv_ahead or a.compact_kv_tile or a.reuse_kv_tile)
    if auto_return:a.prefill_copy=True
    if a.token_stripes and not a.prefill_block:p.error('--token-stripes needs a prefill block')
    history_auto=a.auto and all(x is None for x in (a.history_rows,a.history_parts,a.history_update,a.gqa_cohort))
    window_auto=a.window_cohort is None
    a.history_rows=a.history_rows or 1
    a.history_parts=a.history_parts or 0
    a.history_update=a.history_update or 'step'
    if a.gqa_cohort is None:a.gqa_cohort=(2 if count>=1024 else 1) if a.auto else 0
    if a.window_cohort is None:a.window_cohort=min(4,a.gqa_cohort)
    if a.gqa_cohort==8 and a.history_update!='subgroup':p.error('eight queries require subgroup attention')
    if a.window_parts is None:a.window_parts=(8 if a.window_cohort>1 else 4) if a.auto else 1
    if a.auto and a.context>4096:a.tree_sinks=True
    if a.merge_lanes:
        if a.history_parts and a.history_parts not in (64,128,224,256):
            p.error('--merge-lanes supports full-history splits of 64, 128, 224 and 256')
        if not a.history_parts and a.context<16129 and not (history_auto and count>=32768):
            p.error('--merge-lanes needs a supported split count')
        a.tree_sinks=True
    if a.history_update=='subgroup' and (a.gqa_cohort not in (2,4,8) or a.history_rows!=2):
        p.error('subgroup history requires two, four or eight queries and two rows')
    if a.history_update in ('difference','tile') and (a.gqa_cohort!=2 or a.history_rows not in (2,4)):
        p.error('specialized history accumulation requires two GQA queries and two or four rows')
    if a.history_rows>1 and (a.gqa_cohort,a.history_rows) not in ((1,4),(2,2),(2,4),(4,2),(8,2)):
        p.error('unsupported combination of GQA cohort and history rows')
    table=a.out/'weights.table' 
    write_table(spec,table)
    exe=exe.resolve(strict=True)
    identity=hashlib.sha256(exe.read_bytes()).hexdigest()
    cache=a.registry or (Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'pascal_moe')
    cache.mkdir(parents=True,exist_ok=True)
    stamp=hashlib.sha256(json.dumps([spec.architecture,spec.hidden,spec.route.experts,
        spec.context,a.expert_layout,a.attention_cards,a.paired_gate,identity]).encode()).hexdigest()[:24]
    reg=cache/('tensor-'+stamp+'.tsv')
    selection_file=SelectionFile(reg)
    env=os.environ.copy()
    env.pop('P60_COMPACT_VOTE',None)
    if a.compact_vote:
        if a.tune_head:p.error('--compact-vote replaces the standalone head')
        env['P60_COMPACT_VOTE']='1'
    event_environment(a,env)
    for option in ('gather','gqa_cohort','window_cohort','window_parts','prefill_block','history_rows','history_parts'):
        env['P60_TENSOR_'+option.upper()]=str(getattr(a,option))
    for option in ('direct_returns','map_front','paired_gate','tree_sinks','stage_time','warp_rank','publish_rms','return_quads','merge_down','post_attention','row_relay','prefix_quads','prefill_copy','prefill_async','rank_stride','token_stripes','retain_stripe','fold_rms','keep_input','duplex_returns','slice_input','stream_experts','stream_mixers','panel_ahead','vector_panel','tile_directory','home_first','wide_loads','vector_context','compact_kv_tile','reuse_kv_tile','overlap_prefix','merge_lanes','warp_prefix','register_prefix','gate_epilogue','kv_ahead','local_pairs'):
        env['P60_TENSOR_'+option.upper()]=str(int(getattr(a,option)))
    env['P60_TENSOR_FULL_OWNERS']=str(-1 if a.full_owners is None and a.window_owners is not False and auto_return else int(bool(a.full_owners)))
    env['P60_TENSOR_WINDOW_OWNERS']=str(-1 if a.window_owners is None and auto_return else int(bool(a.window_owners)))
    env['P60_TENSOR_FOLD_AUTO']=str(int(auto_return))
    env['P60_TENSOR_AUTO_PANEL']=str(int(auto_width and auto_return and not
        (a.warp_prefix or a.kv_ahead or a.register_prefix or (a.reuse_kv_tile and not a.vector_context))))
    env['P60_TENSOR_HISTORY_AUTO']=str(int(history_auto))
    if window_auto:env['P60_TENSOR_WINDOW_COHORT']='-1'
    env['P60_TENSOR_HISTORY_UPDATE']=str(('step','difference','tile','subgroup').index(a.history_update))
    env['P60_TENSOR_SELECT_LIMITED']=str(int(not a.tune))
    env['P60_TENSOR_TUNE_EXPERTS']=str(int(a.tune_experts))
    env['P60_TENSOR_TUNE_HEAD']=str(int(a.tune_head))
    env['P60_TEXT_CODEC']='harmony-bpe' 
    os.environ['P60_TEXT_CODEC']='harmony-bpe'
    fixed=a.devices if a.cards is None else list(range(a.cards))
    if fixed is not None and (not fixed or min(fixed)<0 or len(set(fixed))!=len(fixed)):p.error('invalid GPU list')
    lo,hi=a.choose_range or ((a.choose,a.choose) if a.choose is not None else (1,16))
    if fixed:lo=hi=len(fixed)
    if not 0<lo<=hi:p.error('invalid GPU count')
    relay_environment(a,env,fixed is None)
    from pascal_entry import placement_environment
    placement_environment(a,env,cache,spec,identity,[lo,hi,a.attention_cards,a.expert_layout,n,count,a.max_tokens])
    run=[str(exe),str(a.model),str(a.out),str(reg),stamp,str(lo),str(hi),a.expert_layout,
         str(a.attention_cards),str(int(not a.no_graph)),str(int(a.tune or a.tune_experts or a.tune_head)),str(int(a.chain_graphs))]
    if fixed:run.extend(map(str,fixed))
    prep=(time.perf_counter()-started)*1000
    print('PASCAL_BIND',spec.architecture,count,a.context,a.max_tokens,a.expert_layout,a.attention_cards,flush=True)
    subprocess.run(run,env=env,check=True)
    data=json.loads((a.out/'metrics.json').read_bytes())
    data['v2']['dispatch']=compiled_dispatch((a.out/'layer.plan').read_text().splitlines())
    plan=(a.out/'layer.plan').read_text().splitlines()
    fold=next(l for l in plan if l.startswith('prefill_fold '))
    trial={k:int(v) for k,v in (x.split('=') for x in fold.split()[1:])}
    chosen=next(l for l in plan if l.startswith('prefix_strategy '))
    policy={k:int(v) for k,v in (x.split('=') for x in chosen.split()[1:])}
    data['prefix_strategy']=policy
    a.prefill_block=policy['rows']
    a.window_owners=bool(policy['window_owners'] and policy['window_layers'])
    a.full_owners=bool(policy['full_layers'])
    a.vector_context=bool(policy['vector_kv'])
    a.wide_loads='bundled_kv enabled=1' in plan
    independent=next(l for l in plan if l.startswith('independent_feed '))
    data['home_first_calls']=int(independent.split('pairs=')[1])
    a.home_first=bool(data['home_first_calls'])
    data['listed_groups']=int(next(l for l in plan if l.startswith('listed_feed ')).split('groups=')[1])
    a.tile_directory=bool(data['listed_groups'])
    a.stream_mixers=bool(policy['mixers'])
    a.slice_input=bool(policy['slices'])
    a.stream_experts=bool(policy['experts'])
    a.reuse_kv_tile=bool(policy['reuse'])
    a.compact_kv_tile=bool(policy['compact'])
    a.overlap_prefix=bool(policy['early'])
    a.token_stripes=bool(trial['local'])
    a.retain_stripe=bool(trial['retain'])
    a.keep_input=bool(trial['keep'])
    a.duplex_returns=bool(trial['duplex'])
    a.gather=trial['team']
    a.prefill_copy=bool(trial['upload'])
    effective=next(l for l in plan if l.startswith('history_parts '))
    history={k:int(v) for k,v in (x.split('=') for x in effective.split()[1:])}
    data['history_plan']=history
    a.gqa_cohort=history['full_group']
    a.window_cohort=history['sliding_group']
    a.history_rows=history['rows']
    a.history_update=('step','difference','tile','subgroup')[history['update']]
    a.history_parts=history['full']
    data.update(features={k:getattr(a,k) for k in ("gather","compact_vote","chain_graphs","direct_returns","map_front","paired_gate","gqa_cohort","window_cohort","window_parts","history_rows","history_update","history_parts","tree_sinks","stage_time","prefill_block","warp_rank","publish_rms","return_quads","merge_down","post_attention","row_relay","prefix_quads","prefill_copy","prefill_async","rank_stride","token_stripes","retain_stripe","fold_rms","keep_input","duplex_returns","slice_input","stream_experts","stream_mixers","window_owners","full_owners","home_first","panel_ahead","vector_panel","tile_directory","wide_loads","vector_context","compact_kv_tile","reuse_kv_tile","overlap_prefix","merge_lanes","warp_prefix","register_prefix","gate_epilogue","kv_ahead","local_pairs","graph_wait","graph_signal","device_graph")},
        model=spec.architecture,adapter=spec.extensions['decoder'],layers=len(spec.layers),
        precision=spec.precision,prompt_tokens=count,context=a.context,stop_ids=stops,binary_sha256=identity,
        input_sha256=hashlib.sha256(content).hexdigest(),automatic=automatic,registry=reg.name,
        setup_text_ms=prep,mode='native',batch=1,concurrency=1,transport='explicit_pinned_cpu')
    data['ttft_with_setup_ms']=prep+data['cold_first_ms']
    selection_file.record(data)
    calibration_summary(data,env)
    finish(a,exe,data,stops,n)
    data['final_text_bytes']=(a.out/'output.txt').stat().st_size
    (a.out/'binding.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

