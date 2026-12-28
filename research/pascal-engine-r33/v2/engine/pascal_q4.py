"""Text adapter for the four-plane Qwen4 decoder. Uses GGUF data and vocabulary only."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import subprocess
from pascal_hc import model, write_bank, tensors, recurrent_offsets, sparse_offsets, sparse_config
from pascal_layer import execution_summary
from pascal_text import codec, finish, token_request
from p60_model import GGUF

def accepts(argv):
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('-m','--model',type=Path)
    a,_=p.parse_known_args(argv)
    return bool(a.model and GGUF(a.model).meta['general.architecture']=='qwen4exp')

def bind_ple(s,vocab,extent):
    md=s.extensions['metadata']
    if (md['hyper_connection.count'],md['hyper_connection.low_rank'],md['ple.ngram_size'],
        md['ple.heads_per_ngram'],md['ple.conv_kernel'])!=(4,256,3,8,4):
        raise ValueError('unsupported PLE or hyper-connection profile')
    layer,=md['ple.layers']
    if not 0<=layer<len(s.layers):raise ValueError('invalid PLE layer')
    def tensor(name,kind,dims):
        t=s.tensors[name+'.weight']
        start=s.extensions['data_start']+t['offset']
        count=math.prod(dims)*(2 if kind=='f16' else 4)
        if (t['ne']!=dims or t['type']!=kind or t['layout']!='ggml_dim0_contiguous' or
            t['bytes']!=count or start<0 or start+count>extent):
            raise ValueError('invalid text matrix '+name)
        return start
    count=s.tensors['per_layer_token_embd.weight']['ne'][1]
    table=tensor('per_layer_token_embd','f16',[128,count])
    tensor('token_embd','f16',[2048,vocab])
    output=tensor('output','f16',[2048,vocab])
    rows=[layer,md['ple.eos_token_id'],table,count]
    for name,n in [('layer_multipliers',3),('head_offsets',16),('head_vocab_sizes',16)]:
        values=md['ple.'+name]
        if len(values)!=n or any(type(v)!=int or not 0<=v<1<<64 for v in values):
            raise ValueError('invalid PLE '+name)
        rows.extend(values)
    for name,kind,dims in [('key','f16',[2048,8192]),('value','f16',[2048,2048]),
            ('norm_key','f32',[8192]),('norm_query','f32',[8192]),('norm_conv','f32',[8192]),
            ('conv1d','f16',[4,8192])]:
        rows.append(tensor(f'blk.{layer}.ple_{name}',kind,dims))
    for name,kind,dims in [('norm','f32',[8192]),('down','f16',[8192,256]),('up','f16',[256,8192])]:
        rows.append(tensor('output_hc_'+name,kind,dims))
    return ' '.join(map(str,rows))+'\n',f'vocab_output f16 {output} {vocab*4096}\n'

def specialize_hybrid(a,pattern,high,replay,plan):
    # The automatic HC topology enumerates SM60 devices only. Worker-only
    # bindings are further constrained by the chosen GDN and QSA groups.
    if (not plan or high<4 or not {'G','S'}.issubset(pattern) or not a.position
        or a.stage_times or a.profile_stages or a.trace_boundaries or a.bank_graph):
        return
    choices={}
    def default(name,value=True):
        if getattr(a,name) is None or getattr(a,name) is False:
            setattr(a,name,value)
            choices[name]=value
    for name in ('link_owner','hc_panel','stable_qsa','ordered_ple','fir_residual',
                 'graph_signal','eight_reply','queue_input'):
        default(name)
    default('input_views')
    # Frozen slot ingestion uses a bounded native input panel. Width is
    # adapter policy. The engine receives only an explicit panel schedule.
    if replay>384 and a.panel_width is None:default('panel_width',384)
    if a.panel_width and 9<=a.panel_width<=1024 and replay>a.panel_width:
        default('wide_prefix')
    default('extend_owner','gdn')
    default('hc_strip',0 if a.five_receive else 512)
    default('gdn_columns',8)
    # A complete gate projection, eight-column state and fused leaf
    # reduction have a common SM60 contract. Preserve explicit overrides.
    full=a.gdn_columns==8 and not a.stage_state and a.delay_z in (None,0) and not a.state_pair
    if full and a.extend_owner=='gdn' and not a.projection_rows:
        if a.state_pair is None:default('state_pair',False)
        if a.delay_z is None:default('delay_z',0)
        if a.norm_leaves is None:default('norm_leaves')
        if not a.owner_last:default('owner_last','front')
    if a.gdn_columns==8 and a.state_pair is None:default('state_pair')
    if a.delay_z is None:default('delay_z',0 if a.stage_state else 2)
    if a.wide_prefix and not a.prepare_input_table and a.overlap_input_table is None:
        default('overlap_input_table')
    if a.chain_hc:default('panel_receive')
    if a.qsa_panels:default('mapped_qsa')
    if not a.projection_rows:default('gate_grid','grouped')
    # A short restored tail corresponds to the prompt MMVF phase. Longer
    # tails and single-token decode have a different numeric contract.
    last=1+(replay-1)%(a.panel_width or replay)
    if (2<=last<=8 and a.extend_owner=='gdn' and not a.prompt_gates
        and not a.prompt_math and not a.tile_attention):
        default('prompt_gates','indexed')
        default('prompt_math','tile')
        default('tile_attention')
    plan['specialization']=dict(target='sm60',replay=replay,defaults=choices)

def generate(exe,spec=None,auto_plan=None):
    p=argparse.ArgumentParser(description='Native single-sequence Qwen4 HC/GDN/QSA decoder')
    p.add_argument('-m','--model',type=Path,required=True)
    p.add_argument('--auto',action='store_true',help='use the installed text adapter and topology planner')
    p.add_argument('--mapping',type=Path,help='bank description produced by describe')
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--prompt-file',type=Path)
    inputs.add_argument('--prompt')
    inputs.add_argument('--prompt-ids',type=Path,help='complete prompt token numbers in vocabulary order')
    p.add_argument('--snapshot',type=Path,help='server text sequence v4 with matching metadata')
    p.add_argument('--reuse-count',type=int,default=0,help='exact number of prefix positions to restore')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--context',type=int,default=4096)
    p.add_argument('--max-tokens',type=int,default=64)
    cards=p.add_mutually_exclusive_group()
    cards.add_argument('--choose-range',type=int,nargs=2)
    cards.add_argument('--choose',type=int)
    cards.add_argument('--cards',type=int)
    p.add_argument('--links',type=Path)
    p.add_argument('--panel-receive',action='store_true',help='combine an ordered four-way return with the following HC panel')
    p.add_argument('--hc-panel',action='store_true',help='share activation reads and normalize all planes in the compression grid')
    p.add_argument('--five-receive',action='store_true',help='four 512-feature return CTAs, five natural-order rows per compression CTA')
    p.add_argument('--warp-packet',action='store_true',help='group four compression rows within each warp')
    p.add_argument('--hc-strip',type=int,choices=[0,512,1024],help='bytes per row of each four-row HC projection stripe')
    registry=p.add_mutually_exclusive_group()
    registry.add_argument('--registry',type=Path,help='directory for persistent projection, router and expert choices')
    registry.add_argument('--panel-registry',type=Path,help='use a specific selection table')
    p.add_argument('--tune-experts',action='store_true',help='use the final active expert rows to calibrate the same persistent registry')
    p.add_argument('--tune-panels',action='store_true',help='time unmeasured shapes after generation')
    p.add_argument('--projection-rows',type=int,choices=[1,2],help='hold one or two FP16 projection rows in each warp')
    p.add_argument('--delay-z',choices=[0,1,2],type=int,help='0 for a complete dense projection, 1 or 2 rows per recurrent projection warp')
    p.add_argument('--hold-query',action='store_true',help='retain four sparse index queries over successive decode row groups')
    p.add_argument('--pair-expand',action='store_true',help='interleave two HC expansion features per warp')
    p.add_argument('--stage-state',action='store_true',help='issue state reads and convolution gates on independent warps')
    p.add_argument('--norm-leaves',action=argparse.BooleanOptionalAction,help='compute GDN normalization and 16 projection rows in a single tile')
    p.add_argument('--eight-reply',action='store_true',help='group eight rows per CPU return from GDN helpers')
    p.add_argument('--state-pair',action=argparse.BooleanOptionalAction,help='store two consecutive FP32 recurrence pairs per 16-byte access')
    p.add_argument('--gdn-columns',type=int,choices=[1,8],help='group FP32 state columns in the four-way GDN path')
    p.add_argument('--gdn-times',type=Path,help='per-card timing table for SM60 16-head GDN groups')
    p.add_argument('--publish-votes',action='store_true',help='publish shard winners and final ID into mapped CPU memory')
    p.add_argument('--share-packet',action='store_true',help='prepare the common half input for compatible shared FFN projections during decode')
    p.add_argument('--gate-scalar',action='store_true',help='include compatible FP32 shared scalar gates in the resident grid')
    p.add_argument('--gate-grid',choices=['grouped','interleaved'],help='share the gate grid between compatible resident banks')
    p.add_argument('--compact-vote',action='store_true',help='fuse greedy vocabulary projection with local voting')
    p.add_argument('--device-vote',action='store_true')
    p.add_argument('--stable-qsa',action='store_true',help='reserve strict winners by original warp position instead of arrival')
    p.add_argument('--stage-times',type=Path,help='reuse a matching local hybrid stage profile in placement only')
    p.add_argument('--trace-boundaries',type=int,default=0,help='diagnostic only, keep this many local activation frames')
    p.add_argument('--profile-stages',action='store_true',help='diagnostic only, sample same-lane GDN and sparse attention times')
    p.add_argument('--mapped-qsa',action='store_true',help='read the split projection from its CPU packet during rotary and gating')
    p.add_argument('--spread-experts',action='store_true',help='distribute correlated expert weights at load time under the planned device capacities')
    p.add_argument('--qsa-panels',type=int,choices=range(1,5),help='allow up to this many automatic auxiliary cards for QSA projection rows')
    p.add_argument('--tile-attention',action='store_true',help='group visible rows in physical 64-token tiles during SM60 prompt evaluation')
    p.add_argument('--wide-prefix',action='store_true',help='execute complete input panels on the resident prompt bank')
    p.add_argument('--panel-width',type=int,help='known input columns per numeric panel')
    p.add_argument('--prompt-math',choices=['router','both','tile'],help='bind FP32 SGEMM in the prompt graphs only')
    p.add_argument('--prompt-gates',choices=['shared','routed','both','mmvf','indexed'],help='paired FP16 chains only in a small MMVF prompt batch')
    p.add_argument('--fir-residual',action='store_true',help='fuse temporal FIR, activation and the two ordered residual additions')
    p.add_argument('--input-readers',type=int,choices=(1,4),help='random mapped table reads for the current committed token')
    p.add_argument('--input-timing',action='store_true',help='record CPU lookup time separately from the measured token interval')
    p.add_argument('--overlap-input-table',action=argparse.BooleanOptionalAction,help='run the read-only input sweep concurrently with full prompt panels')
    p.add_argument('--prepare-input-table',action='store_true',help='build the read-only input mapping with a sequential pass before prefill')
    p.add_argument('--input-views',action='store_true',help='read the original file-backed side inputs from a single bounded mapping')
    p.add_argument('--ordered-ple',action='store_true',help='round PLE products and reduce by original 512-lane strides')
    p.add_argument('--ple-worker',action='store_true',help='place PLE projection on a selected card outside the initial GDN group')
    p.add_argument('--pack-index',action='store_true',help='pack QSA representative index sectors in place at prefix import')
    from pascal_entry import event_options,event_environment
    event_options(p,device=True,host_inputs=True)
    p.add_argument('--extend-owner',choices=['expert','gdn','both'],help='append same-stream expert or GDN work after its CPU-page event')
    p.add_argument('--link-owner',action='store_true',help='join contiguous owner segments across HC, expert routing and next layer')
    p.add_argument('--bank-graph',action='store_true',help='bind local and CPU-relayed expert segments into a single graph after tuning')
    p.add_argument('--chain-hc',action='store_true',help='fold incoming residual into the next four-plane RMS where possible')
    p.add_argument('--order',choices=['NativeStep'],default='NativeStep')
    a=p.parse_args()
    if a.mapped_qsa and not a.qsa_panels:p.error('--mapped-qsa needs panel selection')
    if a.cards is not None and a.qsa_panels:p.error('--qsa-panels requires automatic placement')
    if a.cards is not None:low,high=a.cards,0
    elif a.choose is not None:low=high=a.choose
    else:low,high=a.choose_range or (1,16)
    if low<=0 or a.cards is None and high<low:p.error('invalid placement range')
    if (a.snapshot is not None)!=(a.reuse_count>0) or a.reuse_count<0:p.error('snapshot and positive reuse count must be paired')
    if (a.links or a.gdn_times) and not high:p.error('cost tables need automatic placement')
    if not 1<=a.context<=327680 or a.max_tokens<1:p.error('invalid context or output count')
    if spec is None and (a.mapping or a.auto):p.error('use the installed text command for mapped or automatic decoding')
    s=spec or model(a.model,a.context)
    if s.architecture!='qwen4exp' or s.hidden!=2048:p.error('unknown model shape')
    pattern=''.join({'GDN':'G','QSA':'S'}[x.attention] for x in s.layers)
    extent=a.model.stat().st_size
    a.out.mkdir(parents=True,exist_ok=False)
    if a.prompt_ids:
        vocab,stops=codec(a,exe,'info',b'').decode('ascii').splitlines()
        ids=a.prompt_ids.read_text(encoding='ascii')
    else:
        content=a.prompt_file.read_bytes() if a.prompt_file else a.prompt.encode('utf-8')
        vocab,stops,ids=codec(a,exe,'encode',content).decode('ascii').splitlines()
    vocab=int(vocab)
    stops,ids=([int(i) for i in row.split()] for row in (stops,ids))
    if not stops or not ids or any(not 0<=i<vocab for i in ids+stops):p.error('invalid text encoding')
    full_prompt=len(ids)
    if full_prompt+a.max_tokens-1>a.context:p.error('context capacity exceeded')
    if a.reuse_count>=full_prompt:p.error('at least one input position must be evaluated')
    a.position=a.reuse_count
    a.prefix_spans=[]
    state_file='-'
    if a.snapshot:
        from pascal_slot import bind_prefix
        snap=bind_prefix(a,pattern,s.extensions['metadata']['ple.layers'][0],ids)
        state_file=snap.source
        a.prefix_spans=list(zip(snap.index,snap.keys,snap.values))
        ids=ids[a.position:]
    if a.panel_width is not None and a.panel_width<1:p.error('panel width must be positive')
    specialize_hybrid(a,pattern,high,len(ids),auto_plan)
    if a.hc_strip is None:a.hc_strip=0
    if a.state_pair is None:a.state_pair=False
    if a.gdn_columns is None:a.gdn_columns=1
    positions=len(ids)+a.max_tokens-1
    ple,head=bind_ple(s,vocab,extent)
    (a.out/'ple.map').write_text(ple,encoding='ascii')
    token_request(a,s,vocab,stops,ids,a.position)
    a.qsa_cache=[]
    a.capacity=a.context
    configs=sparse_config(a,s,positions,pattern.count('S'))
    for i,kind in enumerate(pattern):
        offsets=tensors(s,i,'attn',extent)
        extra=(recurrent_offsets if kind=='G' else sparse_offsets)(s,i,extent)
        if not i:initial=offsets
        fields=(offsets if i else [])+extra
        (a.out/f'stage-{i}.offsets').write_text(' '.join(map(str,fields))+'\n',encoding='ascii')
        if kind=='S':(a.out/f'stage-{i}.qsa').write_text(next(configs),encoding='ascii')
        table=a.out/(f'stage-{i}.map' if i else 'layer.map')
        write_bank(s,i,extent,table,'NativeStep')
        if not i:
            with table.open('a',encoding='ascii') as f:f.write(head)
    env=dict(os.environ)
    from pascal_entry import SelectionFile,relay_environment,calibration_summary
    relay_environment(a,env,bool(high and high>1))
    if a.gdn_times:env['P60_GDN_TIMES']=str(a.gdn_times.resolve(strict=True))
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
        env['P60_COMPACT_VOTE']='1'
    env.pop('P60_PUBLISH_VOTES',None)
    if a.publish_votes:
        if not a.device_vote:p.error('--publish-votes requires --device-vote')
        env['P60_PUBLISH_VOTES']='1'
    for var in ('P60_HC_CHAIN','P60_QSA_PANELS','P60_STABLE_QSA'):env.pop(var,None)
    for key in ('P60_BANK_GRAPH','P60_CHAIN_OWNER','P60_GRAPH_WAIT','P60_GRAPH_SIGNAL','P60_LINK_OWNER','P60_PACK_INDEX','P60_PLE_WORKER','P60_PLE_ORDERED'):env.pop(key,None)
    env.pop('P60_HC_PANEL',None)
    if a.hc_panel:env['P60_HC_PANEL']='1'
    env.pop('P60_HC_WARP_PACKET',None)
    if a.warp_packet:
        if not a.hc_panel:p.error('--warp-packet needs --hc-panel')
        env['P60_HC_WARP_PACKET']='1'
    env.pop('P60_FIVE_RECEIVE',None)
    if a.five_receive:
        if not a.panel_receive or a.hc_strip or a.warp_packet:p.error('--five-receive requires natural-order panel receipts')
        env['P60_FIVE_RECEIVE']='1'
    env.pop('P60_PANEL_RECEIVE',None)
    if a.panel_receive:
        if not (a.hc_panel and a.chain_hc and a.link_owner):p.error('--panel-receive needs --hc-panel --chain-hc --link-owner')
        env['P60_PANEL_RECEIVE']='1' 
    env.pop('P60_HC_STRIPE',None)
    if a.hc_strip:env['P60_HC_STRIPE']=str(a.hc_strip)
    env.pop('P60_DELAY_Z',None)
    if a.delay_z:env['P60_DELAY_Z']=str(a.delay_z)
    env.pop('P60_GDN_COLUMNS',None)
    env.pop('P60_STATE_PAIR',None)
    env.pop('P60_PAIR_EXPAND',None)
    if a.pair_expand:env['P60_PAIR_EXPAND']='1'
    env.pop('P60_STAGE_STATE',None)
    if a.stage_state:
        if a.gdn_columns!=8 or a.delay_z:p.error('--stage-state requires eight columns and no delayed projection')
        env['P60_STAGE_STATE']='1'
    env.pop('P60_NORM_LEAVES',None)
    if a.norm_leaves:env['P60_NORM_LEAVES']='1'
    env.pop('P60_REPLY_EIGHT',None)
    if a.eight_reply:env['P60_REPLY_EIGHT']='1'
    for key in ('P60_PANEL_REGISTRY','P60_PANEL_IMAGE','P60_TUNE_PANELS','P60_TUNE_BANKS'):env.pop(key,None)
    identity=hashlib.sha256(exe.read_bytes()).hexdigest()
    if a.registry:
        a.panel_registry=a.registry/('hc-'+identity+'.tsv')
        if a.auto and not (a.stage_times or a.profile_stages or a.trace_boundaries):
            a.tune_panels=a.tune_experts=True
    if (a.tune_panels or a.tune_experts) and not a.panel_registry:p.error('tuning requires --registry or --panel-registry')
    selection_file=SelectionFile(a.panel_registry)
    if a.panel_registry:
        if a.projection_rows:p.error('choose a registry or a fixed row count')
        if a.tune_experts:env['P60_TUNE_BANKS']='1'
        if a.tune_experts or a.tune_panels:a.panel_registry.parent.mkdir(parents=True,exist_ok=True)
        env['P60_PANEL_IMAGE']=identity
        env['P60_PANEL_REGISTRY']=str(a.panel_registry.resolve())
        if a.tune_panels:env['P60_TUNE_PANELS']='1'
    env.pop('P60_PROJECT_ROWS',None)
    if a.projection_rows:env['P60_PROJECT_ROWS']=str(a.projection_rows)
    if a.gdn_columns==8:env['P60_GDN_COLUMNS']='1'
    if a.state_pair:
        if a.gdn_columns!=8:p.error('--state-pair requires --gdn-columns 8')
        env['P60_STATE_PAIR']='1'
    env.pop('P60_STAGE_TIMES',None)
    if a.stage_times:
        if not high or not a.links or not a.qsa_panels:p.error('stage times need automatic panel placement and relay costs')
        f=a.stage_times.resolve(strict=True)
        old=json.loads((f.parent/'binding.json').read_text(encoding='utf-8'))
        reservation='warp' if a.stable_qsa and a.position+positions>2051 else ('complete' if a.position+positions<=2051 else 'arrival')
        if (not old.get('instrumented') or old['pattern']!=pattern or old['order']!=a.order or
            old['architecture']!=s.architecture or old['capacity']!=a.context or old['cached_tokens']!=a.position or
            bool(old.get('hc_panels',0))!=a.hc_panel or bool(old.get('five_receive'))!=a.five_receive or bool(old.get('warp_packet'))!=a.warp_packet or old.get('hc_strip',0)!=a.hc_strip or old.get('gdn_columns',1)!=a.gdn_columns or old.get('state_pair',False)!=a.state_pair or old['qsa_reservation']!=reservation or old['mapped_qsa']!=a.mapped_qsa or
            bool(old.get('owner_links'))!=a.link_owner or bool(any(old['index_sectors']))!=a.pack_index):
            p.error('stage profile has a different hybrid layout')
        env['P60_STAGE_TIMES']=str(f)
    env.pop('P60_STAGE_PROFILE',None)
    if a.profile_stages:env['P60_STAGE_PROFILE']='1'
    env.pop('P60_TRACE_BOUNDARIES',None)
    if a.trace_boundaries<0:p.error('negative boundary trace length')
    if a.trace_boundaries:env['P60_TRACE_BOUNDARIES']=str(a.trace_boundaries)
    env.pop('P60_MAPPED_QSA',None)
    if a.mapped_qsa:env['P60_MAPPED_QSA']='1'
    env.pop('P60_SPREAD_EXPERTS',None)
    if a.spread_experts:env['P60_SPREAD_EXPERTS']='1'
    env.pop('P60_TILE_ATTENTION',None)
    if a.tile_attention:
        if not a.prompt_math or not a.link_owner:p.error('--tile-attention needs --prompt-math and --link-owner')
        env['P60_TILE_ATTENTION']='1'
    env.pop('P60_PROMPT_MATH',None)
    if a.prompt_math:
        if not a.prompt_gates:p.error('--prompt-math needs a prompt gate phase')
        env['P60_PROMPT_MATH']=a.prompt_math
    env.pop('P60_PANEL_WIDTH',None)
    if a.panel_width:env['P60_PANEL_WIDTH']=str(a.panel_width)
    env.pop('P60_WIDE_PREFIX',None)
    if a.wide_prefix:
        if not a.panel_width or not 9<=a.panel_width<=1024:p.error('--wide-prefix needs a supported panel width')
        env['P60_WIDE_PREFIX']='1'
    env.pop('P60_PROMPT_GATES',None)
    if a.prompt_gates:
        if a.bank_graph or a.extend_owner in ('expert','both') or a.profile_stages or a.stage_times:
            p.error('prompt gates require separate compiled expert segments')
        env['P60_PROMPT_GATES']=a.prompt_gates
    env.pop('P60_FIR_RESIDUAL',None)
    if a.fir_residual:env['P60_FIR_RESIDUAL']='1'
    env.pop('P60_INPUT_VIEWS',None)
    env.pop('P60_SCAN_TABLE',None)
    env.pop('P60_ASYNC_INPUT_TABLE',None)
    if a.overlap_input_table:
        a.prepare_input_table=True
        env['P60_ASYNC_INPUT_TABLE']='1'
    env.pop('P60_INPUT_READERS',None)
    env.pop('P60_READ_TIMES',None)
    if a.input_readers:
        a.input_views=True
        env['P60_INPUT_READERS']=str(a.input_readers)
    if a.input_timing:env['P60_READ_TIMES']='1'
    if a.prepare_input_table:
        a.input_views=True
        env['P60_SCAN_TABLE']='1'
    if a.input_views:env['P60_INPUT_VIEWS']='1'
    if a.ordered_ple:env['P60_PLE_ORDERED']='1'
    if a.ple_worker:env['P60_PLE_WORKER']='1'
    env.pop('P60_HOLD_QUERY',None)
    if a.hold_query:
        if a.pack_index:p.error('hold-query uses the ordinary paired index')
        env['P60_HOLD_QUERY']='1'
    if a.pack_index:env['P60_PACK_INDEX']='1'
    env.pop('P60_EDGE_GDN',None)
    env.pop('P60_EDGE_EXPERT',None)
    if a.bank_graph and (a.graph_signal or a.graph_wait):p.error('bank graphs own their events')
    if a.graph_wait and (a.profile_stages or a.stage_times):p.error('stage timing requires explicit wait boundaries')
    event_environment(a,env)
    if a.extend_owner:
        if not a.link_owner:p.error('--extend-owner needs --link-owner')
        if a.extend_owner in ('expert','both'):
            if a.bank_graph:p.error('local expert work is already inside the bank graph')
            env['P60_EDGE_EXPERT']='1'
        if a.extend_owner in ('gdn','both'):
            if a.profile_stages or a.stage_times:p.error('a fused GDN launch has a different timing boundary')
            env['P60_EDGE_GDN']='1'
    if a.link_owner:env['P60_LINK_OWNER']='1'
    if a.bank_graph:env['P60_BANK_GRAPH']='1'
    if a.stable_qsa:env['P60_STABLE_QSA']='1'
    if a.chain_hc:env['P60_HC_CHAIN']='1'
    if a.qsa_panels:env['P60_QSA_PANELS']=str(a.qsa_panels)
    from pascal_entry import placement_environment
    placement_environment(a,env,a.registry,s,identity,[low,high,vocab,a.position,len(ids),a.max_tokens,a.order])
    command=[exe,a.model,0,*initial,s.norm['epsilon'],positions,'@text','@gdn',a.out,0,a.out/'stage-0.offsets',
             state_file,a.out/'layer.map',low,high,len(pattern),pattern]
    subprocess.run(list(map(str,command)),env=env,check=True)
    lines=(a.out/'layer.plan').read_text().splitlines()
    metrics=dict(kv.split('=',1) for kv in next(x for x in lines if x.startswith('hybrid_text ')).split()[1:])
    data=dict(architecture=s.architecture,op='text',prompt_tokens=full_prompt,cached_tokens=a.position,recomputed_tokens=len(ids),layers=len(pattern),pattern=pattern,
        capacity=a.context,order=a.order,device_residual_links=len(pattern)-1,automatic=bool(high),
        selected=int(lines[0].split()[1]),gdn_sections=int(lines[1].split()[1]),v2=execution_summary(lines),weights='f16',kv='f16',state='f32',
        first_ms=float(metrics['first_ms']),binary_sha256=identity)
    if a.spread_experts:
        layouts=[dict(s.split('=',1) for s in line.split()[1:]) for line in lines if line.startswith('expert_layout ')]
        if not layouts:raise ValueError('missing expert layout records')
        data['expert_layout']=dict(layers=len(layouts),changed=sum(int(x['placed'])>0 for x in layouts),
                 initial=sum(float(x['initial']) for x in layouts),assigned=sum(float(x['assigned']) for x in layouts))
    data['final_vote']=next(dict(t.split('=',1) for t in x.split()[1:]) for x in lines if x.startswith('vocabulary_vote '))
    if a.stage_times:
        ratios=next(line.split()[1:] for line in lines if line.startswith('stage_price '))
        names=['gdn_owner_factor','gdn_worker_factor','gdn_issue_us','index_factor','panel_factor','qsa_issue_us']
        data['stage_price']=dict(zip(names,map(float,ratios)))
    if a.profile_stages:
        data['stage_profile']=[dict(kv.split('=',1) for kv in x.split()[1:]) for x in lines if x.startswith('stage_time ')]
        data['instrumented']=True
    if int(metrics['steps']):
        n,ms=int(metrics['steps']),float(metrics['duration_ms'])
        data['greedy_window']=dict(steps=n,duration_ms=ms,tok_s=n*1000/ms)
    if a.link_owner:
        record=next(x for x in lines if x.startswith('owner_links '))
        data['owner_links']={k:int(v) for k,v in (item.split('=',1) for item in record.split()[1:])}
    for stat in ('worker_signals','expert_waits'):
        records=[dict(y.split('=',1) for y in row.split()[1:]) for row in lines if row.startswith(stat+' ')]
        if records:data[stat]={k:sum(int(row[k]) for row in records) for k in ('captured','total')}
    if a.device_graph:
        groups=[dict(item.split('=',1) for item in line.split()[1:]) for line in lines if line.startswith('projection_graph ')]
        data['projection_graph']=dict(blocks=len(groups),**{k:sum(int(q[k]) for q in groups) for k in ('branches','nodes','launches')})
    if a.bank_graph:
        groups=[dict(item.split('=',1) for item in line.split()[1:]) for line in lines if line.startswith('bank_graph ')]
        data['bank_graph']=dict(blocks=len(groups),**{k:sum(int(q[k]) for q in groups) for k in ('branches','nodes','launches')})
    stripe=next(x.split() for x in lines if x.startswith('hc_stripe '))
    data['hc_receipts']=int(next(x.split()[1] for x in lines if x.startswith('hc_receipts ')))
    data['hc_panels']=int(next(x.split()[1] for x in lines if x.startswith('hc_panels ')))
    data['warp_packet']=a.warp_packet
    data['five_receive']=a.five_receive
    data['hc_strip']=int(stripe[1])
    data['hc_striped_windows']=int(stripe[2]) if data['hc_strip'] else 0
    columns=[int(x.split()[1]) for x in lines if x.startswith('gdn_columns ')]
    data['gdn_columns']=columns[0] if columns else 1
    data['input_panels']=next((dict((k,int(v)) for k,v in (s.split('=') for s in l.split()[1:]))
                               for l in lines if l.startswith('input_panels ')),{})
    data['attention_tile']=[x for x in lines if x.startswith('attention_tile ')]
    data['gate_grid']=a.gate_grid
    data['gate_scalar']=a.gate_scalar
    data['share_packet_requested']=a.share_packet
    data['gate_grid_nodes']=sum(x.startswith('gate_grid ') for x in lines)
    data['hold_query']=a.hold_query
    data['delay_z']=a.delay_z or 0
    data['projection_rows']=a.projection_rows
    if a.panel_registry:
        experts=next(s for s in lines if s.startswith('expert_registry '))
        data['expert_registry']={k:int(v) for k,v in (p.split('=',1) for p in experts.split()[1:])}
        line=next(s for s in lines if s.startswith('panel_registry '))
        data['panel_registry']={k:int(v) for k,v in (s.split('=') for s in line.split()[1:])}
    data['gdn_grouped_layers']=sum(c==8 for c in columns)
    data['state_pair']=a.state_pair
    data['paired_expansions']=sum(x.startswith('pair_expand ') for x in lines)
    data['staged_states']=sum(x.startswith('stage_state ') for x in lines)
    data['normalized_projections']=sum(x=='norm_leaves rows=16' for x in lines)
    data['eight_row_replies']=sum(x=='remote_leaf rows=8' for x in lines)
    data['paired_state_layers']=sum(x=='state_vector_bytes 16' for x in lines)
    data['gdn_profiled_cards']=int(next(x.split()[1] for x in lines if x.startswith('gdn_profiled_cards ')))
    data['qsa_reservation']='warp' if a.stable_qsa and a.position+positions>2051 else ('complete' if a.position+positions<=2051 else 'arrival')
    usage=next(x for x in lines if x.startswith('hybrid_cache '))
    data['hybrid_cache']={k:int(v) for k,v in (item.split('=',1) for item in usage.split()[1:])}
    data['input_views']=any(x.startswith('input_views ') for x in lines)
    for line in lines:
        if line.startswith('table_scan '):
            data['table_scan']={k:int(v) for k,v in (x.split('=',1) for x in line.split()[1:])}
    data['ple_stride']=next(int(x.split()[1]) for x in lines if x.startswith('ple_order '))
    ple_info=next(x.split() for x in lines if x.startswith('ple_worker '))
    data['ple_worker']={'active':bool(int(ple_info[1])),'cpu_reply_bytes':int(ple_info[2])}
    data['index_sectors']=[int(x.split()[1]) for x in lines if x.startswith('index_sector ')]
    data['rank_blocks']=[int(x.split()[1]) for x in lines if x.startswith('rank_grid ')]
    data['qsa_panels']=int(next(x.split()[1] for x in lines if x.startswith('qsa_panels ')))
    data['mapped_qsa']=bool(a.mapped_qsa and data['qsa_panels'])
    prices={int(i):dict(qsa_panels=int(n),estimated_index_and_qkv_us=float(t))
            for mark,i,n,t in (x.split() for x in lines if x.startswith('panel_cost ')) if mark=='panel_cost'}
    data['group_prices']=[]
    for line in lines:
        if line.startswith('hybrid_cost '):
            _,cards,groups,parts,moe,head,gdn=line.split()
            data['group_prices'].append(dict(cards=int(cards),placements=int(groups),sections=int(parts),
                estimated_expert_us=float(moe),estimated_vocab_us=float(head),estimated_gdn_us=float(gdn),**prices[int(cards)]))
    data['hc_links']=sum(int(row.split()[1]) for row in lines if row.startswith('hc_links '))
    finish(a,exe,data,stops,vocab)
    if int(metrics['prompt'])!=len(ids):raise ValueError('evaluated prompt mismatch')
    if int(metrics['generated'])!=data['generated'] or metrics['stop']!=data['stop']:
        raise ValueError('text accounting')
    selection_file.record(data)
    calibration_summary(data,env)
    if auto_plan:data['auto_plan']=auto_plan
    (a.out/'binding.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
