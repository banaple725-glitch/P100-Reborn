#pragma once
#include "p60_schedule.cuh"
#include "p60_language.cuh"
#include "p60_tuning.cuh"
#include "p60_readout.cuh"

namespace p60 {namespace language {
// Only same-ordinal device pointers are bound. Different streams exchange
// the final normalized state and shard winners through pinned CPU pages.
class WordPlan {
    struct Shard {
        int first,rows,cc;
        Lane lane;
        Storage weights,input,logits,output,partials;
        Graph graph;
        Shard(const Device &d,int start,int count,int h,FileBank &file,int total,bool direct):
            first(start),rows(count),cc(d.cc),lane(d.id){
            weights.reserve(d.id,2ull*count*h);
            file.put_range("vocab_output",Scalar::F16,2ull*total*h,2ull*start*h,weights);
            input.reserve(d.id,4ull*h);if(!Readout::compact())logits.reserve(d.id,Readout::scores(count));if(!direct)output.reserve(d.id,sizeof(Best));
        }
    };
    Storage embed,gamma,normalized,reply,host,token,ordinal,selected;
    std::vector<std::unique_ptr<Shard>> shards;
    int h;
    const Request &r;
    const Lane &owner;
    Registry &db;
    const char *tuning;
    Program program;
    Graph lookup,finish,join_votes;
    Storage voted,bounds;
    int *cursor=nullptr;
    int recurrent_vote=-1;
    const EventPolicy events;
    const bool on_device=std::getenv("P60_DEVICE_VOTE")!=nullptr;
    const bool publish=on_device && std::getenv("P60_PUBLISH_VOTES")!=nullptr;
    bool normalized_by_model=false;
    const float *last=nullptr;
    float *first=nullptr;
    int normalized_id=-1,page_id=-1;
    int samples=0;
    double reference_us=0,estimate_us=0;
    bool balanced=false;
    // Each key uses the real equal-width shard, not the proposed new shape.
    // The registry includes the topology, ordinal order and bank geometry.
    std::vector<int> boundaries(const std::vector<Device> &cards,const LayoutPlan *layout,size_t copies){
        const int n=int(cards.size());
        std::vector<int> base(n+1);
        for(int i=0;i<=n;++i)base[i]=RowRange::cut(r.vocab,i,n);
        if(!std::getenv("P60_BALANCE_HEAD") || !layout || n<2 || r.vocab<4*n)return base;
        std::vector<double> rate(n);
        double total=0;
        for(int i=0;i<n;++i){
            Key key;
            key.op=Op::Head;key.weights=Scalar::F16;key.align=4;
            key.columns=key.ld=h;key.rows=base[i+1]-base[i];
            key.cc=cards[i].cc;key.binding_device=cards[i].id;key.shards=n;
            const double us=db.measured_us(key);
            if(!std::isfinite(us))continue;
            rate[i]=key.rows/us;
            if(!std::isfinite(rate[i]) || !(rate[i]>0))continue;
            ++samples;total+=rate[i];reference_us=std::max(reference_us,us);
        }
        if(samples!=n || !std::isfinite(total)){reference_us=0;return base;}
        double prefix=0;
        auto cuts=base;
        for(int i=0;i<n;++i){
            prefix+=rate[i];
            if(i+1<n)cuts[i+1]=std::clamp(4*int(std::round((prefix/total)*(r.vocab/4.))),
                                          cuts[i]+4,r.vocab-4*(n-i-1));
            const int rows=cuts[i+1]-cuts[i];
            const auto used=layout->occupied(cards[i].id,cards.front().id);
            const auto room=cards[i].remaining();
            // The device budget is already divided by the number of layers.
            if(room<used || r.rows_bytes(h,rows)>r.shard_bytes(h,n)+(room-used)*copies){
                estimate_us=reference_us;return base;
            }
            estimate_us=std::max(estimate_us,rows/rate[i]);
        }
        balanced=estimate_us<reference_us;
        return balanced?cuts:base;
    }
    Key shape(Op op,int columns,int rows,int part,Scalar weight=Scalar::F32)const{
        Key k;
        k.cc=shards.at(part)->cc;
        k.op=op;k.columns=columns;k.ld=columns;k.rows=rows;k.align=4;k.weights=weight;
        k.binding_device=shards.at(part)->lane.device;k.shards=int(shards.size());
        if(op==Op::TokenEmbedding)k.input=Scalar::I32;
        if(op==Op::TopOne){k.output=Scalar::I32;k.semantics=1;}
        if(op==Op::TransferIn || op==Op::TransferOut)k.layout=Layout::MappedPacket;
        return k;
    }
    int bind(Storage &v,Dynamic role,const char *name){
        return program.buffer(v.d,v.bytes,v.p,role,name,true);
    }
    void device(const Node &op,cudaStream_t stream){
        auto src=[&](int i){return program.buffers.at(op.input.at(i)).address;};
        auto &y=program.buffers.at(op.output.front());
        switch(op.key.op){
        case Op::TransferIn:
        case Op::TransferOut:
            require(y.bytes==program.buffers.at(op.input.front()).bytes,"vocabulary transfer size");
            check(cudaMemcpyAsync(y.address,src(0),y.bytes,op.key.op==Op::TransferIn?
                        cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost,stream));break;
        case Op::TokenEmbedding:
            if(op.chosen.impl==Kernel::TokenCursor){
                cursor_lookup<<<div_up(h,256),256,0,stream>>>(static_cast<half *>(src(0)),static_cast<int *>(src(1)),
                    int(r.prompt.size()),static_cast<int *>(src(2)),static_cast<int *>(src(3)),static_cast<float *>(y.address),h);
                break;
            }
            indirect<<<div_up(h,256),256,0,stream>>>(static_cast<half *>(src(0)),static_cast<int *>(src(1)),
                                                    static_cast<float *>(y.address),h);break;
        case Op::Norm:
            normalize(static_cast<float *>(src(0)),static_cast<float *>(src(1)),
                      static_cast<float *>(y.address),h,r.epsilon,stream);break;
        case Op::Head:case Op::TopOne:case Op::Join:
            Readout::issue(program,op.key,op.chosen,op.input,op.output.front(),
                           op.bank>=0?shards.at(op.bank)->first:0,stream);
            break;
        default:throw std::invalid_argument("unknown word program operation");
        }
        check(cudaPeekAtLastError());
    }
    void capture(Graph &g,int seg,const Lane &lane,bool worker=false){
        g.bind(program,seg,lane,true,[&](const Node &n,cudaStream_t s){device(n,s);},1,
               worker && on_device && events.signal,worker?events.ready(owner):nullptr);
    }
    void run(Graph &g,const Lane &lane,Submit q={}){
        q.issue(g,program,lane,[&](const Node &n,cudaStream_t s){device(n,s);});
    }
    void add(int seg,const Key &k,std::vector<int> input,int out,int bank=-1){
        program.add(seg,k,db.bind(k),std::move(input),{out},bank);
    }
    void bind_input(float *x){
        first=x;
        int id=program.segment(owner.device);
        const int emb=bind(embed,Dynamic::None,"embedding.weight");
        const int input=program.buffer(owner.device,4ull*h,x,Dynamic::Token,"first.residual",true);
        Key key=shape(Op::TokenEmbedding,h,r.vocab,0,Scalar::F16);
        if(cursor){
            const int row=bind(ordinal,Dynamic::None,"input.sequence");
            const int pos=program.buffer(owner.device,sizeof(int),cursor,Dynamic::CachePosition,"first.position",true);
            recurrent_vote=bind(voted,Dynamic::Token,"vocab.selection");
            key.semantics=1;
            add(id,key,{emb,row,pos,recurrent_vote},input);
        }else{
            const int row=bind(ordinal,Dynamic::Token,"input.id");
            add(id,shape(Op::TransferIn,4,1,0),{bind(token,Dynamic::Token,"input.cpu")},row);
            add(id,key,{emb,row},input);
        }
        capture(lookup,id,owner);
    }
    void bind_final(const float *x){
        check(cudaStreamSynchronize(owner.stream));
        last=x;
        int raw=program.buffer(owner.device,4ull*h,const_cast<float *>(x),Dynamic::Token,"last.residual",true);
        normalized_id=raw;
        if(normalized_by_model && shards.size()==1)return;
        int id=program.segment(owner.device);
        if(!normalized_by_model){
            normalized_id=bind(normalized,Dynamic::Token,"final.normalized");
            add(id,shape(Op::Norm,h,1,0),{raw,bind(gamma,Dynamic::None,"final.gamma")},normalized_id);
        }
        if(shards.size()>1){
            page_id=bind(host,Dynamic::Token,"normalized.cpu");
            add(id,shape(Op::TransferOut,4*h,1,0),{normalized_id},page_id);
        }
        capture(finish,id,owner);
    }
    void bind_shards(){
        const bool tune=std::getenv("P60_TUNE_HEAD");
        std::vector<float> sample;
        if(tune){
            require(!Readout::compact(),"head tuning requires separate logits");
            require(tuning,"head tuning needs a registry");
            sample.resize(h);
            check(cudaMemcpyAsync(sample.data(),program.buffers.at(normalized_id).address,h*sizeof(float),cudaMemcpyDeviceToHost,owner.stream));
            check(cudaStreamSynchronize(owner.stream));
        }
        std::vector<int> winners;
        for(int j=0;j<int(shards.size());j++){
            auto &p=*shards[j];
            p.lane.select();
            int id=program.segment(p.lane.device);
            int in=normalized_id;
            if(j){
                in=bind(p.input,Dynamic::Token,"vocab.input");
                add(id,shape(Op::TransferIn,4*h,1,j),{page_id},in);
            }
            int w=bind(p.weights,Dynamic::None,"vocab.rows");
            int scores=Readout::compact()?-1:bind(p.logits,Dynamic::Logits,"vocab.scores");
            int vote=program.buffer(-1,sizeof(Best),reply.get<Best>()+j,Dynamic::Ranks,"vocab.cpu",true);
            int best=-1;
            if(publish){
                void *view=nullptr;
                check(cudaHostGetDevicePointer(&view,reply.p,0));
                best=program.map_cpu(p.lane.device,vote,static_cast<Best*>(view)+j);
            }else best=bind(p.output,Dynamic::Ranks,"vocab.best");
            winners.push_back(vote);
            auto k=shape(Op::Head,h,p.rows,j,Scalar::F16);
            if(tune){
                const bool known=db.measured(k);
                if(!known)measure_projection(db,k,p.lane.device,p.weights.get<half>(),sample,nullptr,true);
                const auto c=db.bind(k);
                std::cout<<"head_binding device="<<p.lane.device<<" rows="<<p.rows<<" impl="<<int(c.impl)
                         <<" threads="<<c.threads<<" source="<<(known?"cached":"new")<<"\n";
            }
            int mid=-1;
            if(on_device){
                p.partials.reserve(p.lane.device,Readout::workspace(p.rows));
                mid=bind(p.partials,Dynamic::Ranks,"vocab.tiles");
            }
            Readout::lower(program,db,k,{w,in,scores,mid,best},on_device,
                [&](const dense::Linear &mat){return db.bind(mat.key);},
                [&](Key key,Choice choice,std::vector<int> inputs,int output){
                    program.add(id,key,choice,std::move(inputs),{output},j);
                });
            if(publish)program.writers[vote]=program.writers.at(best);
            else add(id,shape(Op::TransferOut,sizeof(Best),1,j),{best},vote);
            capture(p.graph,id,p.lane,true);
        }
        if(tune)db.save(tuning);
        owner.select();
        const int join=program.segment(on_device?owner.device:-1);
        const int out=bind(selected,Dynamic::Token,"output.id");
        auto key=shape(Op::Join,int(winners.size()),1,0);
        if(on_device){
            // The slices are contiguous entries of the same host allocation.
            // Every alias names its writer in the V2 program. A stream event
            // orders each publication before the owner reads the page.
            void *address=nullptr;check(cudaHostGetDevicePointer(&address,reply.p,0));
            std::vector<int> views,after;
            for(size_t i=0;i<winners.size();i++){
                int page=winners[i];
                after.push_back(program.writers.at(page));
                views.push_back(program.map_cpu(owner.device,page,static_cast<Best *>(address)+i));
            }
            key=Readout::join(key.cc,owner.device,int(winners.size()));
            views.push_back(bind(bounds,Dynamic::None,"vocab.cuts"));
            int result=-1;
            if(publish){
                void *view=nullptr;check(cudaHostGetDevicePointer(&view,selected.p,0));
                result=program.map_cpu(owner.device,out,view);
            }else result=cursor?recurrent_vote:bind(voted,Dynamic::Token,"vocab.selection");
            program.add(join,key,db.bind(key),std::move(views),{result},-1,std::move(after));
            if(publish)program.writers[out]=program.writers.at(result);
            else add(join,shape(Op::TransferOut,sizeof(int),1,0),{result},out);
            capture(join_votes,join,owner);
        }else program.add(join,key,db.bind(key),std::move(winners),{out},-1,{},false);
    }
public:
    WordPlan(FileBank &file,const std::vector<Device> &cards,const Request &req,const Lane &origin,
             Registry &registry,const char *path,const LayoutPlan *layout=nullptr,size_t copies=1,bool pre_normalized=false,int *first_position=nullptr):h(file.spec().hidden),r(req),owner(origin),db(registry),tuning(path),normalized_by_model(pre_normalized){
        const int n=int(cards.size());
        require(n>=1 && n<=r.vocab && cards.front().id==owner.device,"vocabulary devices");
        embed.reserve(owner.device,2ull*r.vocab*h);file.put_range("embedding",Scalar::F16,embed.bytes,0,embed);
        if(!normalized_by_model){
            gamma.reserve(owner.device,4ull*h);file.put_tensor("vocab_norm",Scalar::F32,gamma);
            normalized.reserve(owner.device,4ull*h);
        }
        host.reserve(-1,4ull*h);
        if(on_device && !publish)voted.reserve(owner.device,sizeof(int));
        reply.reserve(-1,n*sizeof(Best),on_device);
        cursor=first_position;
        if(cursor){
            require(on_device && !publish && !pre_normalized && !r.prompt.empty(),"incorrect resident input mode");
            ordinal.reserve(owner.device,r.prompt.size()*sizeof(int));
            ordinal.put(r.prompt.data(),ordinal.bytes);
        }else{
            token.reserve(-1,sizeof(int));ordinal.reserve(owner.device,sizeof(int));
        }
        selected.reserve(-1,sizeof(int),publish);
        const auto cuts=boundaries(cards,layout,copies);
        if(on_device){
            bounds.reserve(owner.device,sizeof(int)*cuts.size());
            bounds.put(cuts.data(),bounds.bytes);
        }
        for(int i=0;i<n;i++){
            int begin=cuts[i],end=cuts[i+1];
            shards.emplace_back(std::make_unique<Shard>(cards[i],begin,end-begin,h,file,r.vocab,publish));
        }
        owner.select();
    }
    const half *embedding_table()const{return embed.get<half>();}
    void input(int id,float *out){
        require(id>=0 && id<r.vocab,"token outside input vocabulary");
        owner.select();
        if(!first)bind_input(out);
        require(out==first,"first residual binding changed");
        if(!cursor)*token.get<int>()=id;
        run(lookup,owner);
    }
    StepPlan readout;
    void broadcast(Submit q){
        q.select(owner);
        if(!normalized_by_model || shards.size()>1)run(finish,owner,q);
        q.publish(owner);
    }
    void votes(Submit q){
        for(auto &part:shards){
            q.select(part->lane);
            if(!part->graph.wait_in_graph)q.wait(part->lane,owner);
            run(part->graph,part->lane,q);
            if(on_device && !part->graph.event_in_graph)q.publish(part->lane);
        }
        if(on_device){
            q.select(owner);
            for(auto &p:shards)q.wait(owner,p->lane);
            run(join_votes,owner,q);
        }
    }
    int predict(const float *x){
        if(!last){
            // The first real row supplies any calibration samples. Compile
            // only after those choices and all shard graphs are committed.
            owner.select();bind_final(x);broadcast({});bind_shards();votes({});
            readout.compile([&](StepPlan &s){broadcast({&s});votes({&s});});
        }else{
            require(last==x,"last residual binding changed");
            if(readout.ready)readout.run();
            else {broadcast({});votes({});}
        }
        if(on_device){
            check(cudaStreamSynchronize(owner.stream));
            int pick=*selected.get<int>();require(pick>=0 && pick<r.vocab,"invalid vocabulary vote");
            return pick;
        }
        const auto &join=program.ops.back();
        Best winner{-FLT_MAX,INT_MAX};
        for(size_t i=0;i<shards.size();i++){
            const auto &p=*shards[i];
            p.lane.select();check(cudaStreamSynchronize(p.lane.stream));
            const auto item=*static_cast<Best *>(program.buffers.at(join.input.at(i)).address);
            require(item.index>=p.first && item.index<p.first+p.rows && std::isfinite(item.value),"invalid vocabulary vote");
            winner=better(winner,item);
        }
        owner.select();
        *static_cast<int *>(program.buffers.at(join.output.front()).address)=winner.index;
        return *selected.get<int>();
    }
    void dump(std::ostream &out)const{
        if(std::getenv("P60_BALANCE_HEAD"))
            out<<"head_cost samples="<<samples<<" active="<<balanced<<" reference_us="<<reference_us
               <<" estimate_us="<<estimate_us<<"\n";
        out<<"word_plan vocab="<<r.vocab<<" hidden="<<h<<" shards="<<shards.size()<<" tie=lower_id\n";
        for(auto &s:shards)out<<"vocab device="<<s->lane.device<<" first="<<s->first<<" count="<<s->rows<<"\n";
        out<<"vocabulary_vote mode="<<(on_device?"owner":"host")<<" entries="<<shards.size()
           <<" direct="<<publish<<" cpu_bytes="<<reply.bytes<<" tile="<<(on_device?Readout::tile():0)<<" fused="<<Readout::compact()<<"\n";
        readout.dump(out,"vocabulary");
        program.dump(out);
    }
};
}} // namespace p60::language
