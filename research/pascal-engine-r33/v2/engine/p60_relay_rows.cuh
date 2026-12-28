#pragma once
#include "p60_runtime.cuh"
namespace p60 { namespace relay {
// Partition by output coordinates, not by contributing device. Each GPU
// visits every input in the same order. A PCIe transfer carries actual FP32
// partials to pinned CPU pages, never a peer-device mapping.
// Select once during placement. The same result prices the temporary
// storage and selects the transfer protocol on the live prompt path.
struct FoldPlan {
    int team=0;
    bool upload=false,local=false,retain=false,keep=false,duplex=false;
    static bool can_own_rows(int count,int batch,int sources,int front,int width,int ranks){
        const int rows=std::min(batch,count-1);
        return rows>0 && sources>1 && sources<=16 && front==sources && width%4==0 &&
               ((rows+sources-1)/sources)*sources<=ranks*rows;
    }
    size_t staging(int sources,size_t bytes)const{
        return upload?bytes*(sources-1):0;
    }
    // Independent root ports transfer concurrently, but a switch
    // sharing one upstream port must carry all of its children's
    // traffic. For each transfer phase price the largest such load.
    static double phase_us(const std::vector<Device> &cards,int members,double main,double peer){
        double longest=0.;
        for(int j=0;j<members;++j){
            const auto &d=cards[j];
            const double bytes=j?peer:main;
            double rate=d.link_bytes_us>0.?d.link_bytes_us:std::max(1.,d.host_bytes_us);
            longest=std::max(longest,bytes/rate);
            if(d.root<0 || !d.root_bytes_us)continue;
            double total=0.;
            for(int z=0;z<members;++z)if(d.root==cards[z].root)total+=z?peer:main;
            longest=std::max(longest,total/d.root_bytes_us);
        }
        return longest;
    }
    // Estimate demand on the busiest PCIe endpoint of each ordered
    // stage. H2D and D2H uses occur on opposite sides of the compute
    // and join, so account for both. The hub publishes once, then
    // receives every non-local partial. With row ownership no single
    // device reads the full set. Ranks still cross the host page.
    double row_transfer_us(const std::vector<Device> &cards,int members,
                           size_t width,size_t metadata)const{
        if(members<=1)return 0;
        const double row=double(width),incoming=row+metadata;
        auto phase=[&](double main,double peer){return phase_us(cards,members,main,peer);};
        if(local){
            const double share=1./members;
            const double upload=incoming-(keep?row*share:0.);
            const double publish=incoming*share;
            const double reply=duplex?row:2.*row*(retain?1.-share:1.);
            return phase(publish,publish)+phase(upload,upload)+phase(reply,reply);
        }
        return phase(incoming,0.)+phase(0.,incoming)+phase(0.,row)+phase((members-1)*row,0.);
    }
    static FoldPlan choose(int count,int batch,int sources,int front,int width,int ranks,bool gp100,
                           bool automatic,bool copy,int gather,bool local=false,bool retain=false,bool keep=false,bool overlap=false){
        if(local)return {sources,false,true,retain,keep,overlap};
        // Both attention and experts must send the same rows. Retain
        // partials only if every sender can also own a non-trivial piece.
        // The old physical-ID-independent fast path is one such shape.
        if(automatic && gp100 && ranks>=2 && sources>=3 &&
                can_own_rows(count,batch,sources,front,width,ranks) &&
                std::min(batch,count-1)>=32*sources)
            return {sources,false,true,true,true,true};
        return {gather,copy};
    }
};
struct Gather {
    const float4 *partials=nullptr;
    float4 *combined=nullptr;
    void bind(void *source,void *destination){
        float4 *base=nullptr;
        check(cudaHostGetDevicePointer(&base,source,0));
        check(cudaHostGetDevicePointer(&combined,destination,0));
        partials=base;
    }
};
template<int Max,bool Staged=false,bool Retain=false>
static __global__ void ordered_rows(Gather page,const float4 *local,int stride,int cards,int index,
                                   int first,int last,const float4 *bias=nullptr,int width=0){
    int i=first+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=last)return;
    float4 values[Max];
    #pragma unroll
    for(int j=0;j<Max;++j)if(j<cards){
        if constexpr(Retain)values[j]=j==index?local[i]:page.partials[j*stride+i];
        else values[j]=Staged?page.partials[j*stride+i]:(j==index?local[i]:__ldcv(page.partials+j*stride+i));
    }
    float4 result=values[0];
    #pragma unroll
    for(int j=1;j<Max;++j)if(j<cards){
        const float4 a=values[j];
        result.x+=a.x;result.y+=a.y;result.z+=a.z;result.w+=a.w;
    }
    if constexpr(Retain){
        if(bias){
            const float4 a=bias[i%width];
            result.x+=a.x;result.y+=a.y;result.z+=a.z;result.w+=a.w;
        }
        const float4 x=page.combined[i];
        result=make_float4(x.x+result.x,x.y+result.y,x.z+result.z,x.w+result.w);
    }
    page.combined[i]=result;
}
// Split output coordinates across receiver GPUs, preserving the source
// order in every lane. Each rectangular copy is H2D from one pinned
// allocation. The final D2H spans are disjoint and cover only active rows.
// Receiver storage borrows the retired per-rank workspace of this phase.
template<class Workers>
inline void collect_stripes(Workers &work,Storage &partials,Storage &page,int count,int requested,
                            int items,int stride){
    auto &main=*work[0];
    require(items>0 && stride>=items && count>1 && count<=16 && requested>0 &&
            partials.bytes>=sizeof(float4)*size_t(count)*stride &&
            page.bytes>=sizeof(float4)*size_t(items),"invalid striped collection");
    // Four-rank scratch covers at most four input spans. Grow the receiver
    // team when a remainder makes the largest span wider than that.
    int n=std::min(count,requested);
    while(n<count && size_t(div_up(items,n))*count*sizeof(float4)>main.partial.bytes)++n;
    main.lane.publish();
    for(int j=0;j<n;++j){
        auto &w=*work[j];
        const auto part=RowRange::tile(items,j,n);
        int begin=part.start,width=part.size;
        size_t bytes=size_t(width)*sizeof(float4);
        require(width>0 && w.partial.bytes>=bytes*count,"short DMA workspace");
        if(j){w.lane.select();w.lane.wait(main.lane);}
        auto st=w.lane.stream;
        auto *dst=w.sum.template get<float4>()+begin;
        check(cudaMemcpy2DAsync(w.partial.p,bytes,partials.get<float4>()+begin,
              sizeof(float4)*size_t(stride),bytes,count,cudaMemcpyHostToDevice,st));
        Gather g{w.partial.template get<float4>(),dst};
        ordered_rows<16,true><<<div_up(width,128),128,0,st>>>(g,nullptr,width,count,j,0,width);
        if(j){
            check(cudaMemcpyAsync(page.get<float4>()+begin,dst,bytes,cudaMemcpyDeviceToHost,st));
            w.lane.publish();
        }
    }
    main.lane.select();
    for(int j=1;j<n;++j)main.lane.wait(work[j]->lane);
    if(n>1){
        int first=items/n;
        check(cudaMemcpyAsync(main.sum.template get<float4>()+first,page.get<float4>()+first,
                        sizeof(float4)*size_t(items-first),cudaMemcpyHostToDevice,main.lane.stream));
    }
}
// A full row belongs to the same GPU for every stage of one input tile.
// Only local residuals survive a stage. All contributions are reduced in
// source order. Host pages are reusable after the matching stream waits.
struct OwnedRows {
    struct Part {int first,rows;size_t offset,bytes;};
    int count=0,stride=0;
    size_t step=0;
    std::vector<Part> parts;
    void compile(int n,int batch,int rows,int h){
        if(count==rows)return;
        require(n>1 && n<=16 && h%4==0 && rows>0 && rows<=batch,"token split shape");
        count=rows;stride=batch*h/4;step=h*4ull;parts.clear();
        for(int i=0;i<n;++i){
            auto r=RowRange::tile(rows,i,n);
            parts.push_back({r.start,r.size,r.start*step,r.size*step});
        }
    }
    template<class Group>static void collect(Group &work){
        auto &root=work.front()->lane;
        root.select();
        for(size_t j=1;j<work.size();++j)root.wait(work[j]->lane);
    }
    template<class Group>void seed(Group &work,Storage &host)const{
        auto &root=*work.front();
        const size_t start=parts[0].bytes;
        // The first projection is the only full hidden state. The CPU is
        // only a transfer page. No embedding or expert lookup runs there.
        check(cudaMemcpyAsync(host.p,root.hidden.template get<char>(start),count*step-start,
                             cudaMemcpyDeviceToHost,root.lane.stream));
        root.lane.publish();
        for(size_t j=1;j<work.size();++j){
            auto &w=*work[j];const auto &p=parts[j];
            if(!p.rows)continue;
            w.lane.select();w.lane.wait(root.lane);
            check(cudaMemcpyAsync(w.hidden.p,host.get<char>(p.offset-start),p.bytes,
                                 cudaMemcpyHostToDevice,w.lane.stream));
        }
        root.lane.select();
    }
    // Each sender fills a disjoint token interval. All devices, including
    // the first, receive the complete activation page in the same layout.
    template<class Group,class Prepare>
    void publish(Group &work,Storage &host,size_t rank_bytes,bool keep,Prepare prepare)const{
        for(size_t j=0;j<work.size();++j){
            auto &w=*work[j];const auto &p=parts[j];
            w.lane.select();
            if(p.rows){
                const auto start=keep?p.offset:0;
                prepare(j,p.rows,start);
                check(cudaMemcpyAsync(host.get<char>(p.offset),w.packet.template get<char>(start),p.bytes,
                                      cudaMemcpyDeviceToHost,w.lane.stream));
                if(rank_bytes)check(cudaMemcpyAsync(host.get<char>(count*step+p.first*rank_bytes),
                    w.packet.template get<char>(count*step),p.rows*rank_bytes,cudaMemcpyDeviceToHost,w.lane.stream));
            }
            if(j)w.lane.publish();
        }
        collect(work);
        work.front()->lane.publish();
    }
    // The all-sender join makes the CPU packet immutable here. Skip the
    // local activation interval and keep ranks contiguous at the very end.
    // A zero-row participant still needs every activation and every rank.
    void receive(const Storage &host,Storage &packet,int j,size_t bytes,cudaStream_t st)const{
        const auto &p=parts.at(j);
        const auto end=p.offset+p.bytes;
        if(!p.bytes){check(cudaMemcpyAsync(packet.p,host.p,bytes,cudaMemcpyHostToDevice,st));return;}
        if(p.offset)check(cudaMemcpyAsync(packet.p,host.p,p.offset,cudaMemcpyHostToDevice,st));
        if(bytes>end)check(cudaMemcpyAsync(packet.get<char>(end),host.get<char>(end),bytes-end,cudaMemcpyHostToDevice,st));
    }
    // Each participant retains the contribution to its own hidden rows.
    // Other rows are still transferred via host in the original card order.
    void send(Storage &host,int j,void *src,cudaStream_t st)const{
        auto &p=parts[j];
        const size_t end=p.offset+p.bytes,at=size_t(j)*stride*16;
        if(p.offset)check(cudaMemcpyAsync(host.get<char>(at),src,p.offset,cudaMemcpyDeviceToHost,st));
        if(end<count*step)check(cudaMemcpyAsync(host.get<char>(at+end),static_cast<char*>(src)+end,
                        count*step-end,cudaMemcpyDeviceToHost,st));
    }
    template<class Group,class Finish,class Bias>
    void fold(Group &work,Storage &host,Finish finish,Bias bias,bool retain)const{
        auto &root=work.front()->lane;
        root.publish(); // all input readers and all D2H partials complete
        for(size_t j=0;j<work.size();++j){
            auto &w=*work[j];const auto &p=parts[j];
            if(j){w.lane.select();w.lane.wait(root);}
            if(!p.rows)continue;
            auto st=w.lane.stream;
            require(p.bytes*parts.size()<=w.partial.bytes,"row reduction workspace");
            if(retain){
                auto read=[&](size_t from,size_t n){
                    if(!n)return;
                    check(cudaMemcpy2DAsync(w.partial.template get<char>(from*p.bytes),p.bytes,
                        host.get<char>(size_t(stride)*16*from+p.offset),size_t(stride)*16,p.bytes,n,
                        cudaMemcpyHostToDevice,st));
                };
                read(0,j);read(j+1,parts.size()-j-1);
                Gather g{w.partial.template get<float4>(),w.hidden.template get<float4>()};
                const int extent=int(p.bytes/16);
                ordered_rows<16,true,true><<<div_up(extent,128),128,0,st>>>(
                    g,w.sum.template get<float4>(p.offset),extent,int(parts.size()),j,0,extent,
                    reinterpret_cast<const float4*>(bias(j)),int(step/16));
                continue;
            }
            check(cudaMemcpy2DAsync(w.partial.p,p.bytes,host.get<char>(p.offset),
                size_t(stride)*16,p.bytes,parts.size(),cudaMemcpyHostToDevice,st));
            Gather g{w.partial.template get<float4>(),w.sum.template get<float4>()};
            const int extent=int(p.bytes/16);
            ordered_rows<16,true><<<div_up(extent,128),128,0,st>>>(g,nullptr,extent,int(parts.size()),j,0,extent);
            finish(j,p.rows);
        }
        // Every next publication follows the local fold on its own stream.
        // Its all-sender join prevents the next write to the return page
        // from overtaking a reader. No extra global barrier is needed.
        root.select();
    }
};
static __global__ void add_rows(float *hidden,const float4 *incoming,const float *bias,int width,int n){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n)return;
    float4 a=__ldcv(incoming+t);
    if(bias){
        float4 b=reinterpret_cast<const float4*>(bias)[t%width];
        a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;
    }
    auto *x=reinterpret_cast<float4*>(hidden);
    float4 b=x[t];x[t]=make_float4(b.x+a.x,b.y+a.y,b.z+a.z,b.w+a.w);
}
// Single receiver. Issue all CPU reads before the dependent adds.
// A single decode row has no padding and no repeat of the bias.
// A prompt panel keeps its allocated stride even for a short final tile.
template<int Max,bool Single>
static __global__ void return_vectors(float4 *x,const float4 *own,const float4 *others,
                                    const float4 *bias,int width,int stride,int n,int cards){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 r[Max-1];
    #pragma unroll
    for(int j=1;j<Max;++j)if(j<cards)r[j-1]=__ldcv(others+(j-1)*(Single?width:stride)+i);
    float4 value=own[i],base=x[i];
    #pragma unroll
    for(int j=1;j<Max;++j)if(j<cards){
        float4 z=r[j-1];value.x+=z.x;value.y+=z.y;value.z+=z.z;value.w+=z.w;
    }
    if(bias){
        float4 z=bias[Single?i:i%width];value.x+=z.x;value.y+=z.y;value.z+=z.z;value.w+=z.w;
    }
    x[i]=make_float4(base.x+value.x,base.y+value.y,base.z+value.z,base.w+value.w);
}
template<bool Single>
inline void receive(float *x,const float *own,const float *others,const float *bias,
                    int width,int stride,int rows,int cards,cudaStream_t st){
    constexpr int threads=Single?64:128;
    const int items=rows*(width/4);
    ReturnShape::sources(cards,[&](auto bound){
        return_vectors<decltype(bound)::value,Single><<<div_up(items,threads),threads,0,st>>>(
            reinterpret_cast<float4*>(x),reinterpret_cast<const float4*>(own),
            reinterpret_cast<const float4*>(others),reinterpret_cast<const float4*>(bias),
            width/4,stride/4,items,cards);
    });
}
}} // p60::relay
