#pragma once
#include "p60_sink_gqa.cuh"
#include "p60_trees.cuh"
#include "p60_group_history.cuh"
#include <type_traits>
namespace p60 { namespace attention {
// Process exactly the known input tokens. A rolling cache uses a device
// staging page containing its last window-1 keys plus the current panel.
// A full cache needs no copy. Pair-packed and planar decode have the same
// dimensions and FP16 precision.
struct Prefix {
    float *qkv,*out;
    const float *frequency,*sink;
    half *keys,*values;
    half *ring_k,*ring_v;
    int count,position,before,window,stride,heads,groups,capacity;
    bool paired;
    float gain,scale;
    // A rolling layer uses ring_k/v for its window. A full layer with
    // resident.count != 0 borrows those pointers for its home KV shard.
    GroupHistory resident{};
};
template<bool Restore>
static __global__ void ring(Prefix p){
    const int g=blockIdx.y;
    const int retained=min(p.count,p.capacity);
    const int n=Restore?retained:p.before;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*8)return;
    const int index=i/8,l=i%8;
    const int off=Restore?p.before+p.count-retained:0;
    const int pos=p.position-p.before+off+index;
    int a=(g*p.stride+off+index)*8+l,b=(g*p.capacity+pos%p.capacity)*8+l;
    auto *k=reinterpret_cast<uint4*>(p.keys),*v=reinterpret_cast<uint4*>(p.values);
    auto *rk=reinterpret_cast<uint4*>(p.ring_k),*rv=reinterpret_cast<uint4*>(p.ring_v);
    if constexpr(Restore){rk[b]=k[a];rv[b]=v[a];}
    else{k[a]=rk[b];v[a]=rv[b];}
}
static __global__ void rotate_prefix(Prefix p){
    int i=blockIdx.x*blockDim.x+threadIdx.x,head=i>>5,l=i&31,idx=blockIdx.y;
    if(head>=p.heads+p.groups)return;
    float sn,cs;
    sincosf(p.frequency[l]*(p.position+idx),&sn,&cs);sn*=p.gain;cs*=p.gain;
    auto *r=p.qkv+(idx*(p.heads+2*p.groups)+head)*64;
    const float a=r[l],b=r[l+32];
    float lo=a*cs-b*sn,hi=b*cs+a*sn;
    if(head<p.heads){
        r[l]=lo;r[l+32]=hi;
    }else{
        const size_t row=(size_t(head-p.heads)*p.stride+p.before+idx);
        const float *v=r+p.groups*64;
        if(p.paired){
            reinterpret_cast<half2*>(p.keys)[row*32+l]=__floats2half2_rn(lo,hi);
            reinterpret_cast<half2*>(p.values)[row*32+l]=__floats2half2_rn(v[l],v[l+32]);
        }else{
            p.keys[row*64+l]=__float2half_rn(lo);p.keys[row*64+l+32]=__float2half_rn(hi);
            p.values[row*64+l]=__float2half_rn(v[l]);p.values[row*64+l+32]=__float2half_rn(v[l+32]);
        }
    }
}
template<bool Paired>
static __device__ __forceinline__ float2 pair_dim(const half *x,int row,int lane){
    if constexpr(Paired)return __half22float2(reinterpret_cast<const half2*>(x)[row*32+lane]);
    return make_float2(__half2float(x[row*64+lane]),__half2float(x[row*64+32+lane]));
}
// 4 adjacent prompt positions x 8 GQA queries share a 32-key tile.
// A warp or half-warp owns 4 softmax rows. All accumulators and exponentials are
// FP32. The sink is an initial virtual key whose value vector is zero.
// On Pascal, keep the incoming tile compressed as FP16 pairs in
// registers until the preceding FP32 dot products and values retire.
// No shared double-buffer or extra KV representation is needed.
struct NextRows {
    half2 keys[8],values[8];
    __device__ __forceinline__ void issue(Prefix p,int g,int pos,int end){
        const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
        #pragma unroll
        for(int j=0;j<8;++j){
            const int r=pos+j*4+warp;
            if(r<end){
                const size_t i=(size_t(g)*p.stride+r)*32+lane;
                keys[j]=__ldg(reinterpret_cast<const half2*>(p.keys)+i);
                values[j]=__ldg(reinterpret_cast<const half2*>(p.values)+i);
            }
        }
    }
};
template<bool Exchange,bool Wide,bool Reuse=false>struct PrefixWorkspace {
    float query[4][8][65],keys[64][33],values[32][64],prob[Wide?1:4][Wide?1:8][Wide?1:32];
};
// A 16-lane subgroup distributes four 64-wide queries and 32 weights
// through its own registers. Only K and V are shared between warps.
// XOR of the row and coordinate preserves conflict-free writes in 16 KiB.
template<>struct PrefixWorkspace<true,false> {float keys[64][32],values[32][64];};
// The FP32 key and value live ranges are disjoint. Load the original
// value bits while loading K, and convert them only after the last warp
// has finished its ordered dot products. Use the original shared query
// and probability layouts; no reduction or rounding change.
template<>struct PrefixWorkspace<false,false,true> {
    // Consecutive half warps used to write separate heads at stride
    // 32 into the same 16 banks. Split by key half instead. Each
    // group of 16 now reads one broadcast in its own half-bank.
    float query[4][8][65],prob[4][2][128];
    union {float keys[64][33];float values[32][64];};
};
// Two 8 KiB regions. Store Q once, alias K/V only after the
// CTA barrier and pass normalized weights through 16-lane exchange.
// Head and column XOR make the two 16-lane reads hit distinct banks.
struct SmallPrefixWorkspace {
    float query[4][8][64];
    union {float keys[64][32];float values[32][64];};
};
static_assert(sizeof(SmallPrefixWorkspace)==16384);
// All four queries need the same coordinate and the same sequence
// index at every dot product. Pack across queries, not across keys.
// An extra vector column keeps the two half-warp broadcasts distinct.
// Values retain paired columns (c,c+32), re-ordered in registers only.
struct VectorPrefixWorkspace {
    float4 query[8][65],prob[2][8][17];
    union {float keys[64][33];float2 values[32][32];};
};
inline bool vector_workspace(){
    static const bool requested=[]{
        auto *v=std::getenv("P60_TENSOR_VECTOR_CONTEXT");return v && std::atoi(v)>0;
    }();
    return requested;
}
inline bool wide_loads(){
    static const bool enabled=[]{
        auto *v=std::getenv("P60_TENSOR_WIDE_LOADS");return v && std::atoi(v)>0;
    }();
    return enabled;
}
// A writer takes a whole aligned uint4 of half2 pairs from one
// position. Rows separated by 16 positions are handled by the same
// lane. Transpose four adjacent pairs into the original shared K
// tile. For V, stagger two neighboring rows across the 16 float2
// bank pairs. Both output halves read each logical column once.
static __device__ __forceinline__ int value_col(int d,int k){
    const int hi=d>>4;
    return ((d>>2)&3) | (((d&3)^hi^((k&1)<<1))<<2) | (d&16);
}
template<bool Paired,bool Wide=false,bool Ahead=false,bool Exchange=false,bool Reuse=false,bool Small=false,bool Vector=false,bool Bundled=false>
static __global__ __launch_bounds__((Wide?256:128),(Small?4:Reuse?3:2)) void online_prefix(Prefix p){
    constexpr int Width=Wide?32:16,Warps=Width/4,Out=64/Width;
    static_assert(!Exchange || (!Wide && !Ahead),"subgroup query layout");
    static_assert(!Reuse || (!Wide && !Exchange && !Ahead),"incompatible KV workspace");
    static_assert(!Small || Reuse);
    static_assert(!Vector || (Reuse && !Small && !Wide));
    static_assert(!Bundled || (Paired && Vector));
    using Normal=std::conditional_t<Small,SmallPrefixWorkspace,PrefixWorkspace<Exchange,Wide,Reuse>>;
    using Space=std::conditional_t<Vector,VectorPrefixWorkspace,Normal>;
    __shared__ Space tile;
    float fragments[4][4];
    int t=threadIdx.x,lane=t&31,c=t%Width,r=t/Width,base=blockIdx.x*4,g=blockIdx.y;
    // Resolve once per CTA before scanning. All lanes see the same
    // physical group. The query and attention sink keep their logical id.
    const auto slot=p.resident.at(g);
    const int kg=slot.index;
    if(slot.local){
        p.keys=p.ring_k;p.values=p.ring_v;p.stride=p.capacity;
    }
    const int first=p.window?max(0,p.before+base+1-p.window):0;
    const int end=p.before+min(p.count,base+4);
    static_assert(!Ahead || (Paired && !Wide),"unsupported attention pipeline");
    NextRows stage;
    if constexpr(Ahead)stage.issue(p,kg,first,end);
    float z[4][Out]={},hi[4],weight[4];
    #pragma unroll
    for(int a=0;a<4;++a){
        hi[a]=p.sink[g*8+r];weight[a]=1.f;
    }
    if constexpr(Vector){
        for(int h=t/64;h<8;h+=2){
            const int d=t&63;
            float q[4];
            #pragma unroll
            for(int j=0;j<4;++j){
                const int i=((base+j)*(p.heads+2*p.groups)+g*8+h)*64+d;
                q[j]=base+j<p.count?p.qkv[i]:0.f;
            }
            tile.query[h][d]=make_float4(q[0],q[1],q[2],q[3]);
        }
    }else if constexpr(Exchange){
        #pragma unroll
        for(int j=0;j<4;++j){
            #pragma unroll
            for(int k=0;k<4;++k){
                const int row=(base+j)*(p.heads+2*p.groups)+g*8+r;
                fragments[j][k]=base+j<p.count?p.qkv[row*64+c+16*k]:0.f;
            }
        }
    }else for(int q=t/64;q<32;q+=Warps/2){
        int token=base+(q>>3),head=g*8+(q&7),d=t&63;
        tile.query[q>>3][q&7][Small?(d^(q&7)):d]=token<p.count?p.qkv[(token*(p.heads+2*p.groups)+head)*64+d]:0;
    }
    for(int pos=first;pos<end;pos+=32){
        half2 retained[32/Warps];
        uint4 pending[2];
        if constexpr(Bundled){
            const int x=t&7;
            #pragma unroll
            for(int j=0;j<2;j++){
                int k=16*j+(t>>3);
                const int addr=(kg*p.stride+pos+k)*8+x;
                const uint4 a=pos+k<end?__ldg(reinterpret_cast<const uint4*>(p.keys)+addr):make_uint4(0,0,0,0);
                pending[j]=pos+k<end?__ldg(reinterpret_cast<const uint4*>(p.values)+addr):make_uint4(0,0,0,0);
                const unsigned raw[4]={a.x,a.y,a.z,a.w};
                #pragma unroll
                for(int f=0;f<4;f++){
                    const float2 key=p60::fast::to_floats(raw[f]);
                    tile.keys[4*x+f][k]=key.x;tile.keys[4*x+f+32][k]=key.y;
                }
            }
        }else{
        #pragma unroll
        for(int j=0;j<32/Warps;++j){
            int k=j*Warps+(t>>5),index=(kg*p.stride+pos+k);
            float2 key{},value{};
            if constexpr(Reuse)retained[j]=__float2half2_rn(0.f);
            if(pos+k<end){
                if constexpr(Ahead){
                    key=__half22float2(stage.keys[j]);value=__half22float2(stage.values[j]);
                }else{
                    key=pair_dim<Paired>(p.keys,index,lane);
                    if constexpr(Reuse){
                        if constexpr(Paired)retained[j]=reinterpret_cast<const half2*>(p.values)[index*32+lane];
                        else retained[j]=__halves2half2(p.values[index*64+lane],p.values[index*64+lane+32]);
                    }else value=pair_dim<Paired>(p.values,index,lane);
                }
            }
            const int col=(Exchange || Small)?(k^lane):k;
            tile.keys[lane][col]=key.x;tile.keys[lane+32][col]=key.y;
            if constexpr(!Reuse){tile.values[k][lane]=value.x;tile.values[k][lane+32]=value.y;}
        }
        }
        __syncthreads();
        if constexpr(Ahead)stage.issue(p,kg,pos+32,end);
        float d0[4]={},d1[4]={};
        if constexpr(Exchange){
            #pragma unroll
            for(int m=0;m<4;++m){
                #pragma unroll 8
                for(int k=0;k<16;++k){
                    const int dim=16*m+k,swizzle=dim&31;
                    const float a=tile.keys[dim][c^swizzle],b=tile.keys[dim][(c+16)^swizzle];
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        float q=__shfl_sync(0xffffffffu,fragments[j][m],k,16);
                        d0[j]=__fmaf_rn(q,a,d0[j]);d1[j]=__fmaf_rn(q,b,d1[j]);
                    }
                }
            }
        }else{
        #pragma unroll 8
        for(int k=0;k<64;k++){
            const int offset=Small?(k&31):0;
            float a=tile.keys[k][c^offset],b=0;if constexpr(!Wide)b=tile.keys[k][(c+16)^offset];
            float4 q4;
            if constexpr(Vector)q4=tile.query[r][k];
            #pragma unroll
            for(int j=0;j<4;++j){
                float q;
                if constexpr(Vector)q=j==0?q4.x:j==1?q4.y:j==2?q4.z:q4.w;
                else q=tile.query[j][r][Small?(k^r):k];
                d0[j]=__fmaf_rn(q,a,d0[j]);if constexpr(!Wide)d1[j]=__fmaf_rn(q,b,d1[j]);
            }
        }
        }
        if constexpr(Reuse){
            __syncthreads();
            if constexpr(Bundled){
                #pragma unroll
                for(int j=0;j<2;j++){
                    const int k=16*j+(t>>3),x=4*(t&7);
                    const auto a=pending[j];
                    const unsigned raw[4]={a.x,a.y,a.z,a.w};
                    #pragma unroll
                    for(int f=0;f<4;f++)
                        tile.values[k][value_col(x+f,k)]=p60::fast::to_floats(raw[f]);
                }
            }else{
            #pragma unroll
            for(int j=0;j<32/Warps;++j){
                int k=j*Warps+(t>>5);
                const auto v=__half22float2(retained[j]);
                if constexpr(Vector)tile.values[k][lane]=v;
                else {tile.values[k][lane]=v.x;tile.values[k][lane+32]=v.y;}
            }
            }
        }
        #pragma unroll
        for(int j=0;j<4;++j){
            int last=p.before+base+j,low=p.window?max(0,last+1-p.window):0;
            int left=pos+c,right=left+16;
            float a=(left>=low && left<=last && left<end)?d0[j]*p.scale:-CUDART_INF_F;
            float b=-CUDART_INF_F;
            if constexpr(!Wide)b=(right>=low && right<=last && right<end)?d1[j]*p.scale:-CUDART_INF_F;
            else b=__shfl_xor_sync(0xffffffffu,a,16);
            float mx=fmaxf(a,b);
            #pragma unroll
            for(int u=8;u;u>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,u,16));
            mx=fmaxf(mx,hi[j]);
            float alpha=__expf(hi[j]-mx);
            float left_w=__expf(a-mx),right_w;
            if constexpr(Wide)right_w=__shfl_xor_sync(0xffffffffu,left_w,16);
            else right_w=__expf(b-mx);
            float mass=left_w+right_w;
            #pragma unroll
            for(int u=8;u;u>>=1)mass+=__shfl_xor_sync(0xffffffffu,mass,u,16);
            hi[j]=mx;weight[j]=weight[j]*alpha+mass;
            if constexpr(Wide)d0[j]=left_w;
            else if constexpr(Exchange || Small || Vector){d0[j]=left_w;d1[j]=right_w;}
            else if constexpr(Reuse){tile.prob[j][0][t]=left_w;tile.prob[j][1][t]=right_w;}
            else {tile.prob[j][r][c]=left_w;tile.prob[j][r][c+16]=right_w;}
            #pragma unroll
            for(int v=0;v<Out;++v)z[j][v]*=alpha;
        }
        if constexpr(Vector){
            tile.prob[0][r][c]=make_float4(d0[0],d0[1],d0[2],d0[3]);
            tile.prob[1][r][c]=make_float4(d1[0],d1[1],d1[2],d1[3]);
        }
        if constexpr(Reuse)__syncthreads();
        else if constexpr(!Wide && !Exchange)__syncwarp();
        #pragma unroll 8
        for(int k=0;k<32;k++){
            float v[Out],a[4];
            if constexpr(Vector){
                const int d=Bundled?value_col(c,k):c;
                const float2 first=tile.values[k][d],second=tile.values[k][Bundled?(d^20):(c+16)];
                v[0]=first.x;v[1]=second.x;v[2]=first.y;v[3]=second.y;
                const float4 q=tile.prob[k>>4][r][k&15];
                a[0]=q.x;a[1]=q.y;a[2]=q.z;a[3]=q.w;
            }else{
            #pragma unroll
            for(int j=0;j<Out;++j)v[j]=tile.values[k][c+Width*j];
            #pragma unroll
            for(int j=0;j<4;++j){
                if constexpr(Wide)a[j]=__shfl_sync(0xffffffffu,d0[j],k);
                else if constexpr(Exchange || Small)a[j]=__shfl_sync(0xffffffffu,k<16?d0[j]:d1[j],k&15,16);
                else if constexpr(Reuse)a[j]=tile.prob[j][k>>4][(t&~15)+(k&15)];
                else a[j]=tile.prob[j][r][k];
            }
            }
            #pragma unroll
            for(int j=0;j<4;++j){
                #pragma unroll
                for(int u=0;u<Out;++u)z[j][u]=__fmaf_rn(a[j],v[u],z[j][u]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<4;++j)if(base+j<p.count){
        int offset=((base+j)*p.heads+g*8+r)*64+c;
        #pragma unroll
        for(int u=0;u<Out;++u)p.out[offset+u*Width]=z[j][u]/weight[j];
    }
}
// Only the write to the persistent cache is live. K,V are already
// contiguous at the tail of the weight and bias matrices. With zero
// query heads rotate_prefix addresses their compact output directly.
inline void append(Prefix p,cudaStream_t st){
    require(p.groups>0 && p.count>0 && p.before+p.count<=p.stride,"prefix KV span");
    p.heads=0;
    rotate_prefix<<<dim3((p.groups+3)/4,p.count),128,0,st>>>(p);
    if(p.window)ring<true><<<dim3((8*std::min(p.count,p.capacity)+127)/128,p.groups),128,0,st>>>(p);
}
// Number of causal positions in one full resident grid for this KV
// partition. A warm front uses a full wave before scheduling its return.
inline int wave_rows(int device,int groups,bool paired,bool reuse=false,bool small=false){
    check(cudaSetDevice(device));
    int sm=0,resident=0;
    check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device));
    auto f=paired?online_prefix<true>:online_prefix<false>;
    if(small)f=paired?online_prefix<true,false,false,false,true,true>:online_prefix<false,false,false,false,true,true>;
    else if(reuse && paired && vector_workspace() && wide_loads())f=online_prefix<true,false,false,false,true,false,true,true>;
    else if(reuse && vector_workspace())f=paired?online_prefix<true,false,false,false,true,false,true>:online_prefix<false,false,false,false,true,false,true>;
    else if(reuse)f=paired?online_prefix<true,false,false,false,true>:online_prefix<false,false,false,false,true>;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,f,128,0));
    require(resident>0 && groups>0,"causal wave unavailable");
    return std::max(4,4*(sm*resident/groups));
}
inline void attend_ready(Prefix p,cudaStream_t st,bool warp=false,bool ahead=false,bool exchange=false,bool reuse=false,bool small=false){
    dim3 blocks((p.count+3)/4,p.groups);
    if(small && !p.window){
        require(reuse && !ahead && !warp && !exchange,"compact full-attention policy");
        if(p.paired)online_prefix<true,false,false,false,true,true><<<blocks,128,0,st>>>(p);
        else online_prefix<false,false,false,false,true,true><<<blocks,128,0,st>>>(p);
    }else if(reuse && !p.window){
        require(!ahead && !warp && !exchange,"one full-attention tile policy");
        if(vector_workspace()){
            if(p.paired && wide_loads())online_prefix<true,false,false,false,true,false,true,true><<<blocks,128,0,st>>>(p);
            else if(p.paired)online_prefix<true,false,false,false,true,false,true><<<blocks,128,0,st>>>(p);
            else online_prefix<false,false,false,false,true,false,true><<<blocks,128,0,st>>>(p);
        }else if(p.paired)online_prefix<true,false,false,false,true><<<blocks,128,0,st>>>(p);
        else online_prefix<false,false,false,false,true><<<blocks,128,0,st>>>(p);
    }else if(exchange && !p.window){
        require(!ahead && !warp,"one full-attention tile policy");
        if(p.paired)online_prefix<true,false,false,true><<<blocks,128,0,st>>>(p);
        else online_prefix<false,false,false,true><<<blocks,128,0,st>>>(p);
    }else if(ahead && !p.window){
        require(p.paired && !warp,"prefetch expects paired KV and half warps");
        online_prefix<true,false,true><<<blocks,128,0,st>>>(p);
    }else if(warp && !p.window){
        if(p.paired)online_prefix<true,true><<<blocks,256,0,st>>>(p);
        else online_prefix<false,true><<<blocks,256,0,st>>>(p);
    }else if(p.paired)online_prefix<true><<<blocks,128,0,st>>>(p);
    else online_prefix<false><<<blocks,128,0,st>>>(p);
}
inline void prefill(Prefix p,cudaStream_t st,bool warp=false,bool ahead=false,bool exchange=false,bool reuse=false,bool small=false){
    require(p.groups*8==p.heads && p.count>0 && p.stride>=p.before+p.count,"GQA input tile");
    if(p.window && p.before)ring<false><<<dim3((8*p.before+127)/128,p.groups),128,0,st>>>(p);
    rotate_prefix<<<dim3((p.heads+p.groups+3)/4,p.count),128,0,st>>>(p);
    attend_ready(p,st,warp,ahead,exchange,reuse,small);
    if(p.window)ring<true><<<dim3((8*std::min(p.count,p.capacity)+127)/128,p.groups),128,0,st>>>(p);
}
}} // p60::attention

