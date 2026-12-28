#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "p60_registry.hpp"
#include <math_constants.h>
namespace p60 {
inline void check(cudaError_t e){
    if(e!=cudaSuccess)throw std::runtime_error(std::string("Pascal CUDA: ")+cudaGetErrorString(e));
}
inline int capability(int d){
    int major=0,minor=0;
    check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,d));
    check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,d));
    int cc=10*major+minor;
    require(pascal_cc(cc),"SM60 or SM61 device required");
    return cc;
}
inline int active_capability(){
    int device;check(cudaGetDevice(&device));
    return capability(device);
}
inline void arch60(int d){
    cudaDeviceProp p;check(cudaGetDeviceProperties(&p,d));
    require(10*p.major+p.minor==60,"SM60 device required");
}
// Generic warp order is lane + 32*j. Changing the loading width never changes
// the assignment of products to lanes, contraction or the 16,8,4,2,1 tree.
namespace kernels {
__device__ __forceinline__ float sum32(float x){
    #pragma unroll
    for(int n=16;n;n/=2)x=__fadd_rn(x,__shfl_down_sync(0xffffffffu,x,n));
    return x;
}
__device__ __forceinline__ float max32(float x){
    #pragma unroll
    for(int n=16;n;n/=2)x=fmaxf(x,__shfl_down_sync(0xffffffffu,x,n));
    return x;
}
__device__ __forceinline__ float act(float x,Act a){
    if(a==Act::Silu)return x/(1.f+expf(-x));
    if(a==Act::Relu)return fmaxf(x,0.f);
    return x*0.5f*(1.f+erff(x*0.7071067811865475244f));
}
__device__ __forceinline__ float dot(const half *w,const float *x,int n){
    float z=0;
    for(int j=threadIdx.x&31;j<n;j+=32)z=__fmaf_rn(__half2float(w[j]),x[j],z);
    return sum32(z);
}
template<bool Pair> static __global__ void project(const half *w,const float *x,float *y,int n,int rows,int ld){
    const int lane=threadIdx.x&31;
    const int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(r>=rows)return;
    w+=size_t(ld)*r;
    float z=0;
    if(Pair){
        // Read adjacent FP16s, then restore the scalar lane order with two shuffles.
        // The same FMA sequence as dot() is retained down to the last bit.
        for(int base=0;base<n;base+=64){
            const float2 v=__half22float2(*reinterpret_cast<const half2 *>(w+base+2*lane));
            const int src=(lane>>1);
            const float a=__shfl_sync(0xffffffffu,v.x,src),b=__shfl_sync(0xffffffffu,v.y,src);
            const float c=__shfl_sync(0xffffffffu,v.x,16+src),d=__shfl_sync(0xffffffffu,v.y,16+src);
            z=__fmaf_rn((lane&1)?b:a,x[base+lane],z);
            z=__fmaf_rn((lane&1)?d:c,x[base+32+lane],z);
        }
        z=sum32(z);
    }else z=dot(w,x,n);
    if(!lane)y[r]=z;
}
// The PTX path keeps the scalar lane-stride and sum32 order. Only the
// immutable matrix is streamed. Activation values may be reused by other rows.
__device__ __forceinline__ float stream_weight(const float *p){
    float w;
    asm("ld.global.cs.f32 %0, [%1];":"=f"(w):"l"(p));
    return w;
}
__device__ __forceinline__ float stream_weight(const half *p){
    float w;
    asm("{.reg .b16 h; ld.global.cs.b16 h, [%1]; cvt.f32.f16 %0, h;}":"=f"(w):"l"(p));
    return w;
}
template<class W>
static __global__ void project_stream(const W *__restrict__ w,const float *__restrict__ x,
                                      float *__restrict__ y,int n,int rows,int ld){
    const int lane=threadIdx.x&31,row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=rows)return;
    w+=size_t(ld)*row;
    float acc=0.f;
    int j=lane;
    for(;j+96<n;j+=128){
        float ww[4],xx[4];
        #pragma unroll
        for(int u=0;u<4;++u){ww[u]=stream_weight(w+j+32*u);xx[u]=x[j+32*u];}
        #pragma unroll
        for(int u=0;u<4;++u)asm("fma.rn.f32 %0,%1,%2,%0;":"+f"(acc):"f"(ww[u]),"f"(xx[u]));
    }
    for(;j<n;j+=32)acc=__fmaf_rn(stream_weight(w+j),x[j],acc);
    acc=sum32(acc);
    if(!lane)y[row]=acc;
}
// One warp, two/four output rows, a shared FP32 activation and
// independent FP32 FMA chains. Aligned rows never cross a shard boundary.
template<int Columns,int Rows>
static __global__ __launch_bounds__(256,3) void project_rows(const half *__restrict__ w,
            const float *__restrict__ x,float *__restrict__ y,int count){
    const int lane=threadIdx.x&31;
    const int row=Rows*((blockIdx.x*blockDim.x+threadIdx.x)>>5);
    if(row>=count)return;
    const half *first=w+size_t(row)*Columns+lane;
    float acc[Rows]{};
    #pragma unroll 4
    for(int j=0;j<Columns;j+=32){
        const float activation=__ldg(x+j+lane);
        #pragma unroll
        for(int r=0;r<Rows;r++){
            const float weight=stream_weight(first+Columns*r+j);
            acc[r]=__fmaf_rn(weight,activation,acc[r]);
        }
    }
    #pragma unroll
    for(int delta=16;delta;delta>>=1){
        #pragma unroll
        for(int r=0;r<Rows;r++)
            acc[r]=__fadd_rn(acc[r],__shfl_down_sync(0xffffffffu,acc[r],delta));
    }
    if(!lane){
        #pragma unroll
        for(int r=0;r<Rows;r++)y[row+r]=acc[r];
    }
}
static __global__ void project_float(const float *__restrict__ w,const float *__restrict__ x,
                                           float *__restrict__ y,int n,int rows,int ld){
    const int lane=threadIdx.x&31;
    const int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(r>=rows)return;
    w+=size_t(r)*ld;
    float z=0.f;
    for(int j=lane;j<n;j+=32)z=__fmaf_rn(w[j],x[j],z);
    z=sum32(z);
    if(lane==0)y[r]=z;
}
static __global__ void serial(const half *w,const float *x,float *y,int n,int rows,int ld){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r<rows){
        float z=0;w+=size_t(ld)*r;
        for(int j=0;j<n;++j)z=__fmaf_rn(__half2float(w[j]),x[j],z);
        y[r]=z;
    }
}
struct Pick {float value;int id;};
__device__ __forceinline__ bool before(Pick a,Pick b,Tie tie){
    return a.id>=0 && (b.id<0 || a.value>b.value ||
        (a.value==b.value && (tie==Tie::LowerId?a.id<b.id:a.id>b.id)));
}
__device__ __forceinline__ Pick warp_pick(Pick v,Tie tie){
    #pragma unroll
    for(int j=16;j;j>>=1){
        Pick o={__shfl_down_sync(0xffffffffu,v.value,j),__shfl_down_sync(0xffffffffu,v.id,j)};
        if(before(o,v,tie))v=o;
    }
    return v;
}
__device__ __forceinline__ int block_pick(const float *a,const int *active,int n,
                                         Tie tie,Pick *part){
    const int t=threadIdx.x;
    Pick v={-CUDART_INF_F,-1};
    for(int i=t;i<n;i+=256)if(active[i]){
        Pick z={a[i],i};
        if(before(z,v,tie))v=z;
    }
    v=warp_pick(v,tie);
    if(!(t&31))part[t>>5]=v;
    __syncthreads();
    if(t<32){
        v=t<8?part[t]:Pick{-CUDART_INF_F,-1};
        v=warp_pick(v,tie);
        if(!t)part[0]=v;
    }
    __syncthreads();
    return part[0].id;
}
template<bool Max> __device__ __forceinline__ float block_value(float v,float *tmp){
    int t=threadIdx.x;
    v=Max?max32(v):sum32(v);
    if(!(t&31))tmp[t>>5]=v;
    __syncthreads();
    if(t<32){
        v=t<8?tmp[t]:(Max?-CUDART_INF_F:0.f);
        v=Max?max32(v):sum32(v);
        if(!t)tmp[0]=v;
    }
    __syncthreads();
    const float z=tmp[0];
    __syncthreads();
    return z;
}
} // kernels
// The route is device-resident and may change on every graph replay. No
// pointer to a device allocation on another GPU is ever dereferenced here.
struct Rank {
    int id;
    float weight;
    Slot slot;
};
namespace kernels {
static __device__ __forceinline__ void route_one(const float *logit,const float *bias,RouteSpec spec,
                             const Slot *map,Rank *result){
    __shared__ float score[1024],key[1024],group_key[1024],partial[8];
    __shared__ int live[1024],remain[1024],ids[64];
    __shared__ Pick part[8];
    const int t=threadIdx.x,n=spec.experts;
    float mx=-CUDART_INF_F;
    if(spec.score==Score::Softmax){
        for(int j=t;j<n;j+=256)mx=fmaxf(mx,logit[j]);
        mx=block_value<true>(mx,partial);
    }
    float sum=0.f;
    for(int j=t;j<n;j+=256){
        float z=logit[j];
        if(spec.score==Score::Softmax)z=expf(z-mx);
        if(spec.score==Score::Sigmoid)z=1.f/(1.f+expf(-z));
        score[j]=z;sum=__fadd_rn(sum,z);
    }
    if(spec.score==Score::Softmax)sum=block_value<false>(sum,partial);
    for(int j=t;j<n;j+=256){
        if(spec.score==Score::Softmax)score[j]/=sum;
        key[j]=score[j]+(spec.selection_bias?bias[j]:0.f);
        live[j]=1;
    }
    __syncthreads();
    if(spec.groups){
        const int width=n/spec.groups;
        for(int g=t;g<spec.groups;g+=256){
            float first=-CUDART_INF_F,second=-CUDART_INF_F;
            for(int j=0;j<width;++j){
                const float v=key[g*width+j];
                if(v>first){second=first;first=v;}else second=fmaxf(second,v);
            }
            group_key[g]=spec.group==Group::Max?first:__fadd_rn(first,second);
            remain[g]=1;
        }
        __syncthreads();
        for(int g=0;g<spec.keep;++g){
            int win=block_pick(group_key,remain,spec.groups,spec.tie,part);
            if(!t)remain[win]=0;
            __syncthreads();
        }
        for(int j=t;j<n;j+=256)live[j]=!remain[j/width];
        __syncthreads();
    }
    for(int r=0;r<spec.k;++r){
        const int win=block_pick(key,live,n,spec.tie,part);
        if(!t){live[win]=0;ids[r]=win;}
        __syncthreads();
    }
    if(!t){
        // Selection bias affects the ID order only. Use the original scores for weights.
        float m=-CUDART_INF_F,den=0;
        if(spec.post==Post::Softmax)
            for(int r=0;r<spec.k;++r)m=fmaxf(m,score[ids[r]]);
        if(spec.post!=Post::None){
            for(int r=0;r<spec.k;++r){
                float &v=score[ids[r]];
                if(spec.post==Post::Softmax)v=expf(v-m);
                den=__fadd_rn(den,v);
            }
            den=__fadd_rn(fmaxf(den,spec.clamp),spec.denominator_bias);
        }else den=1.f;
        for(int r=0;r<spec.k;++r){
            int j=ids[r];
            result[r]=Rank{j,__fmul_rn(score[j]/den,spec.scale),map[j]};
        }
    }
}
static __global__ void route(const float *logit,const float *bias,RouteSpec spec,
                             const Slot *map,Rank *result){
    route_one(logit,bias,spec,map,result);
}
static __global__ void route_many(const float *logit,const float *bias,RouteSpec spec,
                             const Slot *map,Rank *result){
    route_one(logit+blockIdx.x*spec.experts,bias,spec,map,result+blockIdx.x*spec.k);
}
// Each expert is [I,H] gate, [I,H] up, [H,I] down. Only its owner sees these bytes.
template<bool Shared,bool Stream> static __device__ __forceinline__ void gate_up_row(const half *bank,const float *x,const Rank *rank,
                               int device,int h,int width,float *hidden,Act a,int r,int i){
    const size_t origin=Shared?0:rank[r].slot.byte_offset/sizeof(half);
    const half *gw=bank+origin+size_t(i)*h,*uw=gw+size_t(h)*width;
    float g=0,u=0;
    if constexpr(Stream){
        int j=threadIdx.x&31;
        for(;j+96<h;j+=128){
            float left[4],right[4],v[4];
            #pragma unroll
            for(int q=0;q<4;q++){
                int a=j+32*q;
                left[q]=stream_weight(gw+a);right[q]=stream_weight(uw+a);v[q]=x[a];
            }
            #pragma unroll
            for(int q=0;q<4;q++){
                g=__fmaf_rn(left[q],v[q],g);u=__fmaf_rn(right[q],v[q],u);
            }
        }
        for(;j<h;j+=32){
            g=__fmaf_rn(stream_weight(gw+j),x[j],g);
            u=__fmaf_rn(stream_weight(uw+j),x[j],u);
        }
    }else for(int j=threadIdx.x&31;j<h;j+=32){
        const float v=x[j];
        g=__fmaf_rn(__half2float(gw[j]),v,g);
        u=__fmaf_rn(__half2float(uw[j]),v,u);
    }
    g=sum32(g);u=sum32(u);
    if(!(threadIdx.x&31))hidden[size_t(r)*width+i]=__fmul_rn(act(g,a),u);
}
template<bool Shared,bool Stream=false> static __global__ void gate_up(const half *bank,const float *x,const Rank *rank,
                               int device,int h,int width,float *hidden,Act a){
    int r=blockIdx.y,i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(i>=width || (!Shared && rank[r].slot.device!=device))return;
    gate_up_row<Shared,Stream>(bank, x, rank, device, h, width, hidden, a,r,i);
}

// All 32 lanes compute a single row. Each lane reads at most one
// device ID. The resulting mask names the original ranks on this
// device, including non-contiguous replies to mapped CPU memory.
static __device__ __forceinline__ unsigned rank_mask(const Rank *rank,int device,int k){
    const int t=threadIdx.x&31;
    return __ballot_sync(0xffffffffu,t<k && rank[t].slot.device==device);
}
template<int Split> static __global__ void local_gate_up(const half *bank,const float *x,const Rank *rank,
                               int device,int h,int width,float *hidden,Act a,int k){
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(i>=width)return;
    unsigned todo=rank_mask(rank,device,k);
    if constexpr(Split==2)if(blockIdx.y)todo&=todo-1;
    while(todo){
        const int r=__ffs(todo)-1;
        gate_up_row<false,true>(bank, x, rank, device, h, width, hidden, a,r,i);
        todo&=todo-1;
        if constexpr(Split==2)todo&=todo-1;
    }
}
template<bool Shared,bool Stream> static __device__ __forceinline__ void down_row(const half *bank,const float *hidden,const Rank *rank,
                                int device,int h,int width,float *out,int r,int i){
    size_t origin=Shared?0:rank[r].slot.byte_offset/sizeof(half);
    const half *row=bank+origin+(size_t(2)*h+i)*width;
    float z=0.f;
    const auto *v=hidden+size_t(r)*width;
    if constexpr(Stream){
        int j=threadIdx.x&31;
        for(;j+96<width;j+=128){
            float w[4],a[4];
            #pragma unroll
            for(int q=0;q<4;q++){w[q]=stream_weight(row+j+32*q);a[q]=v[j+32*q];}
            #pragma unroll
            for(int q=0;q<4;q++)z=__fmaf_rn(w[q],a[q],z);
        }
        for(;j<width;j+=32)z=__fmaf_rn(stream_weight(row+j),v[j],z);
        z=sum32(z);
    }else z=dot(row,v,width);
    if(!(threadIdx.x&31))out[size_t(r)*h+i]=Shared?z:__fmul_rn(z,rank[r].weight);
}
template<bool Shared,bool Stream=false> static __global__ void down(const half *bank,const float *hidden,const Rank *rank,
                                int device,int h,int width,float *out){
    int r=blockIdx.y,i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(i>=h || (!Shared && rank[r].slot.device!=device))return;
    down_row<Shared,Stream>(bank, hidden, rank, device, h, width, out,r,i);
}
template<int Split> static __global__ void local_down(const half *bank,const float *hidden,const Rank *rank,
                                int device,int h,int width,float *out,int k){
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(i>=h)return;
    unsigned todo=rank_mask(rank,device,k);
    if constexpr(Split==2)if(blockIdx.y)todo&=todo-1;
    while(todo){
        const int r=__ffs(todo)-1;
        down_row<false,true>(bank, hidden, rank, device, h, width, out,r,i);
        todo&=todo-1;
        if constexpr(Split==2)todo&=todo-1;
    }
}
struct Reply {int device;const float *rows;};
static __global__ void ordered(const Reply *reply,int parts,const Rank *rank,int k,
                               int h,const float *shared,const float *shared_gate,float *out){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    if(x>=h)return;
    float z=0;
    for(int r=0;r<k;++r){
        const int d=rank[r].slot.device;
        for(int i=0;i<parts;++i)if(reply[i].device==d){
            z=__fadd_rn(z,reply[i].rows[size_t(r)*h+x]);break;
        }
    }
    if(shared){
        float gate=shared_gate?1.f/(1.f+expf(-shared_gate[0])):1.f;
        z=__fadd_rn(z,__fmul_rn(gate,shared[x]));
    }
    out[x]=z;
}
// Retain the exact per-thread FP32 FMA chain and the two reduction
// levels of rms. The unnormalized copy remains live through the MoE step.
template<int H>
static __global__ void add_rms(const float *branch,const float *skip,const float *weight,
                              float *after,float *normalized,float eps){
    static_assert(H==1024 || H==2048 || H==4096);
    __shared__ float parts[8];
    float row[H/256],acc=0;
    #pragma unroll
    for(int k=0;k<H/256;k++){
        int i=k*256+threadIdx.x;
        float v=__fadd_rn(branch[i],skip[i]);
        after[i]=v;row[k]=v;
        acc=__fmaf_rn(v,v,acc);
    }
    const float scale=1.f/sqrtf(block_value<false>(acc,parts)/H+eps);
    #pragma unroll
    for(int k=0;k<H/256;k++){
        int i=k*256+threadIdx.x;
        normalized[i]=__fmul_rn(__fmul_rn(row[k],scale),weight[i]);
    }
}
template<bool Post>static __global__ void rms(const float *x,const float *weight,float *y,int n,float eps,float *page){
    __shared__ float parts[8];
    float acc=0;
    for(int i=threadIdx.x;i<n;i+=256)acc=__fmaf_rn(x[i],x[i],acc);
    const float scale=1.f/sqrtf(block_value<false>(acc,parts)/n+eps);
    for(int i=threadIdx.x;i<n;i+=256){
        const float v=__fmul_rn(__fmul_rn(x[i],scale),weight?weight[i]:1.f);
        y[i]=v;
        if constexpr(Post)page[i]=v;
    }
}
static __global__ void element(const float *x,const float *res,float *y,int n,Act a){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)y[i]=res?__fadd_rn(x[i],res[i]):act(x[i],a);
}
static __global__ void transform(const half *x,half *y,int n,int m,int ld,int out_ld,bool transpose){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=m*n)return;
    int r=j/n,c=j%n;
    y[transpose?size_t(c)*out_ld+r:size_t(r)*out_ld+c]=x[size_t(r)*ld+c];
}
} // namespace kernels
inline int div_up(int n,int d){return 1+(n-1)/d;}
inline void gemv(Key key,Choice c,const half *w,const float *x,float *y,cudaStream_t stream){
    const auto ref=lookup(key);
    if(key.matrix_rows(c.impl)){
        require(w && x && y && x!=y && !(uintptr_t(w)%key.align) &&
                (c.threads==64 || c.threads==128 || c.threads==256),"row projection contract");
        const int rows=c.impl==Kernel::Rows2?2:4;
        const int blocks=div_up(key.rows/rows,c.threads/32);
        if(key.columns==2048){
            if(rows==2)kernels::project_rows<2048,2><<<blocks,c.threads,0,stream>>>(w,x,y,key.rows);
            else kernels::project_rows<2048,4><<<blocks,c.threads,0,stream>>>(w,x,y,key.rows);
        }else{
            if(rows==2)kernels::project_rows<4096,2><<<blocks,c.threads,0,stream>>>(w,x,y,key.rows);
            else kernels::project_rows<4096,4><<<blocks,c.threads,0,stream>>>(w,x,y,key.rows);
        }
        check(cudaPeekAtLastError());
        return;
    }
    const bool compatible=c.impl==ref.impl || (c.impl==Kernel::Warp && ref.impl==Kernel::WarpPair) ||
        (c.impl==Kernel::WarpStreamPtx && (ref.impl==Kernel::Warp || ref.impl==Kernel::WarpPair));
    require(key.weights==Scalar::F16 && w && x && y && y!=x && compatible && (c.impl==Kernel::WarpPair || c.impl==Kernel::Warp || c.impl==Kernel::WarpStreamPtx || c.impl==Kernel::Serial) &&
        !(uintptr_t(w)%key.align) && c.threads>=32 && c.threads<=512 && !(c.threads%32),"gemv contract");
    int grid=div_up(key.rows,c.impl==Kernel::Serial?c.threads:c.threads/32);
    if(c.impl==Kernel::Serial)kernels::serial<<<grid,c.threads,0,stream>>>(w,x,y,key.columns,key.rows,key.ld);
    else if(c.impl==Kernel::WarpStreamPtx)kernels::project_stream<<<grid,c.threads,0,stream>>>(w,x,y,key.columns,key.rows,key.ld);
    else if(c.impl==Kernel::WarpPair)kernels::project<true><<<grid,c.threads,0,stream>>>(w,x,y,key.columns,key.rows,key.ld);
    else kernels::project<false><<<grid,c.threads,0,stream>>>(w,x,y,key.columns,key.rows,key.ld);
    check(cudaPeekAtLastError());
}
inline void gemv(Key key,Choice c,const float *w,const float *x,float *y,cudaStream_t stream){
    require(key.weights==Scalar::F32 && w && x && y && y!=x && y!=w &&
            lookup(key).impl==Kernel::Warp && (c.impl==Kernel::Warp || c.impl==Kernel::WarpStreamPtx) && !(uintptr_t(w)%key.align) &&
            c.threads>=32 && c.threads<=512 && !(c.threads%32),"float projection contract");
    if(c.impl==Kernel::WarpStreamPtx)kernels::project_stream<<<div_up(key.rows,c.threads/32),c.threads,0,stream>>>(w,x,y,key.columns,key.rows,key.ld);
    else kernels::project_float<<<div_up(key.rows,c.threads/32),c.threads,0,stream>>>(w,x,y,key.columns,key.rows,key.ld);
    check(cudaPeekAtLastError());
}
inline void normalize(const float *in,const float *w,float *out,int n,float eps,cudaStream_t st,float *page=nullptr){
    require(in && out && n>0 && eps>0 && std::isfinite(eps),"rmsnorm");
    if(page)kernels::rms<true><<<1,256,0,st>>>(in,w,out,n,eps,page);
    else kernels::rms<false><<<1,256,0,st>>>(in,w,out,n,eps,nullptr);
    check(cudaPeekAtLastError());
}
inline void residual(const float *in,const float *skip,float *out,int n,cudaStream_t st){
    require(in && skip && out && n>0,"residual");
    kernels::element<<<div_up(n,128),128,0,st>>>(in,skip,out,n,Act::Silu);check(cudaPeekAtLastError());
}
inline void activation(const float *in,float *out,int n,Act a,cudaStream_t st){
    require(in && out && n>0 && (a==Act::Silu || a==Act::GeluErf || a==Act::Relu),"activation");
    kernels::element<<<div_up(n,128),128,0,st>>>(in,nullptr,out,n,a);check(cudaPeekAtLastError());
}
inline void layout(const half *src,half *dst,int rows,int columns,int ld,int dst_ld,bool transpose,cudaStream_t st){
    require(src && dst && src!=dst && rows>0 && columns>0 && ld>=columns && dst_ld>=(transpose?rows:columns) &&
       size_t(rows)*columns<=2147483647,"FP16 layout");
    kernels::transform<<<div_up(rows*columns,128),128,0,st>>>(src,dst,columns,rows,ld,dst_ld,transpose);
    check(cudaPeekAtLastError());
}
} // namespace p60

