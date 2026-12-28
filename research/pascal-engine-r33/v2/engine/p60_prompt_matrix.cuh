#pragma once
#include "p60_tensor_bank.cuh"
#include "p60_bias_projection.cuh"
// Native FP16-weight, FP32-activation matrix products for known input
// positions only. An optional rank table gathers the rows assigned to
// each expert and scatters to the original (position, rank) row numbers.
namespace p60 { namespace tensor { namespace prompt {
struct Panel {
    const half *w;
    const float *vectors,*bias;
    float *out;
    int rows,columns,count;
    const int *lists=nullptr; // [local expert, count+1], number then rank indices
    int ranks=1,source_stride=1;
    LayerSpec::Gate gate{};
    const int *tiles=nullptr;
};
// One vectorized, 16-column slice. Load the next slice to registers
// during the current FP32 outer products, without a second SMEM tile.
struct Slice {
    uint4 mat[2];
    float4 x;
    __device__ __forceinline__ void load(const half *w,const float *input,int remaining,
                                        int k,int columns,int source,int pitch){
        int t=threadIdx.x;
        #pragma unroll
        for(int j=0;j<2;++j){
            int r=(t>>1)+64*j;
            mat[j]=r<remaining?__ldg(reinterpret_cast<const uint4*>(w+r*columns+k+(t&1)*8)):
                                make_uint4(0,0,0,0);
        }
        x=source<0?make_float4(0,0,0,0):__ldg(reinterpret_cast<const float4*>(input+size_t(source)*pitch+k+(t&3)*4));
    }
};
template<bool Ranked,bool Stride=false,int Pair=0,bool Segmented=false,bool Pipeline=false,bool Vector=false>
static __global__ __launch_bounds__(128) void product(Panel p){
    const int t=threadIdx.x,rx=t&15,ry=t>>4;
    const int start=blockIdx.x*128;
    int expert=blockIdx.z,token=blockIdx.y*32;
    if constexpr(Ranked && !Stride)if(p.tiles){
        if(int(blockIdx.y)>=p.tiles[0])return;
        expert=p.tiles[1+2*blockIdx.y];
        token=p.tiles[2+2*blockIdx.y];
    }
    if constexpr(Segmented){
        static_assert(!Ranked && !Stride && !Pair);
        p.vectors+=size_t(expert)*p.columns;
        p.out+=size_t(expert)*p.count*p.rows;
    }
    const int pitch=Segmented?int(gridDim.z)*p.columns:p.columns;
    const int *list=Ranked?p.lists+(p.count+1)*expert:nullptr;
    int n=Ranked?list[0]:p.count;
    if(token>=n)return;
    const half *w=p.w+size_t(expert)*p.rows*p.columns;
    const float *bias=p.bias?p.bias+size_t(expert)*p.rows:nullptr;
    // Vector form rotates the two half-warps into different banks on
    // scatter. A consumer owns two groups of four adjacent outputs and
    // a four-position vector. Every FP32 accumulator keeps the K order.
    __shared__ __align__(16) float weights[16][Vector?128:130];
    __shared__ __align__(16) float inputs[16][Vector?32:33];
    __shared__ int order[32];
    // The compiled grid covers the expected expert load. No bound
    // is imposed on actual routing. Each CTA finishes its residue class.
    do{
        if(t<32)order[t]=token+t>=n?-1:Ranked?list[1+token+t]:token+t;
        __syncthreads();
        const int ix=order[Vector?(t>>4)+8*((t>>2)&3):(t>>2)];
        const int from=Ranked && ix>=0?ix/p.source_stride:ix;
        const half *tile=w+size_t(start)*p.columns;
        Slice slice;
        if constexpr(Pipeline)slice.load(tile,p.vectors,p.rows-start,0,p.columns,from,pitch);
        float acc[8][4]={};
        for(int k=0;k<p.columns;k+=16){
            if constexpr(!Pipeline)slice.load(tile,p.vectors,p.rows-start,k,p.columns,from,pitch);
            const int u=(t&1)*8,v=(t&3)*4;
            const auto &mat=slice.mat;
            const float4 x=slice.x;
            #pragma unroll
            for(int j=0;j<2;++j){
                const int at=((t>>1)+j*64)^(Vector?(u<<1):0);
                unsigned pair[4]={mat[j].x,mat[j].y,mat[j].z,mat[j].w};
                #pragma unroll
                for(int r=0;r<4;++r){
                    weights[u+2*r][at]=__half2float(__ushort_as_half(pair[r]&65535u));
                    weights[u+2*r+1][at]=__half2float(__ushort_as_half(pair[r]>>16));
                }
            }
            const int in=Vector?4*((t>>4)^(v>>1))+((t>>2)&3):t>>2;
            inputs[v][in]=x.x;inputs[v+1][in]=x.y;
            inputs[v+2][in]=x.z;inputs[v+3][in]=x.w;
            if constexpr(Pipeline)if(k+16<p.columns)
                slice.load(tile,p.vectors,p.rows-start,k+16,p.columns,from,pitch);
            __syncthreads();
            #pragma unroll
            for(int r=0;r<16;++r){
                float a[8],b[4];
                if constexpr(Vector){
                    const auto *m=reinterpret_cast<const float4*>(weights[r]);
                    const int pos=rx^((r>>3)*4);
                    float4 l=m[pos],h=m[pos+16];
                    float4 x=reinterpret_cast<const float4*>(inputs[r])[ry^((r>>2)*2)];
                    a[0]=l.x;a[1]=l.y;a[2]=l.z;a[3]=l.w;
                    a[4]=h.x;a[5]=h.y;a[6]=h.z;a[7]=h.w;
                    b[0]=x.x;b[1]=x.y;b[2]=x.z;b[3]=x.w;
                }else{
                    #pragma unroll
                    for(int i=0;i<8;++i){
                        // In mode 2 each lane owns both projections. The lower
                        // half of a warp spans 16 independent pairs, so each
                        // scalar load uses 16 distinct banks.
                        int col=Pair==2?rx*2+(i/2)*32+(i&1):rx+16*i;
                        a[i]=weights[r][col];
                    }
                    #pragma unroll
                    for(int j=0;j<4;++j)b[j]=inputs[r][ry+8*j];
                }
                #pragma unroll
                for(int i=0;i<8;++i){
                    #pragma unroll
                    for(int j=0;j<4;++j)acc[i][j]=__fmaf_rn(a[i],b[j],acc[i][j]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for(int j=0;j<4;++j){
            int row=order[ry+8*j];
            if constexpr(Vector){
                static_assert(Pair!=1);
                if(row>=0){
                    #pragma unroll
                    for(int i=0;i<2;++i){
                        const int col=start+4*rx+i*64;
                        if(col<p.rows){
                            const float4 z=bias?__ldg(reinterpret_cast<const float4*>(bias+col)):make_float4(0,0,0,0);
                            float4 val=make_float4(acc[i*4][j],acc[i*4+1][j],acc[i*4+2][j],acc[i*4+3][j]);
                            if(bias){val.x+=z.x;val.y+=z.y;val.z+=z.z;val.w+=z.w;}
                            const size_t at=size_t(row)*p.rows+col;
                            if constexpr(Pair==2){
                                const auto g=p.gate;
                                *reinterpret_cast<float2*>(p.out+(at>>1))=make_float2(
                                    moe::shifted_gate(val.x,val.y,g.alpha,g.limit,g.offset),
                                    moe::shifted_gate(val.z,val.w,g.alpha,g.limit,g.offset));
                            }else *reinterpret_cast<float4*>(p.out+at)=val;
                        }
                    }
                }
            }else if constexpr(Pair==2){
                if(row>=0){
                    #pragma unroll
                    for(int i=0;i<4;++i){
                        const int col=start+rx*2+i*32;
                        if(col<p.rows){
                            float2 b=__ldg(reinterpret_cast<const float2*>(bias+col));
                            p.out[(size_t(row)*p.rows+col)>>1]=moe::shifted_gate(
                                acc[2*i][j]+b.x,acc[2*i+1][j]+b.y,p.gate.alpha,p.gate.limit,p.gate.offset);
                        }
                    }
                }
            }else if(Pair || row>=0){
                #pragma unroll
                for(int i=0;i<8;++i){
                    int col=start+rx+16*i;
                    if constexpr(Pair){
                        // Each half warp has one rank. Inactive tail columns
                        // participate in the exchange but never access bias.
                        const float value=col<p.rows?acc[i][j]+bias[col]:0.f;
                        const float up=__shfl_xor_sync(0xffffffffu,value,1,16);
                        if(!(rx&1) && col<p.rows && row>=0)
                            p.out[(size_t(row)*p.rows+col)>>1]=moe::shifted_gate(
                                    value,up,p.gate.alpha,p.gate.limit,p.gate.offset);
                    }else if(col<p.rows)p.out[size_t(row)*p.rows+col]=bias?acc[i][j]+bias[col]:acc[i][j];
                }
            }
        }
        if(!Stride)break;
        token+=gridDim.y*32;
        if(token>=n)break;
        __syncthreads(); // order[] is still read during the scatter above
    }while(Stride);
}
template<bool Ranked,bool Stride=false,int Pair=0,bool Segmented=false>
inline void submit_product(Panel p,dim3 grid,cudaStream_t st){
    static const bool pipeline=enabled("P60_TENSOR_PANEL_AHEAD");
    static const bool wide=enabled("P60_TENSOR_VECTOR_PANEL");
    if constexpr(Pair!=1){
        if(wide && p.rows%4==0 && !(reinterpret_cast<uintptr_t>(p.bias)&15) && !(reinterpret_cast<uintptr_t>(p.out)&15)){
            product<Ranked,Stride,Pair,Segmented,false,true><<<grid,128,0,st>>>(p);
            return;
        }
    }
    if(pipeline)product<Ranked,Stride,Pair,Segmented,true><<<grid,128,0,st>>>(p);
    else product<Ranked,Stride,Pair,Segmented,false><<<grid,128,0,st>>>(p);
}
template<int Pair=0>
inline void multiply(Panel p,cudaStream_t st,int experts=1,int grid_tokens=0){
    if constexpr(Pair)require(p.lists && p.bias && p.rows%2==0,"invalid pair operands");
    require(p.columns%16==0 && p.rows>0 && p.count>0,"prefill projection shape");
    dim3 grid((p.rows+127)/128,(p.count+31)/32,experts);
    if(p.tiles){
        const auto n=moe::PromptExperts::tile_limit(p.count,p.ranks,experts);
        require(p.lists && n>0 && n<=65535,"grouped matrix directory");
        submit_product<true,false,Pair>(p,dim3(grid.x,n),st);
    }else if(p.lists && grid_tokens && grid_tokens<p.count){
        grid.y=(grid_tokens+31)/32;
        submit_product<true,true,Pair>(p,grid,st);
    }else if(p.lists)submit_product<true,false,Pair>(p,grid,st);
    else submit_product<false>(p,grid,st);
}
// FP32 group outputs preserve the order of the source reduction.
inline void groups(Panel p,int n,cudaStream_t st){
    require(!p.bias && !p.lists && p.columns%16==0 && n>0 && p.count>0,"segmented output projection");
    submit_product<false,false,0,true>(p,dim3((p.rows+127)/128,(p.count+31)/32,n),st);
}
static __global__ void gather(const int *ids,const half *bank,float *x,int h){
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t<h)x[blockIdx.y*h+t]=__half2float(bank[size_t(ids[blockIdx.y])*h+t]);
}
static __global__ void add(float *x,const float *own,const float *remote,const float *bias,
                           int h,int stride,int n,int cards){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*h)return;
    float v=own[i];
    for(int j=1;j<cards;++j)v+=__ldcv(remote+(j-1)*stride+i);
    if(bias)v+=bias[i%h];
    x[i]+=v;
}
static __global__ void norm(const float *x,const float *gamma,float *out,int h,float eps){
    __shared__ float tmp[8];
    const int t=threadIdx.x;
    x+=blockIdx.x*h;out+=blockIdx.x*h;
    float ss=0;
    for(int j=t;j<h;j+=256)ss=__fmaf_rn(x[j],x[j],ss);
    float a=rsqrtf(kernels::block_value<false>(ss,tmp)/h+eps);
    for(int j=t;j<h;j+=256)out[j]=(x[j]*a)*gamma[j];
}
static __global__ void router_score(const half *w,const float *x,const float *bias,float *score,int h,int e){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int expert=(i>>5)%e,pos=(i>>5)/e;
    float z=tensor::product<true>(w+expert*h,x+pos*h,h);
    if(!(i&31))score[i>>5]=z+bias[expert];
}
static __global__ void silu(const float2 *pairs,float *states,int count,float alpha,float limit,float offset,
                            const Rank *chosen,int width,int first,int experts,int total){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    if(experts!=total && unsigned(chosen[i/width].id-first)>=unsigned(experts))return;
    float2 x=pairs[i];
    states[i]=moe::shifted_gate(x.x,x.y,alpha,limit,offset);
}
}}}

