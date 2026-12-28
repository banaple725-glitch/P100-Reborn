#pragma once
#include "p60_trees.cuh"
#include "p60_index_layout.cuh"
namespace p60 { namespace fast {
struct IndexSpan {uint32_t prefix,first,padding;};
struct SparseCursor {
    int64_t cell,target;
    int group[4],kpos[4],qpos[4],tail[3];
    __host__ __device__ void set(int n,int cap){
        cell=n;
        const int live=(n+1)&3;
        target=live?0:n;
        for(int j=0;j<4;++j){
            group[j]=live?0:n-3+j;
            kpos[j]=live?0:n-3;
            qpos[j]=j==3?0:n;
            if(j<3)tail[j]=j<live?n-j:cap;
        }
    }
};
template<int BlockWarps,int Mode>
static __global__ void slab_rows(const float4 *__restrict__ query,const half *__restrict__ pool,
        const float *__restrict__ weights,const SparseCursor *clock,float *__restrict__ scores,
        unsigned length,IndexLayout layout){
    const unsigned end=unsigned(clock->cell);
    const unsigned valid=(end+1)/4;
    const IndexSpan rows={valid,3,end},mask={valid,0,0xfc00u};
    const unsigned capacity=length;
    const unsigned lane=threadIdx.x&31;
    // Put the last tile first to overlap any repeated physical padding.
    const unsigned tile=blockIdx.x?blockIdx.x-1:gridDim.x-1;
    const unsigned begin=(tile*BlockWarps+threadIdx.x/32)*4;
    const unsigned local_row=lane>>3, local_head=(lane>>1)&3;
    static_assert(BlockWarps==4 || BlockWarps==8 || BlockWarps==16);
    __shared__ float4 qs[4][32];
    const unsigned warp=threadIdx.x>>5;
    if(warp<4)qs[warp^local_head][lane]=__ldg(query+threadIdx.x);
    // Each group still owns four adjacent representatives. A last
    // partial CTA participates in the sole block barrier before exit.
    const auto *base=reinterpret_cast<const uint2 *>(pool);
    uint2 raw[4];
    if(begin<length){
    if constexpr(Mode==3){
        // The lane's 64 B sector permutation cancels the original row XOR.
        if(begin+4<=rows.prefix && (begin+4)*4<=layout.cap){
            #pragma unroll
            for(unsigned j=0;j<4;j++)raw[j]=__ldcs(base+32*(begin+j)+lane);
        }else{
            #pragma unroll
            for(unsigned j=0;j<4;j++){
                const unsigned i=begin+(local_row^j);
                const unsigned row=i<rows.prefix?rows.first+(i<<2):rows.padding;
                raw[j]=__ldg(base+32*layout.pooled(row,lane*4)+lane);
            }
        }
    }else if constexpr(Mode==0){
        #pragma unroll
        for(unsigned j=0;j<4;j++){
            const unsigned i=begin+(local_row^j);
            const unsigned row=i<rows.prefix?rows.first+(i<<2):rows.padding;
            raw[j]=__ldg(base+64*row+lane);
        }
    }else{
        // The offset of the first representative is not assumed to be
        // smaller than four. The fast path does not touch the padding.
        if(begin+4<=rows.prefix){
            const unsigned t=(begin<<8)+(rows.first<<6)+lane;
            #pragma unroll
            for(unsigned j=0;j<4;j++){
                auto *q=base+t+((local_row^j)<<8);
                if constexpr(Mode==2)raw[j]=__ldcs(q);
                else raw[j]=__ldg(q);
            }
        }else{
            #pragma unroll
            for(unsigned j=0;j<4;j++){
                const unsigned i=begin+(local_row^j);
                const unsigned row=i<rows.prefix?rows.first+(i<<2):rows.padding;
                raw[j]=__ldg(base+64*row+lane);
            }
        }
    }
    }
    __syncthreads();
    if(begin>=length)return;
    float4 keys[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        const float2 x=to_floats(raw[j].x),y=to_floats(raw[j].y);
        keys[j]=make_float4(x.x,x.y,y.x,y.y);
    }
    float heads[4];
    #pragma unroll
    for(unsigned j=0;j<4;j++){
        const float4 q=qs[j][lane];
        float sum[4]={};
        #pragma unroll
        for(unsigned i=0;i<4;i++){
            mad(sum[i],q.x,keys[i].x);
            mad(sum[i],q.y,keys[i].y);
            mad(sum[i],q.z,keys[i].z);
            mad(sum[i],q.w,keys[i].w);
        }
        const float x=__fadd_rn(sum[0],__shfl_xor_sync(0xffffffffu,sum[2],16));
        const float y=__fadd_rn(sum[1],__shfl_xor_sync(0xffffffffu,sum[3],16));
        heads[j]=__fadd_rn(x,__shfl_xor_sync(0xffffffffu,y,8));
    }
    const float x=__fadd_rn(heads[0],__shfl_xor_sync(0xffffffffu,heads[2],4));
    const float y=__fadd_rn(heads[1],__shfl_xor_sync(0xffffffffu,heads[3],4));
    const float z=__fadd_rn(x,__shfl_xor_sync(0xffffffffu,y,2));
    const float dot=__fadd_rn(z,__shfl_xor_sync(0xffffffffu,z,1));
    float total=0.f;
    #pragma unroll
    for(int h=0;h<4;h++){
        const float ordered=__shfl_sync(0xffffffffu,dot,2*h,8);
        total+=(ordered>0.f?ordered:0.f)*weights[h];
    }
    const unsigned col=begin+local_row;
    // Early context has no completed pool yet. Never let a padding
    // lane contribute to selection, even before its first physical use.
    const float result=col<mask.prefix?total:-INFINITY;
    if(!(lane&7))scores[col]=result;
    if(begin+4==length && length<capacity){
        const float v=__shfl_sync(0xffffffffu,result,24);
        auto *suffix=reinterpret_cast<float4 *>(scores);
        for(unsigned j=length/4+lane;j<capacity/4;j+=32)
            suffix[j]=make_float4(v,v,v,v);
    }
}
}} // namespace p60::fast
