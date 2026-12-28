#pragma once
// SM60, FP16 matrices. The reduction order and operand conversions form the kernel ABI.
#include "p60_gate_lane.cuh"
namespace p60 { namespace fast {
template<unsigned Hidden,unsigned Inner,bool Compact>
static __global__ void full_gate_rows(const half *up,const half *gate,const float *x,
        const int *ids,half *dst,Act op,float limit){
    static_assert(Inner%4==0);
    const unsigned route=blockIdx.y;
    const unsigned code=Compact?reinterpret_cast<const unsigned short *>(ids)[route]:ids[route];
    if(code==(Compact?65535u:0xffffffffu))return;
    const unsigned id=code&(Compact?255u:65535u);
    const unsigned row=blockIdx.x*4+threadIdx.x/32;
    gate_row_warp<Hidden,Inner>(reinterpret_cast<const unsigned *>(up),
        reinterpret_cast<const unsigned *>(gate),reinterpret_cast<const float2 *>(x),
        dst+route*Inner,id,row,op,limit);
}

// One warp handles the 8 original reduction lanes times 4 independent
// accumulators. Four pairs along the same recurrence become one vector.
// No weight duplication. Exactly one contiguous panel is live during load.
template<int H>
static __global__ void column_layout(const uint32_t *src,uint4 *dst){
    static_assert(H%256==0);
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned i=(j&~31u)*4+(j&31u);
    dst[j]=make_uint4(src[i],src[i+32],src[i+64],src[i+96]);
}

// Read 8192 CPU bytes once as vectors. Two adjacent threads exchange
// one 64-bit operand, interleaving the same pair from consecutive steps.
// The 64 bytes containing all descriptors are passed through unchanged.
template<int H>
static __global__ void column_ingress(const uint4 *host,uint4 *device) {
    static_assert(H%128==0);
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned t=i&31;
    const uint4 a=__ldcv(host+(i&~31u)+(t>>1)+16*(t&1));
    const unsigned f=__shfl_xor_sync(0xffffffffu,t&1?a.x:a.z,1);
    const unsigned g=__shfl_xor_sync(0xffffffffu,t&1?a.y:a.w,1);
    device[i]=t&1?make_uint4(f,g,a.z,a.w):make_uint4(a.x,a.y,f,g);
    if(i<4)device[H/4+i]=__ldcv(host+H/4+i);
}

template<int H,int Width,int Experts,int Warps,bool Compact=true>
static __global__ void column_gate(const uint4 * __restrict__ up,
                       const uint4 * __restrict__ gate,const float4 *__restrict__ x,
                       const int *slots,half *output,Act op,float limit) {
    static_assert(H%256==0 && Width%Warps==0);
    const unsigned lane=threadIdx.x&31;
    const unsigned sid=blockIdx.y,row=blockIdx.x*Warps+(threadIdx.x>>5);
    const unsigned raw=Compact?reinterpret_cast<const unsigned short *>(slots)[sid]:slots[sid];
    if(raw==(Compact?65535u:0xffffffffu))return;
    const unsigned id=raw&(Compact?255u:65535u);
    if(id>=Experts)return;
    const unsigned first=(id*Width+row)*(H/8)+lane;
    float u=0.f,g=0.f;
    #pragma unroll 2
    for(unsigned i=0;i<H/256;++i){
        const uint4 a=__ldg(up+first+32*i),b=__ldg(gate+first+32*i);
        const float4 left=__ldg(x+lane+64*i),right=__ldg(x+lane+64*i+32);
        const float lx[]={left.x,left.z,right.x,right.z};
        const float hx[]={left.y,left.w,right.y,right.w};
        const unsigned au[]={a.x,a.y,a.z,a.w},bg[]={b.x,b.y,b.z,b.w};
        #pragma unroll
        for(int j=0;j<4;++j){
            const float2 p=to_floats(au[j]),q=to_floats(bg[j]);
            mad(u,p.x,lx[j]);
            mad(u,p.y,hx[j]);
            mad(g,q.x,lx[j]);
            mad(g,q.y,hx[j]);
        }
    }
    // Offsets 16,8,4 equal original lanes 4,2,1. Offsets 2 and 1
    // complete (p0+p2)+(p1+p3) without exchanging any rounded half values.
    u=sum_xor<32,true>(u);
    g=sum_xor<32,true>(g);
    if(!lane){
        const float y=op==Act::SiluClamp ?
             silu_mul_clamp(g,u,limit):u*scalar_silu(g);
        output[sid*Width+row]=__float2half_rn(y);
    }
}
template <int Rows, bool Fused, bool Direct, bool Packed = false, bool Shared = false, bool PackedHFMA = false, bool Slots = false,bool Compact = false>
static __global__ void r22_half_down(const uint4 * weights, const float4 * input,
        const int32_t * ids, const float * router, float * dst, float * debug_experts,
        const uint4 * shared_w = nullptr, const float2 * shared_x = nullptr, float * shared_dst = nullptr,
        const float2 * scalar_w=nullptr, const float2 * scalar_x=nullptr) {
    if constexpr (Shared) {
        if (blockIdx.x==1024) {
            const int t=threadIdx.x;
            __shared__ float acc[8];
#pragma unroll
            for(int halfwarp_group=0;halfwarp_group<2;++halfwarp_group){
                float z=0.f;
#pragma unroll
                for (int i=t+128*halfwarp_group;i<1024;i+=256){
                    const float2 a=scalar_x[i],w=scalar_w[i];
                    mad(z,w.x,a.x);
                    mad(z,w.y,a.y);
                }
                z=sum_xor<32,true>(z);
                if(!(t&31)) acc[halfwarp_group*4+t/32]=z;
            }
            __syncthreads();
            if(t<32){
                float z=sum_xor<32,true>(t<8?acc[t]:0.f);

                if(!t){
                    debug_experts[Slots?16384:8192]=z;
                    if constexpr(Slots)debug_experts[16385]=__int_as_float(ids[4]);
                }
            }
            return;
        }
    }
    static_assert(!PackedHFMA || (Packed && Direct));
    constexpr int routes = Fused ? 4 : 1;
    constexpr int threads = Rows * routes * 8;
    const int tid = threadIdx.x;
    const int lane = tid % 8;
    const int local_row = (tid / 8) % (Slots?16:Rows);
    const int tile = Shared ? blockIdx.x/2 : blockIdx.x;
    const int route = Slots ? (tile&3) : (Fused ? tid / (Rows * 8) : blockIdx.y);
    const int row = (Slots ? (tile/4)*16 : tile * Rows) + local_row;
    int item;
    if constexpr(Compact){
        const int r=reinterpret_cast<const unsigned short *>(ids)[route];
        item=r==65535?-1:((r&255)|((r>>8)<<16));
    }else item=ids[route < routes ? route : 0];
    const int expert = Slots ? (item&65535):item;
    if constexpr (Shared) {
        static_assert(Rows == 4 && Fused && Packed && Direct);
        if (blockIdx.x%2 == 1) {
            const int warp_lane = tid & 31;
            const int rr = (blockIdx.x/2)*4 + tid/32;
            const uint4 * w = shared_w + rr*64;
            float sums[2];
            #pragma unroll
            for (int group = 0; group < 2; ++group) {
                const int col = warp_lane + 32*group;
                const uint4 weight = w[col];
                const unsigned wp[] = {weight.x, weight.y, weight.z, weight.w};
                float a[4];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const float2 v = shared_x[4*col + sub];
                    const half2 h = half2{} + unpack_pair(wp[sub]) * __floats2half2_rn(v.x,v.y);
                    a[sub] = sum_xor<8>(__low2float(h) + __high2float(h));
                }
                sums[group] = ((a[0] + a[2]) + (a[1] + a[3])) + 0.f;
            }
            float v = sums[0] + sums[1];
            v += __shfl_xor_sync(0xffffffff, v, 16);
            v += __shfl_xor_sync(0xffffffff, v, 8);
            if (!warp_lane) shared_dst[rr] = v;
            return;
        }
    }
    if constexpr(Slots) {
        static_assert(Packed && Fused && Direct && Rows==4);
        if(item<0)return;
    }
    __shared__ uint4 packed[Direct ? 1 : routes * 64];
    __shared__ float values[Fused ? 8 * Rows : 1];

    if constexpr (!Direct) {
        // One thread packs all eight contiguous inputs for a vector load.
        for (int col = tid; col < routes * 64; col += threads) {
            const int vector = Fused ? col : route * 64 + col;
            const float4 a = __ldg(input + 2 * vector);
            const float4 b = __ldg(input + 2 * vector + 1);
            uint4 result;
            const half2 first = make_half2(a.x, a.y), second = make_half2(a.z, a.w);
            const half2 third = make_half2(b.x, b.y), fourth = make_half2(b.z, b.w);
            memcpy(&result.x, &first, sizeof(first));
            memcpy(&result.y, &second, sizeof(second));
            memcpy(&result.z, &third, sizeof(third));
            memcpy(&result.w, &fourth, sizeof(fourth));
            packed[col] = result;
        }
        __syncthreads();
    }

    float value = 0.0f;
    if ((!Shared || tid < threads) && expert >= 0 && expert < 256) {
        const auto * weight_row = weights + (expert * 2048 + row) * 64;
        std::conditional_t<PackedHFMA,unsigned,half2> partial[4]{};
#pragma unroll 4
        for (int col = lane; col < 64; col += 8) {
            const uint4 w = weight_row[col];
            const unsigned wp[4] = {w.x, w.y, w.z, w.w};
            half2 activation[4];

            if constexpr (PackedHFMA) {
                const uint4 x=__ldg(reinterpret_cast<const uint4 *>(input)+route*64+col);
                const unsigned a[4]={x.x,x.y,x.z,x.w};
                #pragma unroll
                for (int p=0; p<4; ++p) {
                    asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(partial[p]) : "r"(wp[p]), "r"(a[p]));
                }
            } else if constexpr (Packed) {
                const uint4 x = __ldg(reinterpret_cast<const uint4 *>(input) + route * 64 + col);
                activation[0] = unpack_pair(x.x);
                activation[1] = unpack_pair(x.y);
                activation[2] = unpack_pair(x.z);
                activation[3] = unpack_pair(x.w);
            } else if constexpr (Direct) {
                const auto * x = input + 2 * (route * 64 + col);
                const float4 a = __ldg(x), b = __ldg(x + 1);
                activation[0] = make_half2(a.x, a.y);
                activation[1] = make_half2(a.z, a.w);
                activation[2] = make_half2(b.x, b.y);
                activation[3] = make_half2(b.z, b.w);
            } else {
                const uint4 x = packed[(Fused ? route * 64 : 0) + col];
                activation[0] = unpack_pair(x.x);
                activation[1] = unpack_pair(x.y);
                activation[2] = unpack_pair(x.z);
                activation[3] = unpack_pair(x.w);
            }

            if constexpr (!PackedHFMA) {
                #pragma unroll
                for (int p=0; p<4; ++p) partial[p]+=unpack_pair(wp[p])*activation[p];
            }
        }
        float parts[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {

            half2 value;
            if constexpr (PackedHFMA) value=unpack_pair(partial[p]);
            else value=partial[p];
            parts[p]=sum_xor<8>(__low2float(value)+__high2float(value));
        }
        value = (parts[0] + parts[2]) + (parts[1] + parts[3]);
    }

    if constexpr(Slots) {
        // One 64-byte coalesced write per tile. Each payload already has
        // its original logical route index, independent of shard placement.
        if(!lane)values[local_row]=value;
        __syncthreads();
        if(tid<16)debug_experts[(item>>16)*2048+16*(tile/4)+tid]=values[tid];
    }else{
    if (lane == 0 && (!Shared || tid < threads)) {
        if constexpr (Fused) {
            values[route * Rows + local_row] = value;
            if (debug_experts) { debug_experts[route * 2048 + row] = value; }
        } else {
            dst[route * 2048 + row] = value;
        }
    }
    if constexpr (Fused) {
        __syncthreads();
        if (router && tid < Rows) {
            float sum = __fmul_rn(values[tid], router[0]);
#pragma unroll
            for (int r = 1; r < 4; ++r) {
                sum = __fmaf_rn(values[r * Rows + tid], router[r], sum);
            }
            dst[tile * Rows + tid] = sum;
        }
    }
    }
}
}} // namespace p60::fast
