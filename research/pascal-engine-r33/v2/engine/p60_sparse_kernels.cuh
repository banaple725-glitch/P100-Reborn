#pragma once
// Independent CUDA implementations adapted from the local GGML Pascal
// attention path. The original CUDA order is part of the SM60 contract.
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include <cooperative_groups.h>
#include <cfloat>
#include "p60_trees.cuh"
#include "p60_index_layout.cuh"
namespace p60 {namespace sparse {
template<class T>static __device__ __forceinline__ T cast_word(float v){
    if constexpr(std::is_same<T,half>::value)return __float2half_rn(v);
    else return v;
}
template<int Threads>static __device__ __forceinline__ float sum_block(float x,float *tmp){
    x=fast::sum_xor<32>(x);
    if constexpr(Threads>32){
        const int l=threadIdx.x&31;
        if(!l)tmp[threadIdx.x>>5]=x;
        __syncthreads();
        x=fast::sum_xor<32>(l<Threads/32?tmp[l]:0.f);
    }
    return x;
}
static __device__ __forceinline__ void dot2(float &acc,float2 a,float2 b){
    acc+=a.x*b.x;
    acc+=a.y*b.y;
}
template<class T,int N>static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x){
    #pragma unroll
    for(int d=1;d<N;d*=2){
        T prior=__shfl_up_sync(0xffffffffu,x,d,N);
        if(threadIdx.x%N>=unsigned(d))x+=prior;
    }
    return x;
}

// Matrices consume the same validated single-token input, each row follows
// exactly the reference 256-thread half2 accumulation and two FP32 reductions.
namespace sm60 {
template<typename Index,int Columns,int Krows,typename Input>
static __global__ void project_index_pair(const half2 *k,const half2 *q,const Input *input,
        const Index *ids,half *cache,float *qout,float *check_raw,fast::IndexLayout layout){
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    const half2 *weight=(row<Krows?k+row*(Columns/2):q+(row-Krows)*(Columns/2));
    half2 sum=__float2half2_rn(0.f);
    #pragma unroll
    for(int col=tid;col<Columns/2;col+=256){
        if constexpr(std::is_same<Input,half2>::value){
            const half2 a=__ldg(input+col);
            sum+=weight[col]*a;
        } else {
            const float2 a=__ldg(input+col);
            sum+=weight[col]*make_half2(a.x,a.y);
        }
    }
    __shared__ float warp[8];
    float value=fast::sum_xor<32,true>(__low2float(sum)+__high2float(sum));
    if((tid&31)==0)warp[tid/32]=value;
    __syncthreads();
    if(tid<32) {
        value=fast::sum_xor<32,true>(tid<8?warp[tid]:0.f);
        if(!tid){
            if(row<Krows){
                const unsigned pos=unsigned(*ids);
                const unsigned raw=layout.cap?pos:2*pos;
                const unsigned group=layout.cap?layout.cap+layout.pooled(pos,row):raw+1;
                cache[Krows*raw+row]=__float2half_rn(value);
                cache[Krows*group+row]=__float2half_rn(0.f);
                if(check_raw)check_raw[row]=value;
            }else qout[row-Krows]=value;
        }
    }
}
}
static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
    int arrived;
};

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

static __device__ __forceinline__ int rope_mrope_pos_idx(
        const int iw, const int channel, const int nchannels,
        const mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

template <int columns, int threads, typename D>
static __device__ __forceinline__ void r27_q_axis(const float *x, D *dst, int64_t input_stride,
        int64_t output_stride, const float *scale_weights, int64_t weight_stride, float eps,
        int dims, const int32_t *position, float theta_scale, float freq_scale, float ext_factor,
        float attn_factor, rope_corr_dims corr_dims, const int64_t *cache_row, int cache_stride, bool neox,
        bool mrope, bool imrope, mrope_sections sections, const float *factors) {
    const int row = blockIdx.x-1;
    const int tid = threadIdx.x;
    const float *input = x + row * input_stride;
    const float *weights = scale_weights + row * weight_stride;
    D *out = dst + row * output_stride;
    if (cache_stride) out += cache_row[0] * cache_stride;
    static_assert(columns==128 && threads==32);
    // The stock kernel feeds logical threads i and i+32 into two separate
    // reductions. Each has exactly two elements, i then i+64.
    float part[2]={};
    #pragma unroll
    for(int half_id=0;half_id<2;half_id++){
        const int slot=tid+32*half_id;
        const float a=input[slot], b=input[slot+64];
        float v=0.f;
        v+=a*a;
        v+=b*b;
        v=fast::sum_xor<32>(v);
        part[half_id]=__shfl_sync(0xffffffffu,v,0);
    }
    // The original final block reduction contains two active lane-zero
    // partials. Include all sentinel lanes and keep the very same final tree.
    float sum=tid==0?part[0]:(tid==1?part[1]:0.f);
    sum=fast::sum_xor<32>(sum);
    const float scale = rsqrtf(sum / columns + eps);
#pragma unroll
    for (int col = 2 * tid; col < columns; col += 2 * threads) {
        const bool rotate = col < dims;
        const int left = (neox || mrope) && rotate ? col / 2 : col;
        const int right = (neox || mrope) && rotate ? left + dims / 2 : col + 1;
        const float a = scale * input[left] * weights[left];
        const float b = scale * input[right] * weights[right];
        if (rotate) {
            const int axis = mrope ? rope_mrope_pos_idx(col,0,1,sections,imrope) : 0;
            const float theta_base = position[axis] * powf(theta_scale, col / 2.0f);
            const float ff = factors ? factors[col/2] : 1.0f;
            float c, s;
            rope_yarn<true>(theta_base/ff, freq_scale, corr_dims, col, ext_factor, attn_factor, c, s);
            out[left] = cast_word<D>(a * c - b * s);
            out[right] = cast_word<D>(a * s + b * c);
        } else {
            out[left] = cast_word<D>(a);
            out[right] = cast_word<D>(b);
        }
    }
}
static __global__ void r27_query_key_scale(const half *base,int stride,const int32_t *ids,float scale,
        const float4 *gamma,float eps,const int32_t *pos,int dims,int off,float theta_scale,
        float freq_scale,float ext_factor,float attn_factor,rope_corr_dims corr,
        mrope_sections sections,bool imrope,const float *factors,half *dst,const int64_t *target,
        float *trace,const float *iq,float *output,const float *wq,
        float qeps,const int32_t *qpos,float *head_scale,float value,fast::IndexLayout layout) {
    if(blockIdx.x>0){
        r27_q_axis<128,32,float>(iq,output,128,128,wq,0,qeps,dims,qpos,theta_scale,
             freq_scale,ext_factor,attn_factor,corr,nullptr,0,false,true,imrope,sections,factors);
        return;
    }
    if(threadIdx.x<4)head_scale[threadIdx.x]=value;
    const int lane=threadIdx.x;
    float4 mean;
    #pragma unroll
    for(int i=0;i<4;i++) {
        const uint2 words=((const uint2*)(base+int64_t(ids[i])*stride))[lane];
        union HalfWord {unsigned bits; half2 pair;};
        const HalfWord a{words.x},b{words.y};
        float4 x=make_float4(__low2float(a.pair),__high2float(a.pair),__low2float(b.pair),__high2float(b.pair));
        if(!i)mean=x;
        else {
            mean.x+=x.x;mean.y+=x.y;mean.z+=x.z;mean.w+=x.w;
        }
    }
    mean.x*=scale;mean.y*=scale;mean.z*=scale;mean.w*=scale;
    if(trace)((float4*)trace)[lane]=mean;
    __shared__ float scratch[32];
    __shared__ __align__(16) float normalized[128];
    float total=0.f;
    total+=mean.x*mean.x + mean.y*mean.y + mean.z*mean.z + mean.w*mean.w;
    total=sum_block<32>(total,scratch);
    const float inv=rsqrtf(total/128+eps);
    const float4 w=gamma[lane];
    const auto n=make_float4(inv*mean.x*w.x,inv*mean.y*w.y,inv*mean.z*w.z,inv*mean.w*w.w);
    ((float4*)normalized)[lane]=n;
    if(trace)((float4*)trace)[32+lane]=n;
    __syncwarp();
    half *row=dst+target[0]*stride;
    #pragma unroll
    for(int col=2*lane;col<128;col+=64){
        const int i=col-off;
        const bool rotate=i>=0 && i<dims;
        const int l=rotate?off+i/2:col, r=rotate?l+dims/2:col+1;
        float a=normalized[l], b=normalized[r];
        if(rotate){
            const int axis=rope_mrope_pos_idx(i,0,1,sections,imrope);
            const float angle=pos[axis]*powf(theta_scale,i/2.f);
            float c,s;
            rope_yarn<true>(angle/(factors?factors[i/2]:1.f),freq_scale,corr,i,ext_factor,attn_factor,c,s);
            // The original GP100 code rounds the two b-products first.
            // The output with a*sin must not fuse b*cos instead.
            const float u=__fmaf_rn(a,c,-__fmul_rn(b,s));
            const float v=__fmaf_rn(a,s, __fmul_rn(b,c));
            a=u;b=v;
        }
        if(trace){trace[256+l]=a;trace[256+r]=b;}
        if(layout.cap){
            const unsigned cell=unsigned(target[0]);
            dst[128*layout.pooled(cell,l)+l]=cast_word<half>(a);
            dst[128*layout.pooled(cell,r)+r]=cast_word<half>(b);
        }else{
            row[l]=cast_word<half>(a);
            row[r]=cast_word<half>(b);
        }
    }
}
struct R28Rotation {
    const float *input;
    void *output;
    int64_t in_stride,out_stride;
    const float *weight;
    int64_t weight_stride;
    float eps;
    int dims;
    const int32_t *pos;
    float theta,freq,ext,attn;
    rope_corr_dims corr;
    const int64_t *row;
    int cache_stride;
    bool neox,multi,imulti;
    mrope_sections sections;
    const float *factors;
};
template <int columns, int threads, bool Host,bool Prompt,typename D>
static __device__ __forceinline__ void r28_axis_row(const float *x, D *dst, int64_t input_stride,
        int64_t output_stride, const float *scale_weights, int64_t weight_stride, float eps,
        int dims, const int32_t *position, float theta_scale, float freq_scale, float ext_factor,
        float attn_factor, rope_corr_dims corr_dims, const int64_t *cache_row, int cache_stride, bool neox,
        bool mrope, bool imrope, mrope_sections sections, const float *factors, const int row) {
    const int tid = threadIdx.x;
    const float *input = x + row * input_stride;
    // The norm reduction already has a full CTA barrier. Keep each
    // received component for the second, rotary access at that barrier.
    __shared__ float stripe[Host?columns:1];
    static_assert(columns==threads && threads>32);
    const float *weights = scale_weights + row * weight_stride;
    D *out = dst + row * output_stride;
    if (cache_stride) out += cache_row[0] * cache_stride;
    __shared__ float scratch[32];
    float sum = 0.0f;
    // The scalar single-position schedule has 256 independent leaves.
    // The multi-position schedule accumulates four leaves 64 apart
    // before the two original warp totals. The remaining workers still
    // participate in the CTA barrier and rotate the normalized row.
    if constexpr(Prompt){
        if(tid<64){
            #pragma unroll
            for(int col=tid;col<columns;col+=64){
                const float v=Host?__ldcv(input+col):input[col];
                if constexpr(Host)stripe[col]=v;
                sum+=v*v;
            }
        }
        sum=sum_block<64>(sum,scratch);
    }else{
#pragma unroll
    for (int col = tid; col < columns; col += threads) {
        const float v = Host?__ldcv(input+col):input[col];
        if constexpr(Host)stripe[col]=v;
        sum += v * v;
    }
    sum = sum_block< threads>(sum, scratch);
    }
    if constexpr(Host)input=stripe;
    const float scale = rsqrtf(sum / columns + eps);
#pragma unroll
    for (int col = 2 * tid; col < columns; col += 2 * threads) {
        const bool rotate = col < dims;
        const int left = (neox || mrope) && rotate ? col / 2 : col;
        const int right = (neox || mrope) && rotate ? left + dims / 2 : col + 1;
        const float a = scale * input[left] * weights[left];
        const float b = scale * input[right] * weights[right];
        if (rotate) {
            const int axis = mrope ? rope_mrope_pos_idx(col,0,1,sections,imrope) : 0;
            const float theta_base = position[axis] * powf(theta_scale, col / 2.0f);
            const float ff = factors ? factors[col/2] : 1.0f;
            float c, s;
            rope_yarn<true>(theta_base/ff, freq_scale, corr_dims, col, ext_factor, attn_factor, c, s);
            out[left] = cast_word<D>(a * c - b * s);
            out[right] = cast_word<D>(a * s + b * c);
        } else {
            out[left] = cast_word<D>(a);
            out[right] = cast_word<D>(b);
        }
    }
}




struct R28ActiveRows {
    const int *pools,*picks;
    const float *scores;
    const int *tail;
    int *rows;
    half *mask;
    int n_top,n_tail,n_out,n_kv;
    int *limit;
    int start=0,span=-1,padding=0;
    const float *kv=nullptr;
    half2 *values=nullptr;
    const int64_t *cell=nullptr;
};

template<bool ExportLimit>
static __device__ __forceinline__ void r28_emit_rows(
        const int32_t * pools, const int32_t * picks, const float * scores, const int32_t * tail,
        int32_t * rows, half * mask, int n_top, int n_tail, int n_out, int n_kv,int * limit,int first,int span,int padding) {
    const int i = (blockIdx.x-18)*blockDim.x + threadIdx.x;
    if (i >= n_out) { return; }
    int row = 0;
    bool live = false;
    if (i < 4*n_top) {
        const int p = picks[i/4];
        const int index=4*p+i%4;
        row=span<0?pools[index]:(index<span?first+index:padding);
        live = fminf(fmaxf(scores[p] + 1.0f, 0.0f), 1.0f) == 1.0f;
    } else if (i < 4*n_top + n_tail) {
        row = tail[i - 4*n_top];
        live = row < n_kv;
    }
    rows[i] = live ? row : 0;

    mask[i] = __float2half(live ? 0.0f : -INFINITY);
    if constexpr (ExportLimit) {
        // The last tile has at most three actual tail cells. Its first warp
        // already knows their liveness. A live tail means this tile is last.
        const int lane = threadIdx.x;
        if ((blockIdx.x-18) == (n_out-1)/blockDim.x && lane < 32) {
            int last = n_out;
            if (!__ballot_sync(0xffffffffu,live)) {
                // A pool contributes four consecutive mask entries. Test 64
                // original picked scores per 256-entry tile from back to front.
                int tile = n_top/64;
                for (; tile > 0; --tile) {
                    const int first = (tile-1)*64+lane;
                    const float low = scores[picks[first]];
                    const float high = scores[picks[first+32]];
                    const bool a = fminf(fmaxf(low+1.0f,0.0f),1.0f)==1.0f;
                    const bool b = fminf(fmaxf(high+1.0f,0.0f),1.0f)==1.0f;
                    if (__ballot_sync(0xffffffffu,a || b)) break;
                }
                last = tile*256;
            }
            if (!lane) *limit = last;
        }
    }
}


template<bool WithRows,bool Host=false,bool Prompt=false,bool WriteOnly=false>
static __global__ void r28_rotate_heads(R28Rotation q,R28Rotation k,R28ActiveRows r) {
    if constexpr(WriteOnly){
        if(blockIdx.x==2){
            const auto *src=reinterpret_cast<const float2*>(r.kv)+threadIdx.x;
            auto v=Host?__ldcv(src):*src;
            r.values[256*r.cell[0]+threadIdx.x]=__floats2half2_rn(v.x,v.y);
            return;
        }
    }else if constexpr(WithRows){
        if(r.kv && blockIdx.x==18+r.n_out/256){
            const auto *src=reinterpret_cast<const float2*>(r.kv)+threadIdx.x;
            auto v=Host?__ldcv(src):*src;
            r.values[256*r.cell[0]+threadIdx.x]=__floats2half2_rn(v.x,v.y);
            return;
        }
        if(blockIdx.x>=18){
            // Every complete pool is selected when the request fits K.
            // Emit the full pools in chronological order followed by the same
            // reverse-order incomplete tail. Preserve score-based masking.
            if(!r.picks){
                const int i=(int(blockIdx.x)-18)*256+int(threadIdx.x);
                const int n=int(*r.cell)+1, complete=n&~3;
                const int row=i<complete?i:(i<n?r.tail[i-complete]:0);
                bool live=i<n;
                if(i<complete)live=fminf(fmaxf(r.scores[i>>2]+1.0f,0.0f),1.0f)==1.0f;
                r.rows[i]=live?row:0;
                r.mask[i]=__float2half(live?0.f:-INFINITY);
                if(!i)*r.limit=((n+31)>>5)<<5;
                return;
            }
            r28_emit_rows<true>(r.pools,r.picks,r.scores,r.tail,r.rows,r.mask,
                                r.n_top,r.n_tail,r.n_out,r.n_kv,r.limit,r.start,r.span,r.padding);
            return;
        }
    }
    const int block=blockIdx.x+(WriteOnly?16:0);
    if(block<16){
        r28_axis_row<256,256,Host,Prompt>(q.input,(float*)q.output,q.in_stride,q.out_stride,q.weight,q.weight_stride,q.eps,
            q.dims,q.pos,q.theta,q.freq,q.ext,q.attn,q.corr,q.row,q.cache_stride,q.neox,q.multi,q.imulti,
            q.sections,q.factors,block);
    }else{
        r28_axis_row<256,256,Host,Prompt>(k.input,(half*)k.output,k.in_stride,k.out_stride,k.weight,k.weight_stride,k.eps,
            k.dims,k.pos,k.theta,k.freq,k.ext,k.attn,k.corr,k.row,k.cache_stride,k.neox,k.multi,k.imulti,
            k.sections,k.factors,block-16);
    }
}


#include "p60_rank_core.cuh"


}}
