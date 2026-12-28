#pragma once
#include "p60_kv.cuh"
namespace p60 {
struct AttentionIO {
    const float *q,*k,*v;
    half *keys,*values;
    float *scores,*y;
    size_t capacity;
};
struct StateIO {
    const float2 *query,*key;
    const float *value,*log_decay,*beta;
    const float2 *old_state;
    float2 *new_state;
    float *output;
};
namespace kernels {
static __global__ void append(AttentionIO a,int offset,int width){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<width){
        a.keys[size_t(offset)*width+j]=__float2half_rn(a.k[j]);
        a.values[size_t(offset)*width+j]=__float2half_rn(a.v[j]);
    }
}
static __global__ void qk(MixerSpec m,AttentionIO a,int n){
    int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,z=blockIdx.y;
    if(t>=n)return;
    int group=z/(m.heads/m.kv_heads);
    float val=dot(a.keys+(size_t(t)*m.kv_heads+group)*m.dim,a.q+z*m.dim,m.dim);
    if(!(threadIdx.x&31))a.scores[size_t(z)*m.length+t]=__fmul_rn(val,m.scale);
}
template<class Length>
static __global__ void weight(MixerSpec m,AttentionIO a,Length valid){
    const int n=valid;
    __shared__ float partial[8];
    int z=blockIdx.x;
    float *row=a.scores+size_t(z)*m.length;
    float mx=-CUDART_INF_F;
    for(int i=threadIdx.x;i<n;i+=256)mx=fmaxf(mx,row[i]);
    mx=block_value<true>(mx,partial);
    float sum=0.f;
    for(int i=threadIdx.x;i<n;i+=256){
        row[i]=expf(row[i]-mx);
        sum=__fadd_rn(sum,row[i]);
    }
    sum=block_value<false>(sum,partial);
    for(int i=threadIdx.x;i<n;i+=256)row[i]/=sum;
}
template<class Length>
static __global__ void value(MixerSpec m,AttentionIO a,Length valid){
    const int n=valid;
    int z=blockIdx.x,j=threadIdx.x;
    if(j>=m.dim)return;
    int group=z/(m.heads/m.kv_heads);
    float y=0.f;
    for(int t=0;t<n;++t)y=__fmaf_rn(a.scores[size_t(z)*m.length+t],
                __half2float(a.values[(size_t(t)*m.kv_heads+group)*m.dim+j]),y);
    a.y[z*m.dim+j]=y;
}
// Same four stages and FP32 order as the established four-tap GDN state.
static __device__ __forceinline__ float advance_sample(float *history,float x,const float4 *w,int j){
    auto f=w[j];auto *h=history+3*j;
    float v=__fmaf_rn(h[0],f.x,0.f);
    v=__fmaf_rn(h[1],f.y,v);v=__fmaf_rn(h[2],f.z,v);v=__fmaf_rn(x,f.w,v);
    h[0]=h[1];h[1]=h[2];h[2]=x;
    return act(__fadd_rn(v,0.f),Act::Silu);
}
static __device__ __forceinline__ float advance4(float *history,const float *input,const float4 *w,int j){
    return advance_sample(history,input[j],w,j);
}
static __global__ void history4(float *history,const float *input,const float4 *w,float *y,int width){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=width)return;
    y[j]=advance4(history,input,w,j);
}
static __device__ __forceinline__ float group4(float x){
    x=__fadd_rn(x,__shfl_xor_sync(0xffffffff,x,2,4));
    return __fadd_rn(x,__shfl_xor_sync(0xffffffff,x,1,4));
}
// The operation profile repeats the K/Q heads cyclically over the
// value heads. Preserve the native K16/V32 dispatch and the four-lane tree.
template<int FixedKeys>
static __global__ void delta(StateIO a,float scale,int keys){
    const int h=blockIdx.x,r=blockIdx.y*32+threadIdx.x/4,u=threadIdx.x&3;
    const int key=h%(FixedKeys?FixedKeys:keys);
    int d=h*128+r;
    __shared__ float2 q[64],k[64];
    int t=threadIdx.x;
    if(t<64)q[t]=a.query[64*key+t];
    else k[t-64]=a.key[64*key+t-64];
    __syncthreads();
    float2 s[16],z={};
    #pragma unroll
    for(int j=0;j<16;++j){
        int idx=u+j*4;
        s[j]=__ldcs(a.old_state+d*64+idx);
        z.x=__fmaf_rn(s[j].x,k[idx].x,z.x);
        z.y=__fmaf_rn(s[j].y,k[idx].y,z.y);
    }
    float decay=expf(a.log_decay[h]);
    float pred=__fadd_rn(group4(z.x),group4(z.y));
    float step=__fmul_rn(__fmaf_rn(-decay,pred,a.value[d]),a.beta[h]);
    z={};
    #pragma unroll
    for(int j=0;j<16;++j){
        int idx=u+j*4;
        s[j].x=__fmaf_rn(decay,s[j].x,__fmul_rn(k[idx].x,step));
        s[j].y=__fmaf_rn(decay,s[j].y,__fmul_rn(k[idx].y,step));
        z.x=__fmaf_rn(s[j].x,q[idx].x,z.x);
        z.y=__fmaf_rn(s[j].y,q[idx].y,z.y);
        __stcs(a.new_state+d*64+idx,s[j]);
    }
    float result=__fadd_rn(group4(z.x),group4(z.y));
    if(!u)a.output[d]=__fmul_rn(result,scale);
}
inline void delta_step(const MixerSpec &m,const StateIO &x,cudaStream_t s){
    const dim3 grid(m.heads,4);
    if(m.kv_heads==16)delta<16><<<grid,128,0,s>>>(x,m.scale,16);
    else delta<0><<<grid,128,0,s>>>(x,m.scale,m.kv_heads);
}
} // kernels
class Mixer {
    MixerSpec m;
    Choice kernel;
public:
    explicit Mixer(MixerSpec x):m(x),kernel(lookup(m.shape(active_capability()))){require(x.type!=Attention::QSA && kernel.impl!=Kernel::Unsupported,"mixer needs an indexed plan or a supported dense shape");}
    void step(const AttentionIO &a,int position,cudaStream_t st)const{
        require(kernel.impl==Kernel::GqaVec && position>=0 && position<m.length && a.capacity>=m.workspace() &&
                a.k && a.v && a.q && a.keys && a.values && a.scores && a.y && m.heads<=65535,"causal attention arguments");
        const int width=m.kv_heads*m.dim,n=position+1;
        kernels::append<<<div_up(width,128),128,0,st>>>(a,position,width);
        kernels::qk<<<dim3(div_up(n,4),m.heads),128,0,st>>>(m,a,n);
        kernels::weight<<<m.heads,256,0,st>>>(m,a,n);
        kernels::value<<<m.heads,256,0,st>>>(m,a,n);
        check(cudaPeekAtLastError());
    }
    void step(const StateIO &x,cudaStream_t st)const{
        require(kernel.impl==Kernel::GdnStep && x.query && x.key && x.value && x.log_decay &&
                x.beta && x.old_state && x.new_state && x.output,"GDN arguments");
        kernels::delta_step(m,x,st);check(cudaPeekAtLastError());
    }
    void history(float *history,const float *input,const float4 *weights,float *y,int width,cudaStream_t st)const{
        require(kernel.impl==Kernel::GdnStep && history && input && weights && y && width>0 && width<INT_MAX/3,"FIR arguments");
        kernels::history4<<<div_up(width,128),128,0,st>>>(history,input,weights,y,width);check(cudaPeekAtLastError());
    }
};
} // namespace p60

