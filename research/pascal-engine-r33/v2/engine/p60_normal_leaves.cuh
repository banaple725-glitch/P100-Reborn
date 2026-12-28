#pragma once
// Include after the active FieldMemory/FieldWeights definitions.
namespace p60 { namespace fast {
// One warp prepares each local value head with the original normalization
// and FP16 rounding. Read the immutable output matrix in parallel, then
// consume the eight packed heads directly from the CTA's shared storage.
// No second global kernel or inter-CTA dependencies are needed.
template<int Rows>static __global__ __launch_bounds__(Rows*16) void normal_leaves(
        FieldMemory<4> *p,const FieldWeights<4> *w,half2 *report,float epsilon,
        const uint4 *__restrict__ columns,float *__restrict__ out){
    static_assert(Rows==8 || Rows==16);
    constexpr int threads=Rows*16,blocks=2048/Rows;
    int t=threadIdx.x,b=blockIdx.x,lane=t&31;
    if(b>=blocks){
        // All Q/K history readers retired in the preceding state node.
        int tile=(b-blocks)*threads+t;
        auto *h=(float4*)p->history+3*tile;
        const float4 a=h[0],c=h[1],d=h[2],e=((const float4*)p->y)[tile];
        h[0]=make_float4(a.y,a.z,e.x,c.x);
        h[1]=make_float4(c.y,e.y,c.w,d.x);
        h[2]=make_float4(e.z,d.z,d.w,e.w);
        return;
    }
    __shared__ uint4 heads[128];
    __shared__ float leaves[2*Rows];
    uint4 stripe[8];
    const int id=b*Rows+t/16;
    #pragma unroll
    for(int j=0;j<8;++j)stripe[j]=__ldcs(columns+id*128+16*j+(t&15));
    const float4 gain=reinterpret_cast<const float4*>(w->scale)[lane];
    #pragma unroll
    for(int i=t;i<256;i+=threads){
        const float4 x=reinterpret_cast<const float4*>(p->attention)[i];
        const float4 g=reinterpret_cast<const float4*>(p->y+2048)[i];
        float sum=0.f;
        sum+=x.x*x.x+x.y*x.y+x.z*x.z+x.w*x.w;
        const float r=rsqrtf(sum_xor<32>(sum)/128+epsilon);
        const half2 a=__floats2half2_rn((r*x.x*gain.x)*(1.f/(1.f+expf(-g.x))),
                                        (r*x.y*gain.y)*(1.f/(1.f+expf(-g.y))));
        const half2 c=__floats2half2_rn((r*x.z*gain.z)*(1.f/(1.f+expf(-g.z))),
                                        (r*x.w*gain.w)*(1.f/(1.f+expf(-g.w))));
        auto *packet=reinterpret_cast<half2*>(heads);
        packet[2*i]=a;packet[2*i+1]=c;
        if(!b){
            const int j=(i>=128?768:0)+2*i;
            report[j]=a;report[j+1]=c;
        }
    }
    __syncthreads();
    half2 acc[4]{};
    #pragma unroll
    for(int j=0;j<8;++j){
        const uint4 x=heads[16*j+(t&15)],a=stripe[j];
        const unsigned vx[4]={x.x,x.y,x.z,x.w},va[4]={a.x,a.y,a.z,a.w};
        #pragma unroll
        for(int i=0;i<4;++i)acc[i]+=unpack_pair(va[i])*unpack_pair(vx[i]);
    }
    float z[4];
    #pragma unroll
    for(int i=0;i<4;++i)z[i]=sum_xor<8>(__low2float(acc[i])+__high2float(acc[i]));
    if(!(t&7))leaves[t>>3]=((z[0]+z[2])+(z[1]+z[3]))+0.f;
    __syncthreads();
    if(t<2*Rows)out[b*2*Rows+t]=leaves[t];
}
}}
