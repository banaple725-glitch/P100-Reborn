#pragma once
// Small-head GQA, FP16 KV grouped as (dimension i,dimension i+32).
// Each warp handles 1, 2 or 4 different queries using one register copy
// of its key and value. Query order and rank-to-KV mapping do not change.
namespace p60 { namespace attention {
template<int Queries,int Warps>
static __device__ __forceinline__ void finish_cohort(Context x,float (&buf)[Queries][Warps][66],
                                                  int h,int w,int l,int part,int parts){
    // An eight-query block reuses each warp for a second output.
    // All reads are from completed, immutable per-warp reductions.
    #pragma unroll
    for(int g=w;g<Queries;g+=Warps){
        float mx=parts==1?x.sink[h+g]:-CUDART_INF_F;
        #pragma unroll
        for(int u=0;u<Warps;++u)mx=fmaxf(mx,buf[g][u][64]);
        float den=parts==1?__expf(x.sink[h+g]-mx):0,lo=0,hi=0;
        #pragma unroll
        for(int u=0;u<Warps;++u){
            float factor=submax(buf[g][u][64],mx);
            den+=buf[g][u][65]*factor;lo+=buf[g][u][l]*factor;hi+=buf[g][u][l+32]*factor;
        }
        if(parts==1){
            x.out[64*(h+g)+l]=lo/den;x.out[64*(h+g)+l+32]=hi/den;
        }else{
            auto *out=x.partial+66*((h+g)*parts+part);
            out[l]=lo;out[l+32]=hi;
            if(!l){out[64]=mx;out[65]=den;}
        }
    }
}
template<int Queries,int Warps=4,int Rows=1,int Update=0>
static __global__ void cohort(Context x,int ratio,int cap,int parts,float scale){
    const int h=(blockIdx.x/parts)*Queries,part=blockIdx.x%parts;
    const int t=threadIdx.x,w=t>>5,l=t&31;
    const int size=min(*x.position+1,cap);
    const int group=h/ratio;
    const auto *k=reinterpret_cast<const half2*>(x.keys)+size_t(group)*cap*32;
    const auto *v=reinterpret_cast<const half2*>(x.values)+size_t(group)*cap*32;
    float q0[Queries],q1[Queries],m[Queries],total[Queries],z0[Queries],z1[Queries];
    #pragma unroll
    for(int j=0;j<Queries;++j){
        q0[j]=x.qkv[(h+j)*64+l];q1[j]=x.qkv[(h+j)*64+l+32];
        m[j]=-CUDART_INF_F;total[j]=z0[j]=z1[j]=0.f;
    }
    int j=part*Warps+w;
    if constexpr(Rows>1){
        // Gather independent rows before the dependent shuffle tree. Each
        // original warp still visits the same keys, with the same update
        // sequence and the same eventual FP32 merge. Never load past size.
        const int stride=Warps*parts;
        for(;j+(Rows-1)*stride<size;j+=Rows*stride){
            half2 kpack[Rows],vpack[Rows];
            #pragma unroll
            for(int u=0;u<Rows;++u){
                const int index=(j+u*stride)*32+l;
                kpack[u]=__ldg(k+index);vpack[u]=__ldg(v+index);
            }
            float d[Rows][Queries];
            #pragma unroll
            for(int u=0;u<Rows;++u){
                float2 a=__half22float2(kpack[u]);
                #pragma unroll
                for(int r=0;r<Queries;++r)d[u][r]=a.x*q0[r]+a.y*q1[r];
            }
            #pragma unroll
            for(int step=16;step;step>>=1){
                #pragma unroll
                for(int u=0;u<Rows;++u){
                    #pragma unroll
                    for(int r=0;r<Queries;++r)d[u][r]+=__shfl_xor_sync(0xffffffffu,d[u][r],step);
                }
            }
            if constexpr(Update==2){
                // Acquire the group maximum first. Rescale the running
                // weighted sum once per group, keeping all arithmetic FP32.
                #pragma unroll
                for(int r=0;r<Queries;++r){
                    float next=m[r];
                    #pragma unroll
                    for(int u=0;u<Rows;++u)next=fmaxf(next,d[u][r]*scale);
                    float old=submax(m[r],next);
                    total[r]*=old;z0[r]*=old;z1[r]*=old;m[r]=next;
                }
                #pragma unroll
                for(int u=0;u<Rows;++u){
                    float2 b=__half22float2(vpack[u]);
                    #pragma unroll
                    for(int r=0;r<Queries;++r){
                        float value=__fmul_rn(d[u][r],scale);
                        float p=__expf(value-m[r]);
                        total[r]+=p;z0[r]+=p*b.x;z1[r]+=p*b.y;
                    }
                }
            }else{
                #pragma unroll
                for(int u=0;u<Rows;++u){
                    float2 b=__half22float2(vpack[u]);
                    #pragma unroll
                    for(int r=0;r<Queries;++r){
                        float value=d[u][r]*scale;
                        float next=fmaxf(m[r],value),p,old;
                        if constexpr(Update==1){
                            // A finite new score has either a unit weight or
                            // a unit old scale. An empty state gets exp(-inf).
                            float decay=__expf(-fabsf(m[r]-value));
                            p=value>=m[r]?1.f:decay;old=value>=m[r]?decay:1.f;
                        }else{
                            p=__expf(value-next);old=submax(m[r],next);
                        }
                        total[r]=total[r]*old+p;z0[r]=z0[r]*old+p*b.x;z1[r]=z1[r]*old+p*b.y;m[r]=next;
                    }
                }
            }
        }
    }
    for(;j<size;j+=Warps*parts){
        int i=j*32+l;
        float2 a=__half22float2(k[i]),b=__half22float2(v[i]);
        float d[Queries];
        #pragma unroll
        for(int r=0;r<Queries;++r)d[r]=a.x*q0[r]+a.y*q1[r];
        #pragma unroll
        for(int step=16;step;step>>=1){
            #pragma unroll
            for(int r=0;r<Queries;++r)d[r]+=__shfl_xor_sync(0xffffffffu,d[r],step);
        }
        #pragma unroll
        for(int r=0;r<Queries;++r){
            d[r]*=scale;
            float next=fmaxf(m[r],d[r]),p=__expf(d[r]-next),old=submax(m[r],next);
            total[r]=total[r]*old+p;z0[r]=z0[r]*old+p*b.x;z1[r]=z1[r]*old+p*b.y;m[r]=next;
        }
    }
    __shared__ float buf[Queries][Warps][66];
    #pragma unroll
    for(int j=0;j<Queries;++j){
        buf[j][w][l]=z0[j];buf[j][w][l+32]=z1[j];
        if(!l){buf[j][w][64]=m[j];buf[j][w][65]=total[j];}
    }
    __syncthreads();
    finish_cohort<Queries,Warps>(x,buf,h,w,l,part,parts);
}
// Divide one warp into query groups. Lanes in different groups read
// the same K and V words, so each instruction requests only the unique
// sectors. Moving the upper butterfly dimensions into registers preserves
// the order of the original 32-column dot product.
template<int Queries,int Warps=4>
static __global__ void subgroup(Context x,int ratio,int cap,int parts,float scale){
    static_assert(Queries==2 || Queries==4 || Queries==8);
    constexpr int lanes=32/Queries;
    const int h=(blockIdx.x/parts)*Queries,part=blockIdx.x%parts;
    const int t=threadIdx.x,w=t>>5,l=t&31,which=l/lanes,base=l%lanes;
    const int size=min(*x.position+1,cap),stride=parts*Warps;
    const int group=h/ratio;
    const auto *k=reinterpret_cast<const half2*>(x.keys)+size_t(group)*cap*32;
    const auto *v=reinterpret_cast<const half2*>(x.values)+size_t(group)*cap*32;
    float2 query[Queries],acc[Queries];
    #pragma unroll
    for(int i=0;i<Queries;++i){
        int z=(h+which)*64+base+i*lanes;
        query[i]=make_float2(x.qkv[z],x.qkv[z+32]);
        acc[i]=make_float2(0.f,0.f);
    }
    float m=-CUDART_INF_F,total=0.f;
    for(int j=part*Warps+w;j<size;j+=2*stride){
        half2 raw[2][Queries],weight[2][Queries];
        #pragma unroll
        for(int u=0;u<2;++u){
            int start=(u && j+stride<size?j+stride:j)*32+base;
            #pragma unroll
            for(int i=0;i<Queries;++i){
                raw[u][i]=__ldg(k+start+i*lanes);
                weight[u][i]=__ldg(v+start+i*lanes);
            }
        }
        float score[2];
        #pragma unroll
        for(int u=0;u<2;++u){
            float d[Queries];
            #pragma unroll
            for(int i=0;i<Queries;++i){
                const float2 a=__half22float2(raw[u][i]),q=query[i];
                d[i]=a.x*q.x+a.y*q.y;
            }
            if constexpr(Queries==2)score[u]=d[0]+d[1];
            else if constexpr(Queries==4)score[u]=(d[0]+d[2])+(d[1]+d[3]);
            else{
                // Restore XOR steps 16, 8 and 4 of the full dot product.
                const float a=d[0]+d[4],b=d[2]+d[6];
                const float c=d[1]+d[5],e=d[3]+d[7];
                score[u]=(a+b)+(c+e);
            }
        }
        #pragma unroll
        for(int step=lanes/2;step;step>>=1){
            #pragma unroll
            for(int u=0;u<2;++u)score[u]+=__shfl_xor_sync(0xffffffffu,score[u],step,lanes);
        }
        #pragma unroll
        for(int u=0;u<2;++u){
            if(u && j+stride>=size)break;
            const float a=score[u]*scale,decay=__expf(-fabsf(a-m));
            const float p=a>=m?1.f:decay,old=a>=m?decay:1.f;
            total=total*old+p;m=fmaxf(m,a);
            #pragma unroll
            for(int i=0;i<Queries;++i){
                const float2 b=__half22float2(weight[u][i]);
                acc[i].x=acc[i].x*old+p*b.x;
                acc[i].y=acc[i].y*old+p*b.y;
            }
        }
    }
    __shared__ float buf[Queries][Warps][66];
    #pragma unroll
    for(int i=0;i<Queries;++i){
        buf[which][w][base+i*lanes]=acc[i].x;
        buf[which][w][base+i*lanes+32]=acc[i].y;
    }
    if(!base){buf[which][w][64]=m;buf[which][w][65]=total;}
    __syncthreads();
    finish_cohort<Queries,Warps>(x,buf,h,w,l,part,parts);
}
static __device__ __forceinline__ void finish_sink(Context x,float (&state)[8][66],
        int h,int w,int l,float m,float den,float lo,float hi){
    state[w][l]=lo;state[w][l+32]=hi;
    if(!l){state[w][64]=m;state[w][65]=den;}
    __syncthreads();
    if(w)return;
    float maxv=x.sink[h];
    #pragma unroll
    for(int j=0;j<8;++j)maxv=fmaxf(maxv,state[j][64]);
    den=__expf(x.sink[h]-maxv);lo=0;hi=0;
    #pragma unroll
    for(int j=0;j<8;++j){
        float f=submax(state[j][64],maxv);
        den+=state[j][65]*f;lo+=state[j][l]*f;hi+=state[j][l+32]*f;
    }
    x.out[h*64+l]=lo/den;x.out[h*64+l+32]=hi/den;
}
// One lane fetches each (max,denominator) pair, broadcasts it to the
// other value columns, and retains the original eight independent sums.
// The final sink appears once in exactly the same warp-zero reduction.
template<int Parts>
static __global__ void merge_lanes(Context x){
    static_assert(Parts%8==0 && Parts<=256);
    constexpr int Rows=Parts/8;
    const int h=blockIdx.x,w=threadIdx.x>>5,l=threadIdx.x&31;
    const auto *buf=x.partial+h*Parts*66;
    __shared__ float state[8][66];
    const float2 stats=l<Rows?__ldg(reinterpret_cast<const float2*>(buf+(l*8+w)*66+64)):
                           make_float2(-CUDART_INF_F,0.f);
    float m=stats.x;
    #pragma unroll
    for(int d=16;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    float den=0,lo=0,hi=0;
    #pragma unroll
    for(int r=0;r<Rows;++r){
        const float *v=buf+(r*8+w)*66+l;
        const float a=__ldg(v),b=__ldg(v+32);
        float f=submax(__shfl_sync(0xffffffffu,stats.x,r),m);
        den+=__shfl_sync(0xffffffffu,stats.y,r)*f;lo+=a*f;hi+=b*f;
    }
    finish_sink(x,state,h,w,l,m,den,lo,hi);
}
// Merge partial accumulators in groups. Each of the eight warps owns
// a disjoint subset of the history. The sink is added only in warp zero.
static __global__ void merge_cohort(Context x,int parts){
    const int h=blockIdx.x,t=threadIdx.x,w=t>>5,l=t&31;
    auto *buf=x.partial+h*parts*66;
    __shared__ float state[8][66];
    float m=-CUDART_INF_F;
    for(int j=w;j<parts;j+=8)m=fmaxf(m,buf[j*66+64]);
    float den=0,lo=0,hi=0;
    for(int j=w;j<parts;j+=8){
        float f=submax(buf[j*66+64],m);
        den+=buf[j*66+65]*f;lo+=buf[j*66+l]*f;hi+=buf[j*66+l+32]*f;
    }
    finish_sink(x,state,h,w,l,m,den,lo,hi);
}
}}
