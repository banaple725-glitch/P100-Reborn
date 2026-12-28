#pragma once
#include "p60_sparse_kernels.cuh"
#include "p60_sparse_score.cuh"

// Two adjacent GQA heads, one physical K/V fetch. Each original 32-row
// softmax warp maps to four warps. During KQ they split two visits into
// 16-row strips. During V they split each parity into two D128 strips.
namespace p60 {namespace sparse {

static __device__ __forceinline__ float top(float previous,float point){
    #pragma unroll
    for(int j=0;j<8;j++){
        const float s=__shfl_sync(0xffffffffu,point,j,8);
        previous=fmaxf(previous,s+(3.0f*0.6931f));
    }
    previous=fmaxf(previous,__shfl_xor_sync(0xffffffffu,previous,8));
    return fmaxf(previous,__shfl_xor_sync(0xffffffffu,previous,16));
}

static __device__ __forceinline__ float update(float acc,float value,float w,float scale,bool first){
    return first ? __fmaf_rn(scale,acc,__fmul_rn(value,w)) : __fmaf_rn(value,w,acc);
}

template<int Rows,int Hint>
static __global__ __launch_bounds__(512) void head_horizon(
        const float2 *__restrict__ query,const char *__restrict__ keys,
        const char *__restrict__ values,const half *__restrict__ mask,
        const int *__restrict__ limit,const int *__restrict__ rows,
        float *__restrict__ dst,float2 *__restrict__ meta,
        int qstride,float scale){
    const int lane=threadIdx.x,warp=threadIdx.y,role=warp&3,group=warp>>2;
    const int part=blockIdx.y,n=gridDim.y,head=2*blockIdx.x,kv=(head>>3)*512;
    const int base=part*128+group*32;
    const int live=*limit,visits=int(base<live)+int(base+128*n<live);
    // Rows and scores are always indexed in the original logical order.
    const int local=group*64,first=(role>>1)*32+(role&1)*16+(lane>>4)*8;
    __shared__ unsigned physical[256];
    __shared__ float score[2][256],peak[2][4],mass[2][4],rescale[2][8];
    __shared__ __align__(16) float parities[2][8][256];
    if((role>>1)<visits){
        const int slot=local+first;
        const int start=base+(role>>1)*128*n+(role&1)*16+(lane>>4)*8;
        const int col=lane&15;
        const unsigned offset=unsigned(max(rows[start+(col&7)],0))<<10;
        if(col<8)physical[slot+col]=offset;
        float2 q[2][8];
        #pragma unroll
        for(int h=0;h<2;h++){
            const auto *src=reinterpret_cast<const float4 *>(query+int64_t(head+h)*qstride);
            #pragma unroll
            for(int g=0;g<4;g++){
                const float4 x=__ldg(src+16*g+col);
                q[h][2*g]=make_float2(x.x*scale,x.y*scale);
                q[h][2*g+1]=make_float2(x.z*scale,x.w*scale);
            }
        }
        float left=0.f,right=0.f;
        // Gather a small set of independent physical K rows before the
        // first dependent float conversion. Lane 2*r and XOR order for
        // every logical recipient are inherited from the strip path.
        #pragma unroll 1
        for(int block=0;block<8;block+=Rows){
            uint2 packet[Rows][4];
            #pragma unroll
            for(int r=0;r<Rows;r++){
                const unsigned loc=__shfl_sync(0xffffffffu,offset,block+r,16);
                const auto *src=reinterpret_cast<const uint2 *>(keys+kv+loc)+col;
                #pragma unroll
                for(int g=0;g<4;g++)packet[r][g]=__ldg(src+16*g);
                if constexpr(Hint){
                    // Every 16-lane group addresses one 512-byte V row.
                    // Issue only for a row that this warp actually visits.
                    if(Hint==1 || block<4)
                        asm volatile("prefetch.global.L2 [%0];"::"l"(values+kv+loc+32*col));
                }
            }
            #pragma unroll
            for(int r=0;r<Rows;r++){
            const int row=block+r;
            float a=0.f,b=0.f;
            #pragma unroll
            for(int g=0;g<4;g++){
                half2 pair[2];
                memcpy(pair,packet[r]+g,sizeof(pair));
                #pragma unroll
                for(int j=0;j<2;j++){
                    const float2 k=__half22float2(pair[j]);
                    dot2(a,k,q[0][2*g+j]);
                    dot2(b,k,q[1][2*g+j]);
                }
            }
            // Lane 2*r is exactly the original logical low history for
            // recipient r. XOR 8,4,2 preserve the two histories and XOR 1
            // joins low+high, in that order, on the even recipient.
            a=fast::sum_xor<16>(a);
            b=fast::sum_xor<16>(b);
            if(col==2*row){left=a;right=b;}
        }
        }
        if(!(col&1)){
            const float bias=__half2float(mask[start+(col>>1)]);
            score[0][slot+(col>>1)]=left+bias;
            score[1][slot+(col>>1)]=right+bias;
        }
    }
    __syncthreads();

    // Only two warps compute weights. Every row keeps its original
    // dependency on the previous visit's max, denominator and V history.
    const int odd=role>>1;
    const int coord=(role&1)*32+lane;
    const char *v=values+kv;
    uint2 warm[4];
    if(visits){
        #pragma unroll
        for(int i=0;i<4;i++)
            warm[i]=__ldg(reinterpret_cast<const uint2 *>(v+physical[local+2*i+odd])+coord);
    }
    float den=0.f;
    if(role<2){
        float best=-FLT_MAX/2.f;
        #pragma unroll 1
        for(int p=0;p<visits;p++){
            const int at=local+32*p+lane;
            const float value=score[role][at];
            const float next=top(best,value);
            const float change=expf(best-next),w=expf(value-next);
            best=next;
            den=__fmaf_rn(den,change,w);
            score[role][at]=w;
            if(!lane)rescale[role][group*2+p]=change;
        }
        if(!lane)peak[role][group]=best;
    }
    __syncthreads();

    float hi[2],post[2];
    #pragma unroll
    for(int h=0;h<2;h++){
        hi[h]=fast::max_xor<32>(lane<4?peak[h][lane]:-FLT_MAX/2.f);
        post[h]=expf(peak[h][group]-hi[h]);
    }
    if(role<2){
        const float adjusted=__fmul_rn(den,role?post[1]:post[0]);
        const float sum=fast::sum_xor<32,true>(adjusted);
        if(!lane)mass[role][group]=sum;
    }
    float2 a[2]={},b[2]={};
    #pragma unroll 1
    for(int p=0;p<visits;p++){
        const float sa=rescale[0][2*group+p],sb=rescale[1][2*group+p];
        #pragma unroll 1
        for(int tile=0;tile<4;tile++){
            const int key=local+32*p+8*tile+odd;
            // The first four loads overlapped the two softmax warps.
            // Subsequent 4-row packets follow the original even/odd order.
            if(p || tile){
                #pragma unroll
                for(int j=0;j<4;j++)
                    warm[j]=__ldg(reinterpret_cast<const uint2 *>(v+physical[key+2*j])+coord);
            }
            #pragma unroll
            for(int j=0;j<4;j++){
                const float wa=score[0][key+2*j],wb=score[1][key+2*j];
                half2 pair[2];memcpy(pair,warm+j,sizeof(pair));
                #pragma unroll
                for(int d=0;d<2;d++){
                    const float2 x=__half22float2(pair[d]);
                    const bool first_term=!tile && !j;
                    a[d].x=update(a[d].x,x.x,wa,sa,first_term);
                    a[d].y=update(a[d].y,x.y,wa,sa,first_term);
                    b[d].x=update(b[d].x,x.x,wb,sb,first_term);
                    b[d].y=update(b[d].y,x.y,wb,sb,first_term);
                }
            }
        }
    }
    const int history=2*group+odd;
    reinterpret_cast<float4 *>(parities[0][history])[coord]=make_float4(
        __fmul_rn(a[0].x,post[0]),__fmul_rn(a[0].y,post[0]),
        __fmul_rn(a[1].x,post[0]),__fmul_rn(a[1].y,post[0]));
    reinterpret_cast<float4 *>(parities[1][history])[coord]=make_float4(
        __fmul_rn(b[0].x,post[1]),__fmul_rn(b[0].y,post[1]),
        __fmul_rn(b[1].x,post[1]),__fmul_rn(b[1].y,post[1]));
    __syncthreads();

    const int h=warp>>3,index=(warp&7)*32+lane;
    const int out=(head+h)*n+part;
    float value=0.f;
    #pragma unroll
    for(int k=0;k<8;k++)value=__fadd_rn(value,parities[h][k][index]);
    dst[256*out+index]=value;
    if(!(warp&7)){
        const float total=fast::sum_xor<32>(lane<4?mass[h][lane]:0.f);
        if(!lane)meta[out]=make_float2(h?hi[1]:hi[0],total);
    }
}

template<int Rows,int Hint>
static inline void launch(cudaStream_t stream,const float2 *q,const char *k,
        const char *v,const half *mask,const int *limit,const int *rows,
        float *dst,float2 *meta,int qstride,float scale,int parts){
    head_horizon<Rows,Hint><<<dim3(8,parts),dim3(32,16),0,stream>>>(
        q,k,v,mask,limit,rows,dst,meta,qstride,scale);
}


template<bool Host=false,int MaxParts=9>static __global__ void combine(const float *values,const float2 *states,const float *gate,half *out,int splits,fast::SparseCursor *cursor,int cap){
    const unsigned t=threadIdx.x,h=blockIdx.x;
    const float g=Host?__ldcv(gate+2*h*256+t):gate[2*h*256+t];
    if(h==0 && t==0)cursor->set(int(cursor->cell)+1,cap);
    __shared__ float2 stats[MaxParts];
    if(t<unsigned(splits))stats[t]=states[h*splits+t];
    __syncthreads();
    float peak=stats[0].x;
    for(int i=1;i<splits;++i)peak=fmaxf(peak,stats[i].x);
    float numerator=0.f,denominator=0.f;
    for(int i=0;i<splits;++i){
        const float scale=expf(stats[i].x-peak);
        numerator+=scale*values[(h*splits+i)*256+t];
        denominator+=scale*stats[i].y;
    }
    const float base=numerator==0.f && denominator==0.f ? 0.f : numerator/denominator;
    out[h*256+t]=__float2half_rn((1.f/(1.f+expf(-g)))*base);
}
}}
