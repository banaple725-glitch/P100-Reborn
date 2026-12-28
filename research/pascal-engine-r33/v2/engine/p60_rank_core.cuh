#pragma once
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
namespace sm60 {
static __device__ __forceinline__ uint2 byte_item(const uint2 *p){
    uint2 a;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                 :"=r"(a.x),"=r"(a.y):"l"(p):"memory");
    return a;
}

// Exact cut after dropping Shift suffix bits for grouping only. No assumed range of scores. There is a warp
// for every remaining item if count <= gridDim.x * 8. The original
// strict prefix and ordered final ties share a single output vector.
// Choose one legal order of the 512 original warp reservations, without
// changing any score, threshold, tie or ordering within a reservation.
// Strict winners precede the unresolved prefix, whose own order is unchanged.
static __device__ __forceinline__ int warp_base(const int *sizes,int item){
    int lane=threadIdx.x&31,offset=0;
    for(int i=lane;i<item;i+=32)offset+=__ldcg(sizes+i);
    #pragma unroll
    for(int bit=16;bit;bit>>=1)offset+=__shfl_xor_sync(0xffffffff,offset,bit);
    return offset;
}
template<unsigned Shift,bool Stable>
static __device__ __forceinline__ void finish_byte_pairs(
        const unsigned (&keys)[5],int first,int ncols,unsigned prefix,
        int rank,int k,int count,int *reserve,int *hist,int *dst,top_k_radix_state *state,unsigned *page){
    const int t=threadIdx.x,lane=t&31,warp=t>>5,b=blockIdx.x;
    const unsigned lower=(1u<<lane)-1;
    unsigned wins[5],same[5];
    int nwin=0,nsame=0;
    int *tail=reserve+1;
    auto *pairs=reinterpret_cast<uint2 *>(tail+1);
    hist[b*256+t]=0;
    #pragma unroll
    for(int j=0;j<5;j++){
        const unsigned head=keys[j]&(~0u<<Shift);
        const bool valid=first+32*j<ncols;
        wins[j]=__ballot_sync(0xffffffffu,valid && head>prefix);
        same[j]=__ballot_sync(0xffffffffu,valid && head==prefix);
        nwin+=__popc(wins[j]);nsame+=__popc(same[j]);
    }
    // Independent warp reservations for the final winners and the
    // unresolved group. No assumption about the order of incoming warps.
    if constexpr(Stable){
        if(!lane)reserve[1028+8*b+warp]=nwin;
    }else if(nwin){
        int offset=0;
        if(!lane)offset=atomicAdd(reserve,nwin);
        offset=__shfl_sync(0xffffffffu,offset,0);
        #pragma unroll
        for(int j=0;j<5;j++){
            if(wins[j]&(1u<<lane))dst[offset+__popc(wins[j]&lower)]=first+32*j;
            offset+=__popc(wins[j]);
        }
    }
    if(nsame){
        int offset=0;
        if(!lane)offset=atomicAdd(tail,nsame);
        offset=__shfl_sync(0xffffffffu,offset,0);
        #pragma unroll
        for(int j=0;j<5;j++){
            if(same[j]&(1u<<lane))pairs[offset+__popc(same[j]&lower)]=make_uint2(keys[j],first+32*j);
            offset+=__popc(same[j]);
        }
    }
    cooperative_groups::this_grid().sync();
    if constexpr(Stable){
    if(nwin){
        int offset=warp_base(reserve+1028,8*b+warp);
        #pragma unroll
        for(int j=0;j<5;j++){
            if(wins[j]&(1u<<lane))dst[offset+__popc(wins[j]&lower)]=first+32*j;
            offset+=__popc(wins[j]);
        }
    }
    }
    if(!b && t<64)page[2+t]=0;
    const int item=8*b+warp;
    if(item>=count)return;
    const uint2 self=byte_item(pairs+item);
    int higher=0,earlier=0,above_digit=0,at_digit=0;
    for(int i=0;i<count;i+=32){
        const bool valid=i+lane<count;
        const uint2 other=valid?byte_item(pairs+i+lane):make_uint2(0,0);
        higher+=__popc(__ballot_sync(0xffffffffu,valid && other.x>self.x));
        earlier+=__popc(__ballot_sync(0xffffffffu,valid && other.x==self.x && other.y<self.y));
        above_digit+=__popc(__ballot_sync(0xffffffffu,valid && (other.x>>8)>(self.x>>8)));
        at_digit+=__popc(__ballot_sync(0xffffffffu,valid && (other.x>>8)==(self.x>>8)));
    }
    if(!lane){
        // Every key matching the high 24 bits of the final threshold
        // populates the exact reference bin of its original 1280-column tile.
        if(above_digit<rank && rank<=above_digit+at_digit)
            atomicAdd(hist+(self.y/1280)*256+(self.x&255u),1);
        const int position=higher+earlier;
        if(position<rank)dst[k-rank+position]=int(self.y);
        if(position==rank-1){state[0]={self.x,~0u,rank-higher,0,0};page[0]=self.x;}
    }
}
}


// The parent TU supplies top_k_float_to_ordered, top_k_radix_state,
// warp_prefix_inclusive_sum, and cooperative_groups.
namespace sm60 {
// All resident CTAs recover their own threshold digit. There is no
// leader reading 64*256 histograms and publishing a second grid barrier.
// A separate 256-word row per pass avoids clearing live counts.
template<bool Stable>
static __global__ void rank_packs(const float *src,top_k_radix_state *state,
                                   int *hist,int ncols,int k,int *dst,unsigned *page){
    constexpr int tiles=64,threads=256,rounds=4;
    const auto grid=cooperative_groups::this_grid();
    const int t=threadIdx.x, lane=t%32, warp=t/32;
    const int block=blockIdx.x, first=1280*block+160*warp+lane;
    int *combined=hist+tiles*threads;
    int *reserve=combined+rounds*threads;
    if(!block && !t){reserve[0]=0;reserve[1]=0;}
    if(block<rounds)combined[block*threads+t]=0;
    // Retain the 64-row workspace and clear the unused histogram rows.
    for(int i=block+gridDim.x;i<tiles;i+=gridDim.x)hist[i*threads+t]=0;
    uint32_t keys[5];
    #pragma unroll
    for(int j=0;j<5;j++){
        int col=first+32*j;
        keys[j]=col<ncols?top_k_float_to_ordered(src[col]):0;
    }

    // Four exact high words per lane. A block may cap each contribution
    // at k because no bin with k entries can be strictly before the cut.
    // With 64 blocks and k==512 the sum is at most 32768; no low counter
    // can carry into its paired high counter. Refuse any saturated winner.
    static_assert(tiles==64);
    const int origin=int(page[0]>>16)-64;
    __shared__ unsigned bins16[128];
    if(t<128)bins16[t]=0;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<5;j++){
        const int band=min(127,int(keys[j]>>16)-origin);
        if(first+32*j<ncols && band>0)atomicAdd(&bins16[band],1u);
    }
    __syncthreads();
    if(t<64){
        const unsigned pair=min(bins16[2*t],512u)|(min(bins16[2*t+1],512u)<<16);
        if(pair)atomicAdd(page+2+t,pair);
    }
    grid.sync();
    const uint2 word=byte_item(reinterpret_cast<const uint2 *>(page+2)+(31-lane));
    const int a=int(word.y>>16),b=int(word.y&65535),c=int(word.x>>16),d=int(word.x&65535);
    const int sum=a+b+c+d;
    const int inc=warp_prefix_inclusive_sum<int,32>(sum),start=inc-sum;
    const bool found=start<k && inc>=k;
    const int left=k-start;
    const int cell=left<=a?0:left<=a+b?1:left<=a+b+c?2:3;
    const int inside=cell==0?a:cell==1?b:cell==2?c:d;
    const int offset=cell==0?0:cell==1?a:cell==2?a+b:a+b+c;
    // Only the winning lane is consumed. Its preceding count is <512.
    const unsigned answer=(unsigned(127-4*lane-cell)<<25)|(unsigned(inside)<<9)|
                          (unsigned(start+offset)&511u);
    const unsigned matches=__ballot_sync(0xffffffffu,found);
    const unsigned chosen=__shfl_sync(0xffffffffu,answer,(__ffs(matches)-1)&31);
    const int q=int(chosen>>25),size=int((chosen>>9)&65535u),before=int(chosen&511u);
    const bool admissible=matches && q>0 && q<127 && size<512 && size<=int(gridDim.x)*8;
    if(!block && !t)reserve[1026]=admissible?size:0;
    if(admissible){
        const unsigned prefix=unsigned(origin+q)<<16;
        finish_byte_pairs<16,Stable>(keys,first,ncols,prefix,k-before,k,size,reserve,hist,dst,state,page);
        return;
    }
    __shared__ int bins[threads], totals[8], selected[3];
    uint32_t prefix=0,mask=0;
    int rank=k;
    #pragma unroll 1
    for(int pass=0;pass<rounds;pass++){
        int shift=24-pass*8;
        bins[t]=0;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<5;j++){
            uint32_t key=keys[j];
            if(first+32*j<ncols && (key&mask)==prefix)atomicAdd(bins+((key>>shift)&255U),1);
        }
        __syncthreads();
        int local=bins[t];
        int *row=combined+threads*pass;
        if(local)atomicAdd(row+t,local);
        if(!shift)hist[threads*block+t]=local;
        grid.sync();
        if(pass==0 && !block && t<64)page[2+t]=0;
        // The same exact integer scan is replicated in each CTA.
        int digit=255-t;
        int count=row[digit];
        int inc=warp_prefix_inclusive_sum<int,32>(count);
        if(lane==31)totals[warp]=inc;
        __syncthreads();
        #pragma unroll
        for(int w=0;w<8;w++)if(w<warp)inc+=totals[w];
        int excl=inc-count;
        if(excl<rank && inc>=rank){
            selected[0]=digit;
            selected[1]=rank-excl;
            selected[2]=count;
        }
        __syncthreads();
        prefix|=uint32_t(selected[0])<<shift;
        mask|=255U<<shift;
        rank=selected[1];
        if(shift==16 && selected[2]<=int(gridDim.x)*8){
            finish_byte_pairs<16,Stable>(keys,first,ncols,prefix,rank,k,selected[2],reserve,hist,dst,state,page);
            return;
        }
    }

    // The four scans produce the same exact prefix on every block. Each
    // warp owns 160 consecutive columns. No consumer rereads the scores.
    if(!block && !t){state[0]={prefix,mask,rank,0,0};page[0]=prefix;}
    __shared__ int tie_count[8];
    const unsigned lower=(1u<<lane)-1;
    unsigned win[5],tie[5];
    int greater=0,equal=0;
    #pragma unroll
    for(int j=0;j<5;++j){
        const int col=first+32*j;
        win[j]=__ballot_sync(0xffffffff,col<ncols && keys[j]>prefix);
        tie[j]=__ballot_sync(0xffffffff,col<ncols && keys[j]==prefix);
        greater+=__popc(win[j]);
        equal+=__popc(tie[j]);
    }
    int group=0;
    if constexpr(Stable){
        if(!lane)reserve[1028+8*block+warp]=greater;
        grid.sync();
    }
    if(greater){
        if constexpr(Stable)group=warp_base(reserve+1028,8*block+warp);
        else{
            if(!lane)group=atomicAdd(reserve,greater);
            group=__shfl_sync(0xffffffff,group,0);
        }
        #pragma unroll
        for(int j=0;j<5;j++){
            if(win[j]&(1u<<lane))dst[group+__popc(win[j]&lower)]=first+32*j;
            group+=__popc(win[j]);
        }
    }
    if(!lane)tie_count[warp]=equal;
    if(!__syncthreads_or(equal))return;
    // Last-pass histograms are visible after the final digit fence.
    // Count ties from earlier blocks, then earlier warps, words and lanes.
    if(!equal)return;
    int skip=0;
    for(int b=lane;b<block;b+=32)
        skip+=static_cast<volatile int *>(hist)[threads*b+(prefix&255u)];
    for(int i=16;i;i>>=1)skip+=__shfl_xor_sync(0xffffffffu,skip,i);
    #pragma unroll
    for(int w=0;w<8;w++)if(w<warp)skip+=tie_count[w];
    #pragma unroll
    for(int j=0;j<5;j++){
        int at=skip+__popc(tie[j]&lower);
        if((tie[j]&(1u<<lane)) && at<rank)dst[k-rank+at]=first+j*32;
        skip+=__popc(tie[j]);
    }

}
}
