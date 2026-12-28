#pragma once
namespace p60 { namespace fast {
// Each representative is a 256-byte row of 128 FP16 features. Permute
// its four 64-byte sectors among a quartet of representatives. The
// involution matches the XOR-16/8 query reduction lane layout.
static __host__ __device__ __forceinline__ unsigned sector_row(unsigned i,unsigned feature){
    return i^(feature>>5);
}
}}
