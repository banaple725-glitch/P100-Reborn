#pragma once
// SM60, FP16 matrices. The reduction order and operand conversions form the kernel ABI.
#include "p60_trees.cuh"
namespace p60 { namespace fast {
static __device__ uint4 r15_pack_vector(const float2 * p) {
    unsigned bits[4];
#pragma unroll
    for (int j=0; j<4; ++j) {
        const float2 x=p[j];
        const __half2_raw h=__floats2half2_rn(x.x,x.y);
        bits[j]=unsigned(h.x)|(unsigned(h.y)<<16);
    }
    return make_uint4(bits[0],bits[1],bits[2],bits[3]);
}

template<int Width, int Columns, int Rows, int Lanes, int Cache, bool ShareInput, bool InlineF32 = false>
static __global__ void r15_dense(const uint4 * __restrict__ weights,
                                 const uint4 * __restrict__ input,
                                 float * __restrict__ output, int nrows) {
    static_assert(Lanes == 32 || Lanes == 64);
    static_assert(Width % 512 == 0 || (Width==256 && Lanes==32));
    constexpr int vectors = Width / 8, ref_lanes = Width == 256 ? 32 : 64, parts = ref_lanes / Lanes;
    __shared__ uint4 packed[ShareInput ? Columns * vectors : 1];
    __shared__ float sums[Lanes == 64 ? Rows * Columns * 8 : 1];
    const int lane = threadIdx.x % Lanes;
    const int local = threadIdx.x / Lanes;
    const int row = blockIdx.x * Rows + local;
    if constexpr (ShareInput) {
        for (int i = threadIdx.x; i < Columns * vectors; i += Rows * Lanes) {
            if constexpr (InlineF32) packed[i] = r15_pack_vector(reinterpret_cast<const float2 *>(input)+4*i);
            else packed[i] = input[i];
        }
        __syncthreads();
    }
    half2 acc[Columns][parts][4]{};
    if (row < nrows) {
        const uint4 * wrow = weights + int64_t(row) * vectors;
#pragma unroll
        for (int begin = 0; begin < vectors; begin += ref_lanes) {
            uint4 w[parts];
#pragma unroll
            for (int p = 0; p < parts; ++p) {
                const uint4 * ptr = wrow + begin + lane + p * Lanes;
                if constexpr (Cache == 1) w[p] = __ldcg(ptr);
                else if constexpr (Cache == 2) w[p] = __ldcs(ptr);
                else w[p] = *ptr;
            }
#pragma unroll
            for (int p = 0; p < parts; ++p) {
                const unsigned v[4] = {w[p].x, w[p].y, w[p].z, w[p].w};
#pragma unroll
                for (int b = 0; b < Columns; ++b) {
                    const int at = b * vectors + begin + lane + p * Lanes;
                    uint4 x;
                    if constexpr (ShareInput) x=packed[at];
                    else if constexpr (InlineF32) x=r15_pack_vector(reinterpret_cast<const float2 *>(input)+4*at);
                    else x=input[at];
                    const unsigned a[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[b][p][j] += unpack_pair(v[j]) * unpack_pair(a[j]);
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < Columns; ++b) {
        float group[parts];
#pragma unroll
        for (int p = 0; p < parts; ++p) {
            float value[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 h = acc[b][p][j];
                value[j] = sum_xor<8>(__low2float(h) + __high2float(h));
            }
            group[p] = ((value[0] + value[2]) + (value[1] + value[3])) + 0.0f;
        }
        if constexpr (Lanes == 32) {
            float value = group[0];
            if constexpr (parts==2) value += group[1];
            value += __shfl_xor_sync(0xffffffff, value, 16);
            value += __shfl_xor_sync(0xffffffff, value, 8);
            if (lane == 0 && row < nrows) output[int64_t(b) * nrows + row] = value;
        } else {
            if (lane % 8 == 0) sums[(local * Columns + b) * 8 + lane / 8] = group[0];
        }
    }
    if constexpr (Lanes == 64) {
        __syncthreads();
        if (lane == 0 && row < nrows) {
#pragma unroll
            for (int b = 0; b < Columns; ++b) {
                const float * s = sums + (local * Columns + b) * 8;
                output[int64_t(b) * nrows + row] = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
            }
        }
    }
}
}} // namespace p60::fast
