#pragma once
#include "p60_trees.cuh"
namespace p60 {namespace fast {
template<int Threads, int Columns, bool StreamWeights = false, int InlineWidth = 0, bool Publish = false, class Output = float *>
static __global__ void gp100_dense_gemv(const uint4 * weights, const uint4 * packed, Output output,
                                      int width, int rows, int weight_stride, int output_stride) {
    constexpr int rows_per_block = 4;
    constexpr int threads_per_row = Threads / 4;
    constexpr int reference_warps = Threads / 32;
    __shared__ float warp_sums[rows_per_block][Columns][reference_warps];

    const int row_in_block = threadIdx.x / threads_per_row;
    const int row = blockIdx.x * rows_per_block + row_in_block;
    const int lane = threadIdx.x % threads_per_row;
    half2 partial[Columns][4]{};
    if (row < rows) {
        const uint4 * row_weights = weights + int64_t(row) * weight_stride;
        for (int col = lane; col < width; col += threads_per_row) {
            const uint4 weight = StreamWeights ? __ldcg(row_weights + col) : row_weights[col];
            const half2 half_weights[4] = {unpack_pair(weight.x), unpack_pair(weight.y),
                                         unpack_pair(weight.z), unpack_pair(weight.w)};
#pragma unroll
            for (int batch = 0; batch < Columns; ++batch) {
                uint4 value;
                if constexpr (InlineWidth != 0) {
                    static_assert(Columns == 1 && InlineWidth == threads_per_row);
                    const auto * input = reinterpret_cast<const float2 *>(packed);
                    unsigned int parts[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 v = input[4 * col + i];
                        const __half2_raw pair = __floats2half2_rn(v.x, v.y);
                        parts[i] = static_cast<unsigned int>(pair.x) | (static_cast<unsigned int>(pair.y) << 16);
                    }
                    value = make_uint4(parts[0], parts[1], parts[2], parts[3]);
                } else {
                    value = packed[batch * width + col];
                }
                const half2 activation[4] = {unpack_pair(value.x), unpack_pair(value.y),
                                            unpack_pair(value.z), unpack_pair(value.w)};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    partial[batch][i] += half_weights[i] * activation[i];
                }
            }
        }
    }

#pragma unroll
    for (int batch = 0; batch < Columns; ++batch) {
        float sums[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sums[i] = sum_xor<8>(__low2float(partial[batch][i]) + __high2float(partial[batch][i]));
        }
        if (lane % 8 == 0) {
            // The lower two shuffle levels and the zero-padded warp sum match MMVF.
            warp_sums[row_in_block][batch][lane / 8] = ((sums[0] + sums[2]) + (sums[1] + sums[3])) + 0.0f;
        }
    }
    __syncthreads();
    if constexpr (Publish) {
        static_assert(Threads==256 && Columns==1);
        const int index=blockIdx.x*rows_per_block+threadIdx.x;
        if(threadIdx.x<rows_per_block && index<rows){
#pragma unroll
        for (int batch = 0; batch < Columns; ++batch) {
            const float * sums = warp_sums[threadIdx.x][batch];
            float value;
            if constexpr (reference_warps == 8) {
                value = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
            } else {
                value = (sums[0] + sums[2]) + (sums[1] + sums[3]);
            }
            output[int64_t(batch) * output_stride + index] = value;
        }
    }
    }else if (lane == 0 && row < rows) {
#pragma unroll
        for (int batch = 0; batch < Columns; ++batch) {
            const float * sums = warp_sums[row_in_block][batch];
            float value;
            if constexpr (reference_warps == 8) {
                value = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
            } else {
                value = (sums[0] + sums[2]) + (sums[1] + sums[3]);
            }
            output[int64_t(batch) * output_stride + row] = value;
        }
    }
}
}} // namespace p60::fast
