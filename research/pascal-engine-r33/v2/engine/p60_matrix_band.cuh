#pragma once
// Each group of four 16 KiB rows is interleaved by contiguous byte ranges.
// Address units match the data type used by the caller.
namespace p60 { namespace matrix {
template<unsigned Unit>
__host__ __device__ __forceinline__ unsigned four_row_offset(unsigned row,unsigned col,unsigned bytes){
    constexpr unsigned line=16384/Unit;
    if(!bytes)return row*line+col;
    const unsigned width=bytes/Unit;
    return (row/4)*(4*line)+(4*(col/width)+(row%4))*width+(col%width);
}
}}

