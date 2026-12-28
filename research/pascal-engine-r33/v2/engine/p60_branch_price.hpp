#pragma once
#include <algorithm>
#include <array>

namespace p60 { namespace placement {
// The latency entry is already a round trip over a directed CPU relay.
// Extrapolate only the payload difference and charge upstream port sharing
// once, independently of the number of consumers of the returned values.
inline double bridge_price(double bytes,double bytes_us,double reference,double median,double p90){
    const double wire=bytes/bytes_us;
    return (reference?std::max(wire,median+(bytes-reference)/bytes_us):wire)+(p90-median);
}
inline double branch_price(double body,double transfer,double bytes,double bytes_us,int siblings){
    return body+transfer+bytes*siblings/(2*bytes_us);
}
struct BranchPrice {
    int id;
    double cost;
};
template<size_t N>
inline void longest_first(std::array<BranchPrice,N> &branches){
    std::stable_sort(branches.begin(),branches.end(),[](auto a,auto b){return a.cost>b.cost;});
}
}} // namespace p60::placement

