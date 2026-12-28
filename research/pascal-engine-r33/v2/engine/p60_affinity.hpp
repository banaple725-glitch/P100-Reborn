#pragma once
#include "p60_registry.hpp"
#include <numeric>

namespace p60 { namespace placement {
// The returned order maps each physical row of the original capacity plan
// to a logical expert. Logits and all routing comparisons stay logical.
struct ExpertOrder {
    std::vector<int> logical;
    double initial=0,assigned=0;
};
template<class Read>inline ExpertOrder spread_rows(int n,int hidden,const std::vector<Bank> &banks,Read read){
    ExpertOrder result;
    const int parts=int(banks.size());
    if(parts<=1)return result;
    if(n<parts || hidden<=0)throw std::invalid_argument("invalid expert geometry");
    std::vector<int> original(n),group(n,-1),sizes(parts),ids(n);
    int filled=0;
    for(int j=0;j<parts;++j){
        const auto &b=banks[j];
        if(b.begin!=filled || b.count<=0 || b.count>n-filled)throw std::invalid_argument("invalid expert capacity");
        std::fill_n(original.begin()+filled,b.count,j);
        filled+=b.count;
    }
    if(filled!=n)throw std::invalid_argument("incomplete expert directory");
    std::vector<double> norm(size_t(n)*hidden),mean(hidden),cost(size_t(n)*n),degree(n);
    for(size_t i=0;i<norm.size();++i){
        const double v=read(i);
        if(!std::isfinite(v))throw std::invalid_argument("nonfinite router weight");
        norm[i]=v;mean[i%hidden]+=v;
    }
    for(auto &v:mean)v/=n;
    for(int i=0;i<n;++i){
        auto *row=norm.data()+size_t(i)*hidden;
        double length=0.;
        for(int k=0;k<hidden;++k){
            row[k]-=mean[k];length+=row[k]*row[k];
        }
        length=std::max(1e-30,std::sqrt(length));
        for(int k=0;k<hidden;++k)row[k]/=length;
        for(int j=0;j<i;++j){
            const auto *other=norm.data()+size_t(j)*hidden;
            double v=0.;
            for(int k=0;k<hidden;++k)v+=row[k]*other[k];
            if(v<=0)continue;
            const double c=v*v;
            cost[size_t(i)*n+j]=cost[size_t(j)*n+i]=c;
            degree[i]+=c;degree[j]+=c;
            if(original[i]==original[j])result.initial+=c;
        }
    }
    std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return degree[a]>degree[b];});
    std::vector<double> sums(size_t(n)*parts);
    auto at=[&](int i,int j)->double&{return sums[size_t(i)*parts+j];};
    for(int i:ids){
        int pick=-1;
        for(int j=0;j<parts;++j){
            if(sizes[j]>=banks[j].count)continue;
            if(pick<0 || at(i,j)<at(i,pick) || (at(i,j)==at(i,pick) &&
                    int64_t(sizes[j])*banks[pick].count<int64_t(sizes[pick])*banks[j].count))pick=j;
        }
        if(pick<0)throw std::logic_error("exhausted expert capacity");
        group[i]=pick;++sizes[pick];
        for(int j=0;j<n;++j)at(j,pick)+=cost[size_t(i)*n+j];
    }
    // Only exchanges are used after the initial fill. Strict improvement
    // leaves the planner's exact per-device capacity and byte count intact.
    for(;;){
        int x=-1,y=-1;double best=-1e-10;
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
            int a=group[i],b=group[j];
            if(a==b)continue;
            double change=at(i,b)-at(i,a)+at(j,a)-at(j,b)-2*cost[size_t(i)*n+j];
            if(change<best){best=change;x=i;y=j;}
        }
        if(x<0)break;
        for(int k=0;k<n;++k){
            double v=cost[size_t(y)*n+k]-cost[size_t(x)*n+k];
            at(k,group[x])+=v;at(k,group[y])-=v;
        }
        std::swap(group[x],group[y]);
    }
    for(int i=0;i<n;++i)result.assigned+=0.5*at(i,group[i]);
    if(result.assigned>=result.initial-1e-10){result.assigned=result.initial;return result;}
    result.logical.resize(n);
    std::fill(sizes.begin(),sizes.end(),0);
    for(int i=0;i<n;++i){
        const int j=group[i];
        if(sizes[j]>=banks[j].count)throw std::logic_error("expert placement overflow");
        result.logical[banks[j].begin+sizes[j]++]=i;
    }
    return result;
}
}} // namespace p60::placement