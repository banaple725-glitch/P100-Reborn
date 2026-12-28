#pragma once
#include <vector>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace p60 { namespace placement {
// Expected completion time of a multi-bank Top-K. A particular request
// always uses its own router. For placement only, give each unordered
// K-subset equal mass. The loads of two banks are NOT independent.
struct RankDistribution {
    struct Slice {
        int count;
        double base,per_row;
        std::vector<double> ways;
        double at(int r)const{return base+per_row*r;}
    };
    int experts,k;
    std::vector<Slice> parts;
    static std::vector<double> coefficients(int n,int k){
        std::vector<double> c(std::min(n,k)+1,1.);
        for(int j=1;j<int(c.size());++j)c[j]=c[j-1]*(n+1-j)/j;
        return c;
    }
    void add(int count,double original,double row){
        // Replace the one-sigma compute allowance used in the initial
        // greedy distribution. Retain its calibrated relay/launch price.
        const double p=double(count)/experts,mean=p*k;
        const double variance=experts>1?mean*(1.-p)*(experts-k)/(experts-1):0.;
        parts.push_back({count,original-row*(mean+std::sqrt(variance)),row,coefficients(count,k)});
    }
    template<class Order>double finish(const Order &order,double interval)const{
        const int n=int(parts.size());
        if(n!=int(order.size()) || k<1 || k>experts)throw std::logic_error("rank distribution shape");
        std::vector<double> start(n),cuts;
        int total=0;
        for(int j=0;j<n;++j){
            int i=order[j];
            const auto &p=parts[i];
            total+=p.count;
            start[i]=j*interval;
            for(int a=0;a<int(p.ways.size());++a)cuts.push_back(start[i]+p.at(a));
        }
        if(total!=experts)throw std::logic_error("rank distribution coverage");
        std::sort(cuts.begin(),cuts.end());
        cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
        const double ways=coefficients(experts,k).back();
        std::vector<double> a(k+1),b(k+1);
        double time=cuts[0];
        // At deadline t the coefficient of x^K in the product of
        // truncated binomials counts exactly the selections that fit.
        // Integrate 1-CDF between successive distinct completion times.
        for(size_t j=1;j<cuts.size();++j){
            const double t=cuts[j-1];
            std::fill(a.begin(),a.end(),0.);a[0]=1.;
            int hi=0;
            for(int i=0;i<n;++i){
                const auto &p=parts[i];
                if(start[i]+p.at(0)>t){a[k]=0.;break;}
                std::fill(b.begin(),b.end(),0.);
                int r=0;
                for(;r<int(p.ways.size()) && start[i]+p.at(r)<=t;r++)
                    for(int l=0;l<=hi && l+r<=k;++l)b[l+r]+=a[l]*p.ways[r];
                hi=std::min(k,hi+r-1);
                a.swap(b);
            }
            time+=(cuts[j]-t)*std::max(0.,1.-a[k]/ways);
        }
        return time;
    }
};
}} // p60::placement

