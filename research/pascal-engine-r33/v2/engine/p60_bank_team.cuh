#pragma once
#include "p60_rank_distribution.hpp"
#include "p60_branch_plan.cuh"
#include <stdexcept>
#include <cmath>
#include <limits>
#include <algorithm>
#include <numeric>
#include <utility>

namespace p60 { namespace placement {
// The head, attention and recurrent state retain their complete physical
// topology. Only remove devices from the expert fanout. Reserve and cost
// every new layout before accepting it. No expert page is duplicated.
struct BankPrice {
    int maximum=0;
    double submit=0;
    int experts,k;
    bool distribution=false;
    BankPrice(int e,int selected,bool allow,double issue):experts(e),k(selected){
        distribution=allow && std::getenv("P60_DISTRIBUTION_COST")!=nullptr;
        if(distribution)submit=issue;
        if(const char *s=std::getenv("P60_BANK_TEAM"))maximum=std::stoi(s);
        if(const char *s=std::getenv("P60_BANK_SUBMIT_US"))submit=std::stod(s);
        if(maximum<0 || maximum==1 || !std::isfinite(submit) || submit<0)
            throw std::invalid_argument("invalid bank budget");
    }
    template<class Cards,class Layout> double cost(const Cards &cards,const Layout &plan,int owner)const{
        if(distribution && plan.ranked){
            auto bank=std::find_if(plan.placement.banks.begin(),plan.placement.banks.end(),
                                   [&](const auto &b){return b.device==owner;});
            if(bank!=plan.placement.banks.end()){
                RankDistribution d{experts,k,{}};
                std::vector<double> estimates;
                auto enter=[&](const auto &b){
                    const auto it=std::find_if(cards.begin(),cards.end(),[&](const auto &c){return c.id==b.device;});
                    if(it==cards.end())throw std::logic_error("expert outside topology");
                    estimates.push_back(b.estimated_us);
                    d.add(b.count,b.estimated_us+std::max(0.,it->host_p90-it->host_median),
                          double(b.bytes)/b.count/it->bytes_us);
                };
                enter(*bank);
                for(const auto &b:plan.placement.banks)if(b.device!=owner)enter(b);
                Fanout priority;
                priority.fork("moe",int(estimates.size()),[&](int j){return estimates[j];});
                return d.finish(priority.order,submit);
            }
        }
        double origin=0;
        std::vector<double> peers;
        for(auto &b:plan.placement.banks){
            const auto it=std::find_if(cards.begin(),cards.end(),[&](const auto &d){return d.id==b.device;});
            if(it==cards.end())throw std::logic_error("bank outside topology");
            const auto service=b.estimated_us+std::max(0.,it->host_p90-it->host_median);
            if(b.device==owner)origin=service;
            else peers.push_back(service);
        }
        return Fanout::finish("moe",int(peers.size())+1,submit,
            [&](int j){return j?peers[j-1]:origin;});
    }
    template<class Cards,class Bind> auto choose(const Cards &cards,int owner,Bind bind)const{
        auto best=bind(cards);
        int n=int(cards.size());
        if(n<=1 || (!distribution && !submit && (!maximum || n<=maximum)))return best;
        const int limit=maximum?std::min(maximum,n):n;
        const int last=(submit || distribution)?2:limit;
        Cards active=cards;
        double price=n<=limit?cost(active,best,owner):std::numeric_limits<double>::infinity();
        int trials=1;
        // Bounded successive deletion. Keep the original topology order,
        // in particular CPU page offsets are independent of issue order.
        while(int(active.size())>last){
            Cards selected;
            decltype(best) pick;
            double score=std::numeric_limits<double>::infinity();
            for(size_t pos=0;pos<active.size();++pos){
                if(active[pos].id==owner)continue;
                Cards next=active;
                next.erase(next.begin()+pos);
                decltype(best) test;
                try{test=bind(next);}
                catch(const std::runtime_error&){continue;}
                if(test.placement.banks.size()!=next.size())continue;
                ++trials;
                const double t=cost(next,test,owner);
                if(t<score){
                    score=t;selected=std::move(next);pick=std::move(test);
                }
            }
            if(selected.empty())break;
            active=std::move(selected);
            if(int(active.size())<=limit && score<price){price=score;best=std::move(pick);}
        }
        if(!std::isfinite(price))throw std::runtime_error("bank budget cannot fit this topology");
        best.rank_budget=distribution && best.ranked && std::any_of(best.placement.banks.begin(),best.placement.banks.end(),[&](const auto &b){return b.device==owner;});
        best.team_trials=trials;best.team_us=price;best.submit_us=submit;
        return best;
    }
};
}} // p60::placement
