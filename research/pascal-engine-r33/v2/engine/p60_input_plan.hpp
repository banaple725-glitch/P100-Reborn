#pragma once
#include "p60_registry.hpp"

namespace p60 {
// Panels are spans of already supplied input. No generated position can
// enter a panel. The last known token is either the last column of the
// final input panel (hybrid) or an independent decode-shaped step (GQA).
struct InputPlan {
    int positions,block,batched,tail;
    static InputPlan partition(int n,int width,bool last_separate){
        require(n>0 && width>=0,"invalid prompt partition");
        int eligible=n-int(last_separate);
        int count=width?eligible:0;
        int final=count?1+(count-1)%width:0;
        return {n,width,count,final};
    }
    int panels()const{return batched?1+(batched-1)/block:0;}
    int final_start()const{return batched-tail;}
    bool terminal_vector(int max_columns)const{return tail>=2 && tail<=max_columns;}
    int rows(int offset)const{
        require(offset>=0 && offset<batched,"prompt position outside partition");
        return std::min(block,batched-offset);
    }
    // Only completely known positions are candidates for a panel.
    // A phase-bound terminal tile is issued by the scalar span using
    // its own prefill arithmetic. It must not be consumed twice.
    struct Batch {int offset,count,ordinal;};
    template<class Run>int submit(bool hold_terminal,Run run)const{
        const int end=hold_terminal?final_start():batched;
        int next=0,ordinal=0;
        while(next<end){
            const int n=rows(next);
            require(n>0 && n<=end-next,"prefill overlaps a phase boundary");
            run(Batch{next,n,ordinal++});
            next+=n;
        }
        return next;
    }
    void dump(std::ostream &out)const{
        out<<"input_panels positions="<<positions<<" block="<<block<<" panels="<<panels()
           <<" batched="<<batched<<" last_width="<<tail<<" trailing_steps="<<positions-batched<<"\n";
    }
};
} // namespace p60
