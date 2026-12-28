#pragma once
#include <stdexcept>
#include <type_traits>
namespace p60 { namespace relay {
// Pascal vector return specializations. These bounds only describe the
// compiled CUDA implementations. The physical shard count and order come
// from the chosen plan. A bucket never reads unused source lanes.
struct ReturnShape {
    static constexpr int bucket(int sources){
        return sources<1?0:sources<=4?4:sources<=8?8:sources<=10?10:sources<=16?16:0;
    }
    static bool accepts(int width,int sources){
        return width>0 && width%4==0 && bucket(sources)!=0;
    }
    static constexpr bool normalized(int width){
        return width==1024 || width==2048 || width==2880 || width==4096;
    }
    template<int N>using Size=std::integral_constant<int,N>;
    template<class Issue>static void sources(int n,Issue issue){
        switch(bucket(n)){
            case 4:issue(Size<4>{});break;
            case 8:issue(Size<8>{});break;
            case 10:issue(Size<10>{});break;
            case 16:issue(Size<16>{});break;
            default:throw std::invalid_argument("unbound return fan-in");
        }
    }
    template<class Issue>static void columns(int width,Issue issue){
        switch(width){
            case 1024:issue(Size<1024>{});break;
            case 2048:issue(Size<2048>{});break;
            case 2880:issue(Size<2880>{});break;
            case 4096:issue(Size<4096>{});break;
            default:throw std::invalid_argument("unbound return width");
        }
    }
};
}} // p60::relay

