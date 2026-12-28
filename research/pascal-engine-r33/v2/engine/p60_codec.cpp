// Only GGUF vocabulary access. No execution context and no model layers are loaded here.
#include "llama.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: p60_codec encode|suffix|info|decode model.gguf");
        auto param = llama_model_default_params();
        param.vocab_only = true;
        param.n_gpu_layers = 0;
        using Model = std::unique_ptr<llama_model,decltype(&llama_model_free)>;
        Model model(llama_model_load_from_file(argv[2],param),llama_model_free);
        if (!model) throw std::runtime_error("cannot open GGUF vocabulary");
        const auto *v = llama_model_get_vocab(model.get());
        const auto n = llama_vocab_n_tokens(v);
        const std::string mode(argv[1]);
        if(mode=="info"){
            std::cout<<n<<'\n';
            for(int j=0;j<n;j++)if(llama_vocab_is_eog(v,j))std::cout<<j<<' ';
            std::cout<<'\n';
        }else if(mode=="encode" || mode=="suffix"){
            std::string text{std::istreambuf_iterator<char>(std::cin),std::istreambuf_iterator<char>()};
            if (text.empty() || text.size() >= INT_MAX-8u) throw std::runtime_error("invalid prompt length");
            std::vector<llama_token> ids(text.size()+8);
            const auto k = llama_tokenize(v,text.data(),int(text.size()),ids.data(),int(ids.size()),mode=="encode",mode=="encode");
            if (k<=0) throw std::runtime_error("tokenization failed");
            std::cout<<n<<'\n';
            for (int j=0;j<n;j++) if (llama_vocab_is_eog(v,j)) std::cout<<j<<' ';
            std::cout<<'\n';
            for (int j=0;j<k;j++) std::cout<<ids[j]<<' ';
            std::cout<<'\n';
        } else if (std::string(argv[1]) == "decode") {
            std::vector<llama_token> ids;
            int id;
            while (std::cin>>id) {
                if (id<0 || id>=n) throw std::runtime_error("token outside vocabulary");
                ids.push_back(id);
            }
            if (!std::cin.eof() || ids.size()>INT_MAX/8) throw std::runtime_error("invalid token stream");
            if (ids.empty()) return 0;
            std::vector<char> text(8*ids.size());
            auto render = [&]() {return llama_detokenize(v,ids.data(),int(ids.size()),text.data(),int(text.size()),true,false);};
            int count=render();
            if (count<0 && count!=-INT_MAX-1) {text.resize(-count);count=render();}
            if (count<0) throw std::runtime_error("detokenization failed");
            std::cout.write(text.data(),count);
        } else throw std::runtime_error("choose encode, suffix, info or decode");
        return std::cout?0:1;
    } catch (const std::exception &err) {
        std::cerr<<err.what()<<'\n';
        return 1;
    }
}
