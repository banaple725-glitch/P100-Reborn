// Reuse the same grouped routed layer with a different mixer, without changing the experts.
void block_example(const std::string &directory,Registry &r,RouteSpec spec){
    const int h=256;
    const float eps=1.e-5f;
    LayerSpec layer{h,160,128,true,Act::Silu,spec};
    Params example(layer,false);
    std::vector<Device> cards;
    for(int d=0;d<3;d++)cards.push_back(query({d,64ull<<20,0,420000.,10000.,2.}));
    ExpertExecutor ex(layer,0,cards,example.view(),r,true,ReturnPolicy::RankedCopy);
    std::vector<float> gamma(h);
    for(auto &x:gamma)x=1.f+rnd();
    for(bool recurrent:{false,true}){
        const auto name=recurrent?"delta":"grouped-query";
        MixerSpec m=recurrent?MixerSpec{Attention::GDN,32,16,128,4,1.f/std::sqrt(128.f)}:
                                  MixerSpec{Attention::GQA,4,2,64,4,1.f/8.f};
        int dim=m.dim,width=m.heads*dim,kv=m.kv_heads*dim;
        auto output=weights(width*h);
        DecoderBlock block(ex,m,{output.data(),gamma.data(),eps},r);
        auto &prog=block.program();
        std::ofstream plan(directory+"/"+name+".plan");prog.dump(plan);
        plan.close();require(bool(plan),"block plan");
        int captured=std::count_if(prog.segments.begin(),prog.segments.end(),[](auto &g){return g.captured;});
        std::vector<float> q(recurrent?kv:width),k(kv),v(recurrent?width:kv),g(m.heads),beta(m.heads),skip(h);
        std::vector<half> K,V;
        std::vector<float> state(recurrent?width*dim:0);
        double err=0;
        int changes=0;
        std::vector<int> last;
        const auto inputs=block.input();
        auto put=[&](float *dst,std::vector<float> &a){
            for(auto &x:a)x=rnd();
            check(cudaMemcpyAsync(dst,a.data(),4*a.size(),cudaMemcpyHostToDevice,block.stream()));
        };
        for(int step=0;step<m.length;step++){
            put(inputs.q,q);put(inputs.k,k);put(inputs.v,v);put(inputs.residual,skip);
            if(recurrent){put(inputs.log_decay,g);put(inputs.beta,beta);}
            block.step();block.synchronize();
            auto got=readback(ex.selected(),spec.k);
            auto result=readback(block.output(),h);
            std::vector<float> mix(width);
            if(recurrent){
                for(int i=0;i<width;i++){
                    const int head=i/dim,base=(head%m.kv_heads)*dim;
                    auto row=state.data()+dim*i;
                    auto product=[&](const float *a){
                        float z[8]={};
                        for(int j=0;j<dim;++j)z[j%8]=std::fma(row[j],a[j],z[j%8]);
                        for(int t=4;t;t>>=1)for(int j=0;j<t;++j)z[j]+=z[j+t];
                        return z[0];
                    };
                    float decay=std::exp(g[head]),delta=std::fma(-decay,product(k.data()+base),v[i])*beta[head];
                    for(int j=0;j<dim;j++)row[j]=std::fma(decay,row[j],k[base+j]*delta);
                    mix[i]=product(q.data()+base)*m.scale;
                }
            }else{
                for(int j=0;j<kv;j++){K.push_back(__float2half(k[j]));V.push_back(__float2half(v[j]));}
                for(int j=0;j<m.heads;j++){
                    int group=j/(m.heads/m.kv_heads);
                    std::vector<float>a(step+1);float den=0;
                    for(int t=0;t<=step;t++){
                        a[t]=std::exp(m.scale*dot32(K.data()+t*kv+group*dim,q.data()+j*dim,dim));den+=a[t];
                    }
                    for(int t=0;t<=step;t++)for(int n=0;n<dim;n++)
                        mix[j*dim+n]+=a[t]/den*__half2float(V[t*kv+group*dim+n]);
                }
            }
            float total=0;
            for(int j=0;j<h;j++){
                skip[j]+=dot32(output.data()+j*width,mix.data(),width);
                total+=skip[j]*skip[j];
            }
            for(int j=0;j<h;j++)example.src[j]=skip[j]/std::sqrt(total/h+eps)*gamma[j];
            auto selected=example.sorted();auto y=example.reference(selected);
            std::vector<int> order;
            for(int j=0;j<spec.k;j++){require(got[j].id==selected[j].first,"block rank order");order.push_back(got[j].id);}
            if(step && order!=last)++changes;
            last=order;
            for(int j=0;j<h;j++)y[j]+=skip[j];
            err=std::max(err,distance(result,y));
        }
        std::cout<<"bound block "<<name<<" H="<<h<<" E="<<spec.experts<<" K="<<spec.k
            <<" steps="<<block.tokens()<<" nodes="<<prog.ops.size()<<" segments="<<prog.segments.size()
            <<" captured="<<captured<<" ordered_ids_equal=1 changes="<<changes<<" max_output_abs="<<err<<std::endl;
    }
}
