#pragma once
#include <algorithm>
#include <numeric>
#include <cmath>
#include <array>
// CPU shadow calculation only. Never submit expert reads or modify the graph.
struct Shadow {
    using vec=std::vector<float>;
    vec prior,weights[43],bias[43];
    int previous=-1;
    std::array<int,43> count{},correct{},control{};
    double seconds=0;
    static vec read(ggml_tensor *t){
        check(t && ggml_is_contiguous(t) && ggml_nelements(t)<=8*1024*1024,"layout");
        vec v(ggml_nelements(t));
        if(t->type==GGML_TYPE_F32) ggml_backend_tensor_get(t,v.data(),0,v.size()*4);
        else {
            std::vector<uint8_t> data(ggml_nbytes(t));
            ggml_backend_tensor_get(t,data.data(),0,data.size());
            auto f=ggml_get_type_traits(t->type)->to_float;
            check(f!=nullptr,"gate format");
            f(data.data(),v.data(),v.size());
        }
        return v;
    }
    vec current;
    static bool callback(ggml_tensor *t,bool ask,void *opaque){
        int l=-1,kind=0;
        if(sscanf(t->name,"ffn_norm-%d",&l)==1)kind=1;
        else if(sscanf(t->name,"ffn_moe_logits-%d",&l)==1)kind=2;
        else if(sscanf(t->name,"ffn_moe_probs_biased-%d",&l)==1)kind=3;
        else if(sscanf(t->name,"ffn_moe_topk-%d",&l)==1)kind=4;
        if(!kind || l<2 || l>=43)return false;
        if(ask)return true;
        auto &s=*static_cast<Shadow*>(opaque);
        auto start=Clock::now();
        if(kind==1)s.current=read(t);
        if(kind==2 && l>=3 && s.weights[l].empty())s.weights[l]=read(t->src[0]);
        if(kind==3 && s.bias[l].empty())s.bias[l]=read(t->src[1]);
        if(kind==4){
            if(l>=3 && s.previous==l-1){
                auto &w=s.weights[l];auto &b=s.bias[l];
                const size_t width=w.size()/256;
                check(width && s.current.size()==width*t->ne[1] && s.prior.size()==s.current.size()
                    && t->ne[0]==6 && t->type==GGML_TYPE_I32 && (b.empty()||b.size()==256),"shadow shape");
                for(int j=0;j<t->ne[1];++j){
                    int ids[6];
                    ggml_backend_tensor_get(t,ids,j*t->nb[1],sizeof(ids));
                    auto hits=[&](const vec &hidden){
                        std::array<std::pair<float,int>,256> rank;
                        for(int e=0;e<256;e++){
                            float z=std::inner_product(w.data()+e*width,w.data()+(e+1)*width,hidden.data()+j*width,0.f);
                            float score=std::sqrt(std::max(z,0.f)+std::log1p(std::exp(-std::abs(z))));
                            rank[e]={-(score+(b.empty()?0.f:b[e])),e};
                        }
                        std::partial_sort(rank.begin(),rank.begin()+6,rank.end());
                        int n=0;
                        for(int k=0;k<6;k++)n+=std::find(ids,ids+6,rank[k].second)!=ids+6;
                        return n;
                    };
                    s.count[l]+=6;
                    s.correct[l]+=hits(s.prior);
                    s.control[l]+=hits(s.current);
                }
            }
            s.prior=s.current;s.previous=l;
        }
        s.seconds+=elapsed(start);
        return true;
    }
    void report(){
        printf("OBSERVER %.6f\n",seconds);
        for(int i=3;i<43;i++)printf("LAYER %d %d %d %d\n",i,count[i],correct[i],control[i]);
    }
};
