#pragma once
#include "prefix.hpp"
using ids_t=prefix_slot::tokens;
static ids_t tokenize(const llama_vocab *v,const std::string &s){
    ids_t ids(1024);
    int n=llama_tokenize(v,s.data(),int(s.size()),ids.data(),int(ids.size()),true,false);
    check(n>0 && n<1024,"tokenize");
    ids.resize(n);
    return ids;
}
static void queries(llama_context *ctx,const llama_vocab *v,char arm){
    const bool held=arm>='0' && arm<='9';
    const bool reuse=arm=='B'||arm=='9';
    prefix_slot cache(ctx);
    const std::string prefix=held?"Return only the numeric answer.\n":"Correct spelling only. Preserve names and punctuation.\n";
    auto common=tokenize(v,prefix);
    auto split=common.size();
    for(const std::string s:held?std::vector<std::string>{"7+4","9*3"}:std::vector<std::string>{"Blu skye","A smal fox"}){
        auto ids=tokenize(v,prefix+s);
        check(prefix_slot::matches(common,ids,split,1) && ids.size()+3<=llama_n_ctx(ctx),"boundary");
        auto t=Clock::now();
        bool hit=reuse && cache.restore(ids,split);
        if(!hit){
            llama_memory_clear(llama_get_memory(ctx),true);
            check(!llama_decode(ctx,llama_batch_get_one(ids.data(),int(split))),"prefix");
            llama_synchronize(ctx);
            if(reuse) check(cache.capture(ids,split),"snapshot");
        }
        auto prefix_time=elapsed(t);
        check(!llama_decode(ctx,llama_batch_get_one(ids.data()+split,int(ids.size()-split))),"suffix");
        auto sampler=llama_sampler_init_greedy();
        llama_token id=llama_sampler_sample(sampler,ctx,-1);
        ids_t out{id};
        auto first=Clock::now();
        for(int i=0;i<3;i++){
            check(!llama_decode(ctx,llama_batch_get_one(&id,1)),"decode");
            id=llama_sampler_sample(sampler,ctx,-1);
            out.push_back(id);
        }
        printf("QUERY %zu %zu %d %zu %.6f %.6f %.6f\n",split,ids.size(),int(hit),cache.data.size(),
               prefix_time,std::chrono::duration<double>(first-t).count(),elapsed(first));
        printf("TOKENS");
        for(auto x:out)printf(" %d",x);
        printf("\n");
        llama_sampler_free(sampler);
    }
}
