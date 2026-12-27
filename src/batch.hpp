#pragma once
#include "workload.hpp"
static void jobs(llama_context *ctx,const llama_vocab *v,bool grouped){
    ids_t a=tokenize(v,"A blue bird flew over the lake and landed on"),
          b=tokenize(v,"A red bird flew over the lake and landed on");
    check(a.size()==b.size() && a.size()*2<=32,"two equal requests");
    auto batch=llama_batch_init(32,0,1);
    auto begin=Clock::now();
    for(int first=0;first<2;first+=grouped?2:1){
        const int width=grouped?2:1;
        llama_memory_clear(llama_get_memory(ctx),true);
        ids_t out[2];
        for(int step=0;step<=3;step++){
            batch.n_tokens=0;
            for(int i=0;i<width;i++){
                const auto &text=(i+first==0)?a:b;
                for(int j=0;j<(step?1:int(text.size()));j++){
                    int t=batch.n_tokens++;
                    batch.token[t]=step?out[i].back():text[j];
                    batch.pos[t]=step?int(text.size())+step-1:j;
                    batch.n_seq_id[t]=1;
                    batch.seq_id[t][0]=i;
                    batch.logits[t]=step||j+1==text.size();
                }
            }
            check(llama_decode(ctx,batch)==0,"multi decode");
            for(int i=0;i<width;i++){
                auto sampler=llama_sampler_init_greedy();
                out[i].push_back(llama_sampler_sample(sampler,ctx,i-width));
                llama_sampler_free(sampler);
            }
            if(!step)printf("BATCH_FIRST %d %.6f\n",width,elapsed(begin));
        }
        for(int i=0;i<width;i++){
            printf("TOKENS");
            for(int x:out[i])printf(" %d",x);
            printf("\n");
        }
    }
    printf("JOBS %zu %.6f\n",a.size(),elapsed(begin));
    llama_batch_free(batch);
}
