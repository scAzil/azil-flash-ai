#pragma once
#include <algorithm>
#include <vector>
#include <cstdint>
#include "llama.h"

// Scope one snapshot to one live context and its unchanged model + adapters.
// Always leave a suffix token to obtain logits. No arbitrary session imports.
struct prefix_slot {
    using tokens=std::vector<llama_token>;
    static constexpr size_t limit=256ull<<20;
    llama_context * const owner;
    tokens key;
    std::vector<uint8_t> data;
    explicit prefix_slot(llama_context *ctx):owner(ctx){}
    void invalidate(){key.clear();data.clear();}
    static bool matches(const tokens &saved,const tokens &request,size_t split,size_t bytes){
        return bytes && bytes<=limit && split && split==saved.size() && split<request.size()
            && std::equal(saved.begin(),saved.end(),request.begin());
    }
    bool capture(const tokens &request,size_t split){
        invalidate();
        if(!split || split>=request.size() || split>llama_n_ctx(owner) ||
           llama_memory_seq_pos_max(llama_get_memory(owner),0)!=int(split)-1)return false;
        auto n=llama_state_seq_get_size(owner,0);
        if(!n || n>limit)return false;
        data.resize(n);
        if(llama_state_seq_get_data(owner,data.data(),n,0)!=n){invalidate();return false;}
        key.assign(request.begin(),request.begin()+split);
        return true;
    }
    bool restore(const tokens &request,size_t split){
        auto mem=llama_get_memory(owner);
        llama_memory_clear(mem,true);
        if(request.size()>llama_n_ctx(owner) || !matches(key,request,split,data.size()))return false;
        if(llama_state_seq_set_data(owner,data.data(),data.size(),0)==data.size() &&
           llama_memory_seq_pos_max(mem,0)==int(split)-1)return true;
        invalidate();
        llama_memory_clear(mem,true);
        return false;
    }
};
