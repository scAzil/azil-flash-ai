#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstring>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <stdexcept>
#include <memory>
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
static void check(bool ok,const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}
extern "C" __declspec(dllimport) void az_snapshot(uint64_t *);
static void report(const char *label, int step) {
    uint64_t v[8];
    az_snapshot(v);
    printf("TIMING %s %d",label,step);
    for (auto x : v) printf(" %llu",(unsigned long long)x);
    printf("\n");
}
static void generate(llama_context *ctx, const llama_vocab *v, const char *label,
                     const std::string &prompt, int count, Clock::time_point start) {
    llama_memory_clear(llama_get_memory(ctx),true);
    std::vector<llama_token> ids(32);
    int n=llama_tokenize(v,prompt.data(),(int)prompt.size(),ids.data(),32,true,false);
    check(n>1 && n<=32,"prompt length");
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(),llama_sampler_free);
    auto before=Clock::now();
    check(llama_decode(ctx,llama_batch_get_one(ids.data(),n))==0,"prompt decode");
    llama_token id=llama_sampler_sample(sampler.get(),ctx,-1);
    auto first=Clock::now();
    printf("FIRST %s %d %.6f %.6f\n",label,n,elapsed(before),elapsed(start));
    report(label,0);
    std::vector<llama_token> sampled{id};
    auto prev=first;
    for(int i=1;i<=count;i++) {
        check(llama_decode(ctx,llama_batch_get_one(&id,1))==0,"decode");
        id=llama_sampler_sample(sampler.get(),ctx,-1);
        sampled.push_back(id);
        if(i%16==0) {
            printf("BLOCK %s %d %.6f\n",label,i,elapsed(prev));
            report(label,i);
            prev=Clock::now();
        }
    }
    printf("DONE %s %d %.6f\n",label,count,elapsed(first));
    printf("TOKENS %s",label);
    for(auto x:sampled)printf(" %d",x);
    printf("\n");
}
static std::atomic<int> mode{0};
static void logger(enum ggml_log_level level, const char *s,void *) {
    if(strstr(s,"AZiL v0.2: pinned 8064.00"))mode=1;
    if(strstr(s,"AZiL v0.3: lazy 1024"))mode=2;
    if(level!=GGML_LOG_LEVEL_DEBUG)fputs(s,stderr);
}
int main(int argc,char **argv) try {
    check(argc==3 || argc==4,"need model and order");
    setvbuf(stdout,nullptr,_IONBF,0);
    llama_log_set(logger,nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    check(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)!=nullptr,"no GPU");
    const bool quick=argc==4 && std::string(argv[3])=="quick";
    const int steps=argc==4 && std::string(argv[3])=="long" ? 96 : 48;
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_AUTO;
    llama_model_tensor_buft_override overrides[]={{"\\.ffn_(up|down|gate|gate_up)_(ch|)exps",ggml_backend_cpu_buffer_type()},{nullptr,nullptr}};
    mp.tensor_buft_overrides=overrides;
    auto t=Clock::now();
    auto model=llama_model_load_from_file(argv[1],mp);
    check(model!=nullptr,"model load");
    printf("MODEL %.6f\n",elapsed(t));
    auto cp=llama_context_default_params();
    cp.n_ctx=1024; cp.n_batch=32; cp.n_ubatch=8; cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=6;
    cp.moe_cache_size=6278ull*1024*1024;
    cp.moe_cache_cpu_share=0;
    cp.no_perf=false;
    int i=0;
    for (char arm:std::string(argv[2])) {
        check(arm>='0' && arm<='7',"bonus");
        const std::string key=std::to_string(++i)+"b"+arm;
        check(_putenv_s("AZIL_PACKED","1")==0,"packed");
        check(_putenv_s("AZIL_DISK_BONUS","0")==0,"bonus");
        check(_putenv_s("AZIL_READ_POLICY","5")==0,"read");
        check(_putenv_s("AZIL_DYNAMIC",arm=='7'?"1":"0")==0,"dynamic");
        check(_putenv_s("LLAMA_MOE_CACHE_TRACE",(key+".trace").c_str())==0,"trace");
        // Unregistered mmap pages remain resident after the preceding context.
        // Only trim this benchmark process, symmetrically before every arm.
        auto trim=Clock::now();
        MEMORYSTATUSEX ms{};
        ms.dwLength=sizeof(ms);
        for (int attempt=0; attempt<6; attempt++) {
            check(EmptyWorkingSet(GetCurrentProcess())!=0,"working set trim");
            Sleep(600);
            check(GlobalMemoryStatusEx(&ms)!=0,"available memory");
            if (ms.ullAvailPhys>=13000ull*1024*1024)break;
        }
        printf("PREP %s %.6f %llu\n",key.c_str(),elapsed(trim),ms.ullAvailPhys/1048576);
        check(ms.ullAvailPhys>=12200ull*1024*1024,"insufficient memory");
        printf("ARM %s\n",key.c_str());
        fprintf(stderr,"START_ARM %s\n",key.c_str());
        auto start=Clock::now();
        mode=0;
        auto ctx=llama_init_from_model(model,cp);
        check(ctx!=nullptr,"context");
        check(mode==2,"wrong cache mode");
        printf("INIT %.6f\n",elapsed(start));
        generate(ctx,llama_model_get_vocab(model),"story","In a coastal village the sculptor opened an old wooden box and discovered",quick?16:steps,start);
        if (!quick) generate(ctx,llama_model_get_vocab(model),"math","Explain how to calculate the distance travelled by a train in ninety minutes at 72 km per hour.",steps,Clock::now());
        llama_synchronize(ctx);
        printf("WALL %.6f\n",elapsed(start));
        llama_free(ctx);
        printf("FREED %.6f\n",elapsed(start));
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"ABORT %s\n",e.what());return 1;
}
