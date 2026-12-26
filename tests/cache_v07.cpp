#include <array>
#include <cmath>
#include <vector>
#include <algorithm>
#include <map>
#include <fstream>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#define LLAMA_LOG_INFO(...) ((void)0)
#define LLAMA_LOG_WARN(...) ((void)0)
using ggml_backend_t=int;
struct range {uint8_t *dst;size_t offs;const uint8_t *src;size_t size;uint8_t *save=nullptr;};
void ggml_backend_tensor_set_async(int,uint8_t *dst,const void *p,size_t off,size_t n){
    memcpy(dst+off,p,n);
}

#include <memory>
#include <tuple>
#include <set>
#include <unordered_set>
int fences=0;
void ggml_backend_synchronize(int){++fences;}
#include <unordered_map>
using ggml_backend_buffer_ptr=std::unique_ptr<uint8_t[]>;
bool refuse=false;
int ggml_backend_get_device(int){return 1;}
int ggml_backend_dev_host_buffer_type(int){return 1;}
int ggml_backend_buffer_get_type(void*){return 1;}
void *ggml_backend_buffer_get_base(void *p){return p;}
uint8_t *ggml_backend_buft_alloc_buffer(int,size_t n){return refuse?nullptr:new uint8_t[n];}
struct Reader {
    bool ok=true,read_error=false;
    std::map<int,int> stages{{0,1}};
    bool find(const uint8_t*,size_t){return true;}

    void upload(int,const std::vector<range>& rs){

        for(auto r:rs){
            memcpy(r.dst+r.offs,r.src,r.size);
            if(read_error)ok=false;
            if(ok && r.save)memcpy(r.save,r.src,r.size);
        }
    }
    std::map<uintptr_t, uintptr_t> azil_hot;
    size_t azil_saved = 0;
    // v0.3: immutable tensor slices packed in first-use order. Each slab
    // holds 96 slices. Copy only bytes already read into direct-I/O slots.
    static constexpr size_t slice = 8;
    static constexpr size_t per_slab = 96;
    bool packed = false;
    bool alloc_failed = false;
    std::vector<ggml_backend_buffer_ptr> slabs;
    std::unordered_map<uintptr_t, uint8_t *> ready;
    size_t reserved = 0;

    uint8_t * reserve_slice(ggml_backend_t backend) {
        if (alloc_failed || reserved >= 3072) {
            return nullptr;
        }
        if (reserved % per_slab == 0) {
            auto type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            ggml_backend_buffer_ptr buf(type ? ggml_backend_buft_alloc_buffer(type, slice*per_slab) : nullptr);
            if (!buf || ggml_backend_buffer_get_type(buf.get()) != type || !ggml_backend_buffer_get_base(buf.get())) {
                alloc_failed = true;
                LLAMA_LOG_WARN("AZiL v0.3: allocation failed; remaining slices stay on direct I/O\n");
                return nullptr;
            }
            slabs.push_back(std::move(buf));
        }
        auto base = (uint8_t *) ggml_backend_buffer_get_base(slabs.back().get());
        return base + (reserved++ % per_slab)*slice;
    }

    // AZiL v0.7: demand-only admission. Independent immutable slices, one device.
    std::map<uintptr_t, uintptr_t> az_tensors;
    struct az_entry {
        uint64_t count=0, stamp=0;
        bool reused=false;
    };
    std::unordered_map<uintptr_t, az_entry> az_history;
    using az_rank=std::tuple<uint64_t,uint64_t,uintptr_t>;
    std::set<az_rank> az_residents;
    uint64_t az_tick=0, az_replaced=0, az_bypass=0, az_used=0, az_admitted=0;
    size_t az_limit=864*3;
    void az_dynamic(ggml_backend_t backend, const std::vector<range> & ranges) {
        std::vector<range> pending;
        std::unordered_set<uintptr_t> inflight;
        bool recycle=false;
        for (const range & r : ranges) {
            const uintptr_t start=(uintptr_t) r.src;
            const auto next=az_tensors.upper_bound(start);
            if (next==az_tensors.begin() || start>=std::prev(next)->second ||
                    r.size>std::prev(next)->second-start ||
                    (start-std::prev(next)->first)%slice || r.size%slice) {
                pending.push_back(r);
                continue;
            }
            for (size_t delta=0;delta<r.size;delta+=slice) {
                const uintptr_t key=start+delta;
                const auto it=azil_hot.upper_bound(key);
                const uint64_t prior=(it!=azil_hot.begin() && key<std::prev(it)->second) ? 3 : 0;
                auto & e=az_history[key];
                auto hit=ready.find(key);
                if (hit!=ready.end()) {
                    az_residents.erase(az_rank{e.count+prior,e.stamp,key});
                }
                ++e.count;
                e.stamp=++az_tick;
                const uint64_t score=e.count+prior;
                if (hit!=ready.end()) {
                    if (!e.reused) ++az_used;
                    e.reused=true;
                    az_residents.emplace(score,e.stamp,key);
                    ggml_backend_tensor_set_async(backend,r.dst,hit->second,r.offs+delta,slice);
                    azil_saved+=slice;
                    continue;
                }
                uint8_t *save=nullptr;
                if (inflight.emplace(key).second && find(r.src+delta,slice)) {
                    if (reserved<az_limit && !alloc_failed) save=reserve_slice(backend);
                    if (!save && !az_residents.empty() && score>std::get<0>(*az_residents.begin())) {
                        const auto old=std::get<2>(*az_residents.begin());
                        save=ready.at(old);
                        ready.erase(old);
                        az_residents.erase(az_residents.begin());
                        ++az_replaced;
                        recycle=true;
                    }
                }
                if (!save) ++az_bypass;
                pending.push_back({r.dst,r.offs+delta,r.src+delta,slice,save});
            }
        }
        if (pending.empty()) return;
        // All previously issued copies must have finished before overwriting a victim.
        if (recycle) ggml_backend_synchronize(backend);
        upload(backend,pending);
        if (!ok) return;
        for (const auto & r : pending) {
            if (!r.save) continue;
            const uintptr_t key=(uintptr_t)r.src;
            if (!ready.emplace(key,r.save).second) continue;
            auto & e=az_history.at(key);
            const auto it=azil_hot.upper_bound(key);
            const uint64_t prior=(it!=azil_hot.begin() && key<std::prev(it)->second) ? 3 : 0;
            e.reused=false;
            az_residents.emplace(e.count+prior,e.stamp,key);
            ++az_admitted;
        }
    }

    void packed_upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        if (!ok || !stages.count(backend)) {
            upload(backend, ranges);
            return;
        }
        if (!az_tensors.empty()) {
            az_dynamic(backend,ranges);
            return;
        }
        std::vector<range> pending;
        for (const range & r : ranges) {
            uintptr_t pos = (uintptr_t) r.src;
            const uintptr_t end = pos + r.size;
            while (pos < end) {
                const auto next = azil_hot.upper_bound(pos);
                const bool hot = next != azil_hot.begin() && pos < std::prev(next)->second;
                uintptr_t stop = next == azil_hot.end() ? end : std::min(end, next->first);
                const size_t offset = r.offs + (pos - (uintptr_t) r.src);
                uint8_t * save = nullptr;
                if (hot) {
                    const uintptr_t base = pos - (pos - std::prev(next)->first) % slice;
                    stop = std::min(end, base + slice);
                    auto it = ready.find(base);
                    if (it != ready.end()) {
                        ggml_backend_tensor_set_async(backend, r.dst, it->second + (pos-base), offset, stop-pos);
                        azil_saved += stop-pos;
                        pos = stop;
                        continue;
                    }
                    if (pos == base && stop-pos == slice && find((const uint8_t *)pos, slice)) {
                        save = reserve_slice(backend);
                    }
                }
                pending.push_back({r.dst, offset, (const uint8_t *)pos, stop-pos, save});
                pos = stop;
            }
        }
        if (!pending.empty()) {
            upload(backend, pending);
            // Never publish a partially filled slice after a read failure.
            if (ok) {
                for (const range & r : pending) {
                    if (r.save) {
                        ready.emplace((uintptr_t)r.src, r.save);
                    }
                }
            }
        }
    }

    // Split even merged fills at registration boundaries, including warmup.
    void dispatch(ggml_backend_t backend, const std::vector<range> & ranges) {
        if (packed) {
            packed_upload(backend, ranges);
            return;
        }
        if (azil_hot.empty()) {
            upload(backend, ranges);
            return;
        }
        std::vector<range> cold;
        for (const range & r : ranges) {
            uintptr_t pos = (uintptr_t) r.src;
            const uintptr_t end = pos + r.size;
            while (pos < end) {
                const auto next = azil_hot.upper_bound(pos);
                const bool hit = next != azil_hot.begin() && pos < std::prev(next)->second;
                const uintptr_t stop = hit ? std::min(end, std::prev(next)->second) :
                        (next == azil_hot.end() ? end : std::min(end, next->first));
                const size_t off = r.offs + (pos - (uintptr_t) r.src);
                if (hit) {
                    ggml_backend_tensor_set_async(backend, r.dst, (const void *) pos, off, stop-pos);
                    azil_saved += stop-pos;
                } else {
                    cold.push_back({ r.dst, off, (const uint8_t *) pos, stop-pos });
                }
                pos = stop;
            }
        }
        if (!cold.empty()) {
            upload(backend, cold);
        }
    }


};
struct W {void* data;int ne[3]={0,0,256};size_t nb[3]={0,0,2752512};};
struct entry {size_t size,refs; int unpin;};
struct Mock {std::vector<uint8_t> disk_bonus;size_t azil_budget=0;
    struct {std::vector<int> devices={0};} model;
    struct {std::map<std::pair<int,void*>,entry> entries;size_t total_bytes=0;bool azil_exclusive=false;} tab;
    std::map<uintptr_t,uintptr_t> azil_hot;
    std::vector<std::pair<int,void*>> handles;
    std::map<void*,int> azil_layer_by_ptr;
    std::map<void*,size_t> ranges;
    std::array<W,129> tensors;
    std::vector<W*> weights;
    int reg=1,registered_count=0,fail_at=-1;
    bool pin_fn(void*,size_t){if(registered_count==fail_at)return false;++registered_count;return true;}
    struct Unpin {int *n;operator int()const{return 0;}void operator()(void*){--*n;}} unpin_fn{&registered_count};
    Mock(){
        for(size_t i=0;i<129;i++){
            W &w=tensors[i];
            w.data=(void*)((i+1)*672ull*1024*1024);
            azil_layer_by_ptr[w.data]=(int)i/3;
            ranges[w.data]=672ull*1024*1024;
            weights.push_back(&w);
        }
    }
    size_t pin(size_t rem) {
        // Local v0.2 experiment: single device, 43 x 256 experts, three equal weights.
        // Each hot run is one DMA registration. Never publish a partial profile.
        const char * profile = std::getenv("AZIL_EXPERT_PROFILE");
        if (profile && *profile && tab.entries.empty() && model.devices.size() == 1) {
            constexpr size_t stride = 2752512;
            constexpr size_t bytes = 1024ull * 3 * stride;
            std::array<bool, 43*256> hot = {};
            std::array<int, 43> counts = {};
            std::ifstream input(profile);
            bool valid = rem >= bytes && ranges.size() == 43*3 && input.good();
            for (int i = 0; valid && i < 1024; ++i) {
                int id = -1;
                valid = bool(input >> id) && id >= 0 && id < (int) hot.size() && !hot[id];
                if (valid) {
                    hot[id] = true;
                }
            }
            input >> std::ws;
            valid = valid && input.eof();
            std::vector<std::pair<void *, size_t>> runs;
            for (const auto * w : weights) {
                if (!valid || !w || !ranges.count(w->data) || !azil_layer_by_ptr.count(w->data) ||
                        w->ne[2] != 256 || w->nb[2] != stride || ranges.at(w->data) != stride*256) {
                    valid = false;
                    break;
                }
                const int il = azil_layer_by_ptr.at(w->data);
                if (il < 0 || il >= 43 || ++counts[il] > 3) {
                    valid = false;
                    break;
                }
                for (int e = 0; e < 256;) {
                    if (!hot[il*256+e]) {
                        ++e;
                        continue;
                    }
                    const int first = e;
                    while (e < 256 && hot[il*256+e]) {
                        ++e;
                    }
                    runs.emplace_back((uint8_t *) w->data + first*stride, (e-first)*stride);
                }
            }
            valid = valid && std::all_of(counts.begin(), counts.end(), [](int n) { return n == 3; });
            const char * policy = std::getenv("AZIL_PACKED");
            if (valid && policy && strcmp(policy, "1") == 0) {
                for (const auto & r : runs) {
                    azil_hot.emplace((uintptr_t)r.first, (uintptr_t)r.first+r.second);
                }
                const char * bias = std::getenv("AZIL_DISK_BONUS");
                if (bias && bias[0] >= '1' && bias[0] <= '7' && !bias[1]) {
                    disk_bonus.resize(hot.size());
                    for (size_t i = 0; i < hot.size(); ++i) {
                        disk_bonus[i] = hot[i] ? 0 : bias[0] - '0';
                    }
                }
                azil_budget = bytes;
                tab.total_bytes += bytes;
                tab.azil_exclusive = true;
                LLAMA_LOG_INFO("AZiL v0.3: lazy 1024 experts, limit 32 x 252 MiB, 0 mmap registrations\n");
                return 0;
            }
            size_t registered = 0;
            if (valid) {
                handles.reserve(runs.size());
                for (auto & r : runs) {
                    if (!pin_fn(r.first, r.second)) {
                        valid = false;
                        break;
                    }
                    ++registered;
                }
            }
            if (valid) {
                for (auto & r : runs) {
                    const auto key = std::make_pair(reg, r.first);
                    tab.entries.emplace(key, entry{ r.second, 1, unpin_fn });
                    handles.push_back(key);
                    azil_hot.emplace((uintptr_t) r.first, (uintptr_t) r.first + r.second);
                }
                tab.total_bytes += bytes;
                tab.azil_exclusive = true;
                LLAMA_LOG_INFO("AZiL v0.2: pinned 8064.00 of 86688.00 MiB, 1024 experts in %zu runs\n", runs.size());
                return bytes;
            }
            while (registered > 0) {
                unpin_fn(runs[--registered].first);
            }
            LLAMA_LOG_WARN("AZiL v0.2: invalid profile, layout, budget or pin failure; using stock order\n");
        }


        return 0;
    }
};
int main(){
    const size_t cap=8064ull*1024*1024;
    if (std::ifstream("synthetic.txt") || std::ifstream("invalid.txt")) return 2;
    {std::ofstream f("synthetic.txt");for(int id=0;id<1024;id++)f<<id*7<<"\n";}
    _putenv_s("AZIL_EXPERT_PROFILE","synthetic.txt");

    _putenv_s("AZIL_PACKED","1");

    for (auto bad : {"0","8","50","x",""}) {
        _putenv_s("AZIL_DISK_BONUS",bad);
        Mock off;
        assert(off.pin(cap)==0 && off.disk_bonus.empty());
    }
    _putenv_s("AZIL_DISK_BONUS","5");
    struct Policy {
        enum { n_class = 8 };
        float crf[3] = {1,2,128};
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    // Prefer GPU residency for experts without a packed host copy.
    std::vector<uint8_t> azil_disk_bonus;
    int class_of(int32_t key) const {
        const int cls = class_of_crf(crf[key]);
        return (size_t) key < azil_disk_bonus.size() ?
            std::min(n_class - 1, cls + azil_disk_bonus[key]) : cls;
    }


    } policy;
    assert(policy.class_of(0)==0 && policy.class_of(1)==1 && policy.class_of(2)==7);
    for(int b=1;b<=7;++b){
        policy.azil_disk_bonus={0,(uint8_t)b,(uint8_t)b};
        assert(policy.class_of(0)==0 && policy.class_of(1)==std::min(7,1+b) && policy.class_of(2)==7);
    }
    puts("OK: disk priority default, hot, cold, saturation");
    Mock b;
    assert(b.pin(cap)==0 && b.azil_budget==cap && b.tab.total_bytes==cap && b.registered_count==0);

    assert(b.disk_bonus.size()==43*256);
    assert(std::count(b.disk_bonus.begin(),b.disk_bonus.end(),0)==1024);
    assert(std::count(b.disk_bonus.begin(),b.disk_bonus.end(),5)==43*256-1024);
    Mock small;
    assert(small.pin(cap-1)==0 && small.azil_budget==0);
    _putenv_s("AZIL_PACKED","0");
    Mock m;
    assert(m.pin(cap)==cap && m.tab.total_bytes==cap && m.tab.azil_exclusive);
    Mock low;assert(low.pin(cap-1)==0 && low.registered_count==0);
    Mock fail;fail.fail_at=27;assert(fail.pin(cap)==0 && fail.registered_count==0 && fail.tab.entries.empty());
    Mock bad;bad.tensors[2].ne[2]=1;assert(bad.pin(cap)==0);
    _putenv_s("AZIL_EXPERT_PROFILE","invalid.txt");
    {std::ofstream f("invalid.txt");f<<"0 0 -1";}
    Mock dup;assert(dup.pin(cap)==0 && dup.registered_count==0);
    uint8_t data[64],dst[80];
    for(int i=0;i<64;i++)data[i]=i+1;
    Reader r;
    uintptr_t base=(uintptr_t)data;
    for(int i:{0,13,24,56})r.azil_hot[base+i]=base+i+8;
    for(int i=0;i<64;++i)for(int j=i+1;j<=64;++j){
        memset(dst,0,sizeof(dst));
        r.azil_saved=0;
        r.dispatch(0,{{dst,7,data+i,(size_t)(j-i)}});
        assert(!memcmp(dst+7,data+i,j-i) && dst[6]==0 && dst[7+j-i]==0);
        size_t hits=0;
        for(int k=i;k<j;k++)hits+=(k<8 || (k>=13&&k<21) || (k>=24&&k<32) || k>=56);
        assert(hits==r.azil_saved);
    }

    // Reduced slice size for exhaustive byte comparisons. Real count and allocation limits.
    Reader packed;
    packed.packed=true;
    packed.azil_hot=r.azil_hot;
    packed.dispatch(0,{{dst,0,data+1,3}});
    assert(packed.ready.empty());
    packed.dispatch(0,{{dst,0,data,64}});
    assert(packed.ready.size()==4 && packed.azil_saved==0 && !memcmp(data,dst,64));
    for(int i=0;i<64;++i)for(int j=i+1;j<=64;++j){
        memset(dst,0,sizeof(dst));
        packed.azil_saved=0;
        packed.dispatch(0,{{dst,7,data+i,(size_t)(j-i)}});
        assert(!memcmp(dst+7,data+i,j-i) && dst[6]==0 && dst[7+j-i]==0);
        size_t hits=0;
        for(int k=i;k<j;k++)hits+=(k<8 || (k>=13&&k<21) || (k>=24&&k<32) || k>=56);
        assert(hits==packed.azil_saved);
    }
    assert(packed.reserved==4);
    for(int i=4;i<3072;i++)assert(packed.reserve_slice(0)!=nullptr);
    assert(packed.slabs.size()==32 && !packed.reserve_slice(0));
    Reader failread;
    failread.packed=failread.read_error=true;
    failread.azil_hot=r.azil_hot;
    failread.dispatch(0,{{dst,0,data,64}});
    assert(failread.ready.empty());
    Reader dyn;
    dyn.packed=true;
    dyn.az_limit=2;
    dyn.az_tensors[(uintptr_t)data]=(uintptr_t)data+64;
    dyn.azil_hot[(uintptr_t)data+16]=(uintptr_t)data+24;
    auto req=[&](int k){
        memset(dst,0,64);
        dyn.dispatch(0,{{dst,0,data+k*8,8}});
        assert(!memcmp(data+8*k,dst,8));
        assert(dyn.ready.size()==dyn.az_residents.size() && dyn.ready.size()<=2);
    };
    req(0);req(1);req(1);req(2);
    assert(fences==1 && dyn.az_replaced==1);
    req(3);req(3);
    assert(dyn.az_bypass==2);
    req(3);req(2);
    assert(dyn.az_replaced==2 && dyn.az_used==2);
    dyn.read_error=true;
    for(int i=0;i<6 && dyn.ok;++i)req(1);
    assert(!dyn.ok && !dyn.ready.count((uintptr_t)data+8));
    Reader duplicate;
    duplicate.packed=true;
    duplicate.az_tensors=dyn.az_tensors;
    duplicate.dispatch(0,{{dst,0,data,8},{dst,8,data,8}});
    assert(duplicate.reserved==1 && duplicate.ready.size()==1);
    duplicate.dispatch(0,{{dst,0,data+1,7}});
    assert(duplicate.az_tick==2);
    puts("OK: dynamic eviction, fence, bypass, failure, duplicate, partial");
    Reader failalloc;
    failalloc.packed=refuse=true;
    failalloc.azil_hot=r.azil_hot;
    failalloc.dispatch(0,{{dst,0,data,64}});
    assert(failalloc.ready.empty() && failalloc.alloc_failed && !memcmp(data,dst,64));
    puts("OK: 2080 packed ranges, 32 slab cap, failed read and allocation");
    puts("OK: 2080 split ranges, valid profile, budget, rollback, layout, duplicate");
}
