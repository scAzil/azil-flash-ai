#include "az_read_policy.h"
#include <cassert>
#include <cstdio>
int main() {
    using P=az_read_policy;
    for (auto bad : {"","-1","77","8","z"}) assert(P(bad).id==0);
    assert(P(nullptr).id==0);
    for(char c='0';c<='7';++c) {
        char arg[]={c,0};
        P p(arg);
        assert(p.id==c-'0');
        assert(p.slots*p.capacity<=64*P::MiB);
        assert(p.window<=size_t(p.slots) && p.workers>=2 && p.workers<=8);
        if(c!='7') for(int i=0;i<10;++i) assert(!p.observe(512*P::MiB,2000000));
        for(int mode=0;mode<2;++mode) {
            for(size_t align : {512u,4096u,65536u,1048576u}) {
                for(size_t skew=0;skew<align;skew+=251) {
                    size_t left=2752512*3, sum=0, off=skew;
                    while(left) {
                        size_t rem=off%align;
                        size_t n=std::min(left,p.chunk-rem);
                        assert(n && ((n+rem+align-1)/align)*align<=p.capacity);
                        left-=n; off+=n; sum+=n;
                    }
                    assert(sum==2752512*3);
                }
            }
            if(c=='7' && !mode) {
                assert(!p.observe(512*P::MiB,2000000));
                assert(p.observe(512*P::MiB,2000000) && p.reduced);
                assert(p.window==4 && p.chunk==3*P::MiB);
            }
        }
        if(c=='7') {
            for(int i=0;i<2;++i) assert(!p.observe(512*P::MiB,500000));
            assert(p.observe(512*P::MiB,500000) && !p.reduced && p.changes==2);
            assert(p.window==16 && p.chunk==3*P::MiB);
        }
    }
    puts("OK: bounds, alignment, hysteresis, recovery");
}
