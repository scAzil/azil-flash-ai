#include "../src/prefix.hpp"
#include <cassert>
int main(){
    using S=prefix_slot;
    assert(S::matches({1,2},{1,2,3},2,128));
    assert(!S::matches({1,2},{1,2},2,128));
    assert(!S::matches({1,2},{1,4,3},2,128));
    assert(!S::matches({1},{1,2},2,128));
    assert(!S::matches({},{1},0,128));
    assert(!S::matches({1},{1,2},1,0));
    assert(!S::matches({1},{1,2},1,S::limit+1));
}
