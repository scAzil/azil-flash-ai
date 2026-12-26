"""Compare profile and frequency-based retention on local MCT1 traces."""
from pathlib import Path
from collections import Counter
import argparse, heapq, runpy
if __package__:
    from .make_profile import misses
else:
    from make_profile import misses

def trial(seq,cap,prior,threshold,hot):
    hist=Counter()
    buf={}
    heap=[]
    hits=evict=useful=0
    for t,k in enumerate(seq):
        hist[k]+=1
        score=hist[k]+prior*(k in hot)
        if k in buf:
            hits+=1
            useful+=not buf[k][2]
            buf[k]=(score,t,True)
        else:
            if score<threshold: continue
            if len(buf)==cap:
                while heap and buf.get(heap[0][2],())[:2]!=heap[0][:2]:heapq.heappop(heap)
                if score<=heap[0][0]:continue
                del buf[heapq.heappop(heap)[2]]
                evict+=1
            buf[k]=(score,t,False)
        heapq.heappush(heap,(score,t,k))
    return [len(seq)-hits,evict,len(buf),useful]


def last_layer_candidates(api, path):
    layers,n,(g,),records=api['read_trace'](path)
    c=api['ClassLRU'](g.layers,256,796)
    prev={}
    correct=predicted=actual=0
    for layer,u,ids in records:
        need={e for e in set(ids) if c.slot_map[layer][e]>=796}
        # Exclude GPU residents. No dynamic RAM or future access is consulted.
        guess={e for e in prev.get(layer,()) if c.slot_map[layer][e]>=796}
        correct+=len(need&guess)
        predicted+=len(guess)
        actual+=len(need)
        prev[layer]=set(ids)
        c.plan(layer,ids,u,0,lambda _:0)
    return predicted,correct,actual

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('llama',type=Path)
    p.add_argument('profile',type=Path)
    p.add_argument('traces',type=Path,nargs='+')
    args=p.parse_args()
    hot=set(map(int,args.profile.read_text().split()))
    if len(hot)!=1024 or min(hot)<0 or max(hot)>=43*256:
        p.error('Expected 1024 distinct expert IDs')
    api=runpy.run_path(str(args.llama/'scripts/moe-cache-tune.py'))
    for path in args.traces:
        print('Previous selection candidates, matches, GPU misses', last_layer_candidates(api,path))
        seq=list(misses(api,path))
        static=len(seq)-sum(max(0,v-1) for k,v in Counter(seq).items() if k in hot)
        print('GPU misses, static reads',len(seq),static)
        for cap in (864,1024):
            for prior in range(4):
                for threshold in (1,2,3):
                    print(cap,prior,threshold,trial(seq,cap,prior,threshold,hot))
