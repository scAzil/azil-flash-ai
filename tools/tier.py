"""Replay a private MCT1 trace. Only aggregate counts leave this process."""
import heapq,runpy,sys,json
from pathlib import Path
from collections import Counter

def bound(seq,cap):
    nxt={}
    future=[0]*len(seq)
    for i in reversed(range(len(seq))):
        future[i]=nxt.get(seq[i],len(seq))
        nxt[seq[i]]=i
    live={}
    q=[]
    reads=0
    for k,t in zip(seq,future):
        reads+=k not in live
        live[k]=t
        heapq.heappush(q,(-t,k))
        while len(live)>cap:
            v,a=heapq.heappop(q)
            if live.get(a)==-v:del live[a]
    return reads

def replay(stream,policy,hot,cap=864):
    pool={}
    count=Counter()
    last={}
    cost={}
    q=[]
    reads=swaps=overlap=hits=total=0
    def rank(k):
        if policy=='LRU':return (0,last[k],k)
        x=count[k]+(3 if k in hot and policy in ('prior','adaptive','joint') else 0)
        if policy=='joint':
            x=x*cost[k]+(0.5 if tick-last[k]<768 else 0)-(1 if k in gpu else 0)
        return (x,last[k],k)
    for tick,(k,gpu,isolated) in enumerate(stream):
        if tick and tick%1536==0 and policy in ('decay','adaptive','joint'):
            grace=1536 if hits<.15*1536 else 3072
            for a in pool:
                if policy=='decay':count[a]//=2
                elif tick-last[a]>grace:count[a]=max(0,count[a]-1)
            hits=0
            pool={a:rank(a) for a in pool}
            q=list(pool.values())
            heapq.heapify(q)
        if tick%128==0:
            overlap+=len(pool.keys() & gpu)
            total+=len(pool)
        count[k]+=1
        last[k]=tick
        cost[k]=1+0.25*isolated
        item=rank(k)
        if k in pool:hits+=1
        else:
            reads+=1
            if len(pool)==cap:
                while pool.get(q[0][-1])!=q[0]:heapq.heappop(q)
                if policy!='LRU' and item[0]<=q[0][0]:continue
                del pool[heapq.heappop(q)[-1]]
                swaps+=1
        pool[k]=item
        heapq.heappush(q,item)
        assert len(pool)<=cap
    return dict(reads=reads,swaps=swaps,overlap=round(overlap/max(total,1),4))

def analyze(api,path,hot):
    layers,n,(g,),records=api['read_trace'](path)
    assert (layers,n,g.expert_bytes)==(43,6,8257536)
    gpu=api['ClassLRU'](g.layers,256,796)
    stream=[]
    active=set()
    total=distinct=0
    for l,u,ids in records:
        total+=len(ids)
        distinct+=len(set(ids))
        need={l*256+e for e in ids if gpu.slot_map[l][e]>=796}
        if not stream or len(stream)//128!=prev:
            active=set(gpu.key_of)
            prev=len(stream)//128
        for k in sorted(need):
            stream.append((k,active,k-1 not in need and k+1 not in need))
        assert gpu.plan(l,ids,u,0,lambda _:0)==(len(need),0)
    minimum=bound([k for k,_,_ in stream],864)
    policies={p:replay(stream,p,hot) for p in ('LRU','LFU','decay','prior','adaptive','joint')}
    assert all(minimum<=v['reads']<=len(stream) for v in policies.values())
    return dict(requested=total,unique_per_batch=distinct,gpu_misses=len(stream),MIN=minimum,policies=policies)
if __name__=='__main__':
    tune,profile,*paths=sys.argv[1:]
    hot=set(map(int,Path(profile).read_text().split()))
    assert len(hot)==1024
    api=runpy.run_path(tune)
    print(json.dumps([analyze(api,Path(p),hot) for p in paths],indent=2))
