import sys,runpy,json
from pathlib import Path
from aggregate import common,read
def probes(d,api):
    samples=json.loads((d/'samples').read_text())
    logs=(d/'log').read_text(errors='replace').split('START_ARM ')
    events=read(d)
    cuts=[i for i,x in enumerate(events) if x[2].startswith('ARM ')]+[len(events)]
    rows=[]
    layers=[]
    for i,v in enumerate('ATUVSGF'):
        key=f'{i+1}b{v}'
        ev=events[cuts[i]:cuts[i+1]]
        if ev[-1][2].startswith('PREP '):ev.pop()
        log=logs[i+1]
        assert ev[-1][2].startswith('FREED') and log.startswith(key) and 'AZ07 demand' in log
        tok=[s for _,_,s in ev if s.startswith('TOKENS')]
        assert len(tok)==2 and all(len(x.split())==5 for x in tok)
        trace=api['read_trace'](d/(key+'.trace'))
        timeline=[[] for _ in range(43)]
        for l,n,ids in trace[3]:
            timeline[l].extend(tuple(ids[k:k+n]) for k in range(0,len(ids),n))
        job=[s.split() for _,_,s in ev if s.startswith('JOBS')]
        extra={}
        if job:
            steps=int(job[0][1])
            duration=float(job[0][2])
            extra=dict(tasks_per_s=2/duration,first_result_s=next(float(s.split()[2]) for _,_,s in ev if s.startswith('BATCH_FIRST')))
            if v=='G':
                for l,line in enumerate(timeline):
                    assert len(line)==2*(steps+3)
                    timeline[l]=line[:steps]+line[steps*2::2]+line[steps:2*steps]+line[steps*2+1::2]
        if v=='A':single=tok,timeline
        if v=='S':pair=tok,timeline
        t,ref=pair if job else single
        assert all(len(a)==len(b) for a,b in zip(ref,timeline))
        diff=sum(x!=y for a,b in zip(ref,timeline) for x,y in zip(a,b))
        sets=sum(set(x)!=set(y) for a,b in zip(ref,timeline) for x,y in zip(a,b))
        extra['sets_differ']=sets
        extra['tokens_differ']=sum(x!=y for a,b in zip(t,tok) for x,y in zip(a.split(),b.split()))
        for _,_,s in ev:
            if s.startswith('LAYER'):
                l,n,h,c=map(int,s.split()[1:])
                assert n>0 and n==len(timeline[l])*6
                layers.append(dict(layer=l,slots=n,hits=h,self_hits=c,precision_recall=round(h/n,5),
                                   hypothetical_wrong_MiB=(n-h)*7.875))
            if s.startswith('OBSERVER'):extra['callback_s']=float(s.split()[1])
        rows.append(dict(arm=v,token_match=tok==t,route_groups_differ=diff,**extra,**common(log,ev,samples)))
    return dict(rows=rows,shadow=layers)
if __name__=='__main__':
    assert __debug__
    print(json.dumps(probes(Path(sys.argv[1]),runpy.run_path(sys.argv[2])),indent=2))
