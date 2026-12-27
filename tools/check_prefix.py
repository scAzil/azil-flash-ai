import runpy,sys,json
from pathlib import Path
from aggregate import summary,common,read
def verify(d,api,order):
    samples=json.loads((d/'samples').read_text())
    logs=(d/'log').read_text(errors='replace').split('START_ARM ')
    events=read(d)
    cuts=[i for i,x in enumerate(events) if x[2].startswith('ARM ')]+[len(events)]
    assert len(cuts)==len(logs)==len(order)+1
    rows=[]
    for i,v in enumerate(order):
        key=f'{i+1}b{v}'
        ev=events[cuts[i]:cuts[i+1]]
        if ev[-1][2].startswith('PREP '):ev.pop()
        log=logs[i+1]
        assert ev[-1][2].startswith('FREED') and log.startswith(key) and 'AZ07 demand' in log
        assert 'failed' not in log.lower()
        if v in ('C','D'):
            assert ('AZ06 policy=6 workers=8 window=16 chunk=2097152 slots=32' if v=='D' else 'AZ06 policy=5 workers=8 window=16 chunk=3145728 slots=16') in log
        tok=[s for _,_,s in ev if s.startswith('TOKENS')]
        q=[s.split() for _,_,s in ev if s.startswith('QUERY')]
        assert len(tok)==len(q)==2 and all(len(x.split())==5 for x in tok)
        assert [x[3] for x in q]==['0',str(int(v=='B'))]
        routes=api['read_trace'](d/(key+'.trace'))[3]
        def take(n):
            a=[]
            while n>0:
                block=routes[:43]
                del routes[:43]
                assert [x[0] for x in block]==list(range(43))
                steps=len(block[0][2])//6
                assert steps and all(len(x[2])==6*steps for x in block)
                n-=steps
                a+=block
            assert n==0
            return a
        groups=[]
        for x in q:
            p,n,hit,size=map(int,x[1:5])
            assert 0<p<n and (0<size<=256*2**20 if v=='B' else size==0)
            pre=groups[0][0] if hit else take(p)
            groups.append((pre,take(n-p+3)))
        assert not routes
        if not i:ref=tok,groups
        assert (tok,groups)==ref,key
        rows.append(dict(arm=v,bytes=int(q[0][4]),build_or_compute=float(q[0][5]),restore_or_compute=float(q[1][5]),
            first_s=float(q[0][6]),second_s=float(q[1][6]),decode_s=sum(float(x[7]) for x in q),**common(log,ev,samples)))
    return dict(rows=rows,median_and_sample_sd=summary(rows),tokens_and_logical_routes_match=True)
if __name__=='__main__':
    assert __debug__
    print(json.dumps(verify(Path(sys.argv[1]),runpy.run_path(sys.argv[2]),'CDDCDCCD' if '--reader' in sys.argv else 'ABBABAAB'),indent=2))
