import runpy,sys,json
from pathlib import Path
from aggregate import summary,common,read
def verify(root,api):
    order=json.loads((Path(__file__).resolve().parents[1]/'benchmarks/candidate_design.json').read_text())['order']
    rows=[]
    for i,v in enumerate(order):
        d=root/f'{i:02}-{v}'
        samples=json.loads((d/'samples').read_text())
        log=(d/'log').read_text(errors='replace')
        ev=read(d)
        key='1b'+v
        assert ev[-1][2].startswith('FREED')
        assert 'failed' not in log.lower()
        tok=[s for _,_,s in ev if s.startswith('TOKENS')]
        q=[s.split() for _,_,s in ev if s.startswith('QUERY')]
        assert len(tok)==len(q)==2 and all(len(x.split())==5 for x in tok)
        assert [x[3] for x in q]==['0',str(int(v=='9'))]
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
            assert 0<p<n and (0<size<=256*2**20 if v=='9' else size==0)
            pre=groups[0][0] if hit else take(p)
            groups.append((pre,take(n-p+3)))
        assert not routes
        if v in '01':
            import re
            pin=float(re.search(r'pin: pinned ([0-9.]+)',log)[1])
            if v=='1':assert pin<=8064 and 'AZiL: RAM pin cap' in log
        else:
            import re
            assert ('AZ07 demand' in log)==(v in '79')
            pin=252*int(re.search(r'slabs=(\d+)',log)[1])
            assert pin<=8064
        if not i:ref=tok,groups
        assert (tok,groups)==ref,key
        rows.append(dict(arm=v,pin=pin,bytes=int(q[0][4]),build_or_compute=float(q[0][5]),restore_or_compute=float(q[1][5]),
            first_s=float(q[0][6]),second_s=float(q[1][6]),decode_s=sum(float(x[7]) for x in q),**{k:a for k,a in common(log,ev,samples).items() if k not in ('io_wait','slot_wait','enqueue','pieces')}))
    return dict(rows=rows,median_and_sample_sd=summary(rows),tokens_and_logical_routes_match=True)
if __name__=='__main__':
    assert __debug__
    print(json.dumps(verify(Path(sys.argv[1]),runpy.run_path(sys.argv[2])),indent=2))
