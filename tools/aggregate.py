"""Reduce local measurements, excluding text, identifiers and trace contents."""
import json,re,sys
from pathlib import Path
from statistics import median,mean,stdev
def summary(rows):
    return {a:{k:[round(f([x[k] for x in rows if x['arm']==a]),4) for f in (median,stdev)]
               for k in rows[0] if k!='arm'} for a in sorted(set(x['arm'] for x in rows))}
def read(d):
    return [json.loads(line) for line in (d/'events').read_text().splitlines()]
def common(log,events,samples):
    def get(p):return float(re.search(p,log)[1])
    a,b=[next(x for x in events if x[2].startswith(p)) for p in ('ARM ','WALL ')]
    ss=[x for x in samples if a[0]<=x[0]<=b[0]]
    assert ss and b[1]>=a[1]>0 and '796 slots' in log and 'direct I/O on' in log
    extra={}
    for _,_,s in events:
        if s.startswith('PIPE '):
            size,num,io,wait,send=map(int,s.split()[1:])
            assert abs(size/1048576-get(r'direct I/O: ([\d.]+) MiB'))<.011
            extra=dict(pieces=num,io_wait=io/1e6,slot_wait=wait/1e6,enqueue=send/1e6)
    return dict(**extra,wall=float(b[2].split()[1]),physical_MiB=round((b[1]-a[1])/1048576,3),
        direct_MiB=get(r'direct I/O: ([\d.]+) MiB'),upload_MiB=get(r'uploaded = ([\d.]+) MiB'),
        peak_rss_MiB=round(max(x[1] for x in ss)/1048576,2),peak_vram_MiB=max(x[3] for x in ss),
        cpu_pct=round(mean(x[2] for x in ss),2),gpu_pct=round(mean(x[4] for x in ss),2))
def reference(root):
    rows=[]
    for i,v in enumerate('067760760067'):
        d=root/f'{i:02}-{v}'
        ev=read(d)
        log=(d/'log').read_text(errors='replace')
        assert 'FREED' in ev[-1][2] and 'failed' not in log.lower()
        tok=[s for _,_,s in ev if s.startswith('TOKENS')]
        trace=(d/f'1b{v}.trace').read_bytes()
        assert len(tok)==5 and all(len(s.split())==7 for s in tok) and trace.startswith(b'MCT1')
        if not i:ref=tok,trace
        assert (tok,trace)==ref
        pp=[s.split() for _,_,s in ev if s.startswith('FIRST')]
        tg=[s.split() for _,_,s in ev if s.startswith('DONE')]
        assert len(pp)==len(tg)==5
        pre=sum(float(s[3]) for s in pp)
        dec=sum(float(s[3]) for s in tg)
        pin=float(re.search(r'pin: pinned ([\d.]+)',log)[1]) if v=='0' else 252*int(re.search(r'slabs=(\d+)',log)[1])
        r=common(log,ev,json.loads((d/'samples').read_text()))
        rows.append(dict(arm=v,pinned_MiB=pin,model_s=float(ev[0][2].split()[1]),
            prefill_s=round(pre,4),prefill_tps=round(sum(int(s[2]) for s in pp)/pre,4),
            decode_s=round(dec,4),decode_tps=round(20/dec,4),**r))
    return dict(rows=rows,median_and_sample_sd=summary(rows),exact_tokens_and_trace=True)
if __name__=='__main__':
    assert __debug__
    print(json.dumps(reference(Path(sys.argv[1])),indent=2))
