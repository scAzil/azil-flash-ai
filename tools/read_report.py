import sys,json
from statistics import median,stdev
from pathlib import Path
groups={}
sizes={}
for line in Path(sys.argv[1]).read_text().splitlines():
    i,w,d,c,n,t=line.split()
    key='/'.join((w,d,c))
    assert sizes.setdefault(i,n)==n
    assert i not in groups.setdefault(key,{})
    groups[key][i]=int(n)/1048576/float(t)
assert len(groups)==6 and all(len(g)==4 for g in groups.values())
out={k:dict(median=round(median(v.values()),2),sd=round(stdev(v.values()),2),
             samples=[round(x,2) for x in v.values()]) for k,v in groups.items()}
print(json.dumps(dict(MiB_s=out,chosen=max(out,key=lambda k:out[k]['median'])),indent=2))
