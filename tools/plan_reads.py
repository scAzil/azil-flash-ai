"""Local only. Build aligned ranges from the real GPU miss sequence."""
import sys,re,runpy
from pathlib import Path
source,model,trace,profile,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(source/'gguf-py'))
from gguf import GGUFReader
api=runpy.run_path(str(source/'scripts/moe-cache-tune.py'))
hot=set(map(int,profile.read_text().split()))
mapping={}
for i,f in enumerate(sorted(model.glob('*.gguf'))):
    assert i<2
    reader=GGUFReader(str(f),'r')
    for t in reader.tensors:
        m=re.fullmatch(r'blk\.(\d+)\.ffn_(up|gate|down)_exps.weight',t.name)
        if m:
            assert int(t.shape[-1])==256 and t.n_bytes==2752512*256
            mapping.setdefault(int(m[1]),[]).append((i,int(t.data_offset),f.stat().st_size))
    if i==0:print('MTP tensor count',sum('nextn' in t.name or 'mtp' in t.name for t in reader.tensors))
assert len(mapping)==43 and all(len(v)==3 for v in mapping.values())
_,_,(g,),records=api['read_trace'](trace)
gpu=api['ClassLRU'](g.layers,256,796)
seen=set()
rows=[]
for l,u,ids in records:
    need={l*256+e for e in ids if gpu.slot_map[l][e]>=796}
    for k in sorted(need-seen):
        for f,offset,limit in mapping[l]:
            start=offset+(k%256)*2752512
            lo=start//4096*4096
            hi=(start+2752512+4095)//4096*4096
            if hi<=limit:rows.append((f,lo,hi-lo))
    seen.update(need&hot)
    gpu.plan(l,ids,u,0,lambda _:0)
assert len(rows)>1024
with out.open('x') as fp:
    for row in rows:print(*row,file=fp)
print('aligned slices',len(rows))
