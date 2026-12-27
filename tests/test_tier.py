import random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from tier import bound,replay
assert bound([1,2,1,2],1)==3
rng=random.Random(123)
for cap in [1,4,16]:
    seq=[rng.randrange(19) for _ in range(5000)]
    optimum=bound(seq,cap)
    for policy in ('LRU','LFU','prior','adaptive','decay','joint'):
        result=replay([(x,set(),False) for x in seq],policy,set(),cap)
        assert optimum<=result['reads']<=len(seq)
print('OK')
