"""Audit the hard composition and export the deployed options only."""
from train65 import ROOT,STORE,RUNS,LAWS,OLD,read,sub,nn,np
from decide65 import make_table
from runtime65 import Revised
from itertools import product
import json
OUT = ROOT/'results'


def export(k,law):
    _,d = read(STORE/f'fit_{k}_{law}.zip')
    choice = int(d['value_choice'][0])
    data = bytes([choice])
    if choice==1:
        data += np.packbits(make_table(d).reshape(-1),bitorder='little').tobytes()
    if choice==2:
        size,r,_ = d['best']
        emb,j,h = nn.hard(sub(d,f'k{size}_r{r}'))
        data += bytes([size])+emb.tobytes()+j.tobytes()+h.tobytes()
    (OUT/f'rule_{k}_{law}.hex').write_text(data.hex()+'\n')
    mem = Revised(k,law)
    info = dict(run=k,law=law,route=choice,policy_bytes=len(data),record_bytes=mem.width)
    if choice==1:
        all_inputs = np.array([mem.query(bytes([b]),q,s) for b,q,s in product(range(64),range(3),range(2))])
        np.testing.assert_array_equal(all_inputs,make_table(d).ravel())
    if law in ('same','invert'):
        assert all(mem.query(bytes([b]),q,s)==(mem.old.query(b,q,s)^int(law=='invert'))
                   for b,q,s in product(range(64),range(3),range(2)))
        info['legacy_contexts'] = 384
    if law not in ('first','last') or choice!=2:
        return info
    codes = range(mem.k)
    desc = [tuple(mem.head[2*i:2*i+2]) for i in codes]
    empty = (0,1)
    def combine(a,b):
        if law=='first':
            return a if a!=empty else b
        return b if b!=empty else a
    assert [desc[i] for i in mem.emb]==[(0,0),(0,0),(1,1),empty]
    assert set(desc)=={(0,0),(1,1),empty}
    for l,r in product(codes,repeat=2):
        assert desc[mem.table[l*mem.k+r]]==combine(desc[l],desc[r])
    for a,b,c in product(codes,repeat=3):
        assert j[j[a,b],c]==j[a,j[b,c]]
    for e,q,s in product(range(36),range(3),range(2)):
        mode,raw = divmod(e,18)
        origin,op = divmod(raw,6)
        wide,cmd = divmod(op,3)
        hit = (q-origin-mode*(cmd==2))%3<=wide
        want = int(cmd==2) if hit else s
        assert mem.query(mem.event(e),q,s)==want
    # Compute all reachable records from single-address commands alone.
    events = [6*i+a for i,a in product(range(3),range(3))]
    found = {mem.event(e):[e] for e in events}
    while True:
        n = len(found)
        for rec,path in list(found.items()):
            for e in events:
                found.setdefault(mem.merge(rec,mem.event(e)),path+[e])
        if n==len(found):
            break
    outputs = {}
    for rec,path in found.items():
        assert mem.encode(path)==rec
        response = tuple(mem.query(rec,q,s,old) for old,q,s in product((False,True),range(3),range(2)))
        outputs[response] = path
    assert len(outputs)==len(found)
    assert all(mem.event(e) in found for e in range(36))
    for a,b in product(found,repeat=2):
        assert mem.merge(a,b) in found
    info.update(input_codes=list(mem.emb),answers=desc,join=j.tolist(),
                local_joins=mem.k**2,triples=mem.k**3,primitive_checks=216,
                reachable=len(found),distinct=len(outputs),pairs=len(found)**2)
    if k==RUNS[0]:
        info['witnesses'] = {key.hex():path for key,path in found.items()}
    return info


if __name__=='__main__':
    data = [export(k,law) for k in RUNS for law in LAWS]
    for r in data:
        print(r['run'],r['law'],r['route'],r['policy_bytes'],r.get('reachable','-'),r.get('pairs','-'))
    (OUT/'closure.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
