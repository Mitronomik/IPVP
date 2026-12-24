"""Independent, integer-based check of support, key completeness and signatures."""
import csv,itertools,collections
def rows(f):
    with open(f+'.csv') as stream:return list(csv.DictReader(stream))
def key(r):return r['family'],int(r['half']),r['model']
def check():
    arms=set(itertools.product(('free','locked'),range(2),('shared','split','weak')))
    tests={'empty','same'}|{'bit'+str(i) for i in range(6)}|{k+str(j) for j in range(2) for k in ['history','whole','both']}
    seen=set()
    pairs=rows('pairs')
    for r in pairs:
        fam,half,model=key(r)
        a=int(r['history'],2)
        name=r['test']
        assert key(r) in arms and name in tests
        assert (a>>6)==((a>>4)&3) and (a>>2)&1==half
        assert (key(r),a,name) not in seen
        seen.add((key(r),a,name))
        source=(a>>3)*2+(a&7).bit_count()%2
        expected=0
        if name.startswith('bit'):expected=32>>int(name[-1])
        elif name not in ('empty','same'):expected=40>>int(name[-1])
        target=source^expected
        assert source==int(r['source'],2) and target==int(r['candidate'],2)
        ok=fam=='free' or target>>4==(target>>2)&3
        assert ok==bool(int(r['accepted']))
        verify_delta(r,model,name,ok)
    assert len(seen)==len(arms)*len(tests)*32
    groups=rows('coverage')
    assert {(key(r),r['test']) for r in groups}==set(itertools.product(arms,tests|{'random_inert'}))
    assert len(groups)==len(arms)*(len(tests)+1)
    for r in groups:
        fam,half,model=key(r)
        total=64 if r['test']=='random_inert' else 32
        assert int(r['reachable'])==(16 if fam=='locked' else 64)
        ok=fam=='free' or r['test'] not in ['bit0','bit1','bit2','bit3']
        assert int(r['total'])==total and int(r['accepted'])==ok*total
        assert int(r['excluded'])==(not ok)*total and float(r['coverage'])==int(ok)
        verify_delta(r,model,r['test'],ok)
    results=rows('labels')
    assert len(results)==len(arms) and {key(r) for r in results}==arms
    for r in results:
        assert float(r['ordinary_accuracy'])==1
        assert r['identified']==(r['model'] if r['family']=='free' else 'INSUFFICIENT_COVERAGE')
    print(len(pairs),'pairs,',len(groups),'summaries,',len(results),'decisions. Signatures and support OK.')
def verify_delta(r,model,name,ok):
    raw=[r[k] for k in ['dx','dy','de']]
    if not ok:
        assert raw==['']*3
        return
    e1,e2={'shared':(1,0),'weak':(.1,.9),'split':(0,1)}[model]
    expected={'bit0':(1,0,e1),'bit1':(0,1,e1),'bit2':(0,0,e2),'bit3':(0,0,e2)}.get(name,(0,0,0))
    if name.startswith(('history','whole','both')):
        expected=(1,0,1) if name[-1]=='0' else (0,1,1)
    assert all(abs(float(a)-b)<=1e-10 for a,b in zip(raw,expected))
if __name__=='__main__':check()
