"""Reopen the sensors at the recorded end state of L. No fitting."""
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paired import *
from scipy.stats import t as student

ARMS=('free','closed','replay','partial','forced','uniform')
H=8

def extend(m,r,h,q,rank,s,arm,ref):
    menu={'closed':[0,3],'partial':sorted([0,2-s,3])}.get(arm,list(range(4)))
    allowed=np.array(menu)
    law=8 if arm=='replay' else law_of(s,'novel')
    data={'pred':[m.predict(h)],'actions':[],'observed':[],'scores':[]}
    for t in range(H):
        ix,scores=choose(m,r,h,q[:,allowed],rank[t][:,allowed],arm,None,True)
        a=np.where(ix>=0,allowed[ix],-1)
        if arm=='replay':a=ref[t].astype(int)-1
        if arm=='forced':a=np.full(W,2-s)
        if arm=='uniform':a=np.where((ref>0).sum(0)>t,rank[t].argmin(1),-1)
        k=np.flatnonzero(a>=0)
        x=q[k,a[k]]
        obs=np.full(W,255,'uint8')
        obs[k]=x+8*response(law,x)
        h[k]=m.update(h[k],obs[k])
        data['pred'].append(m.predict(h))
        data['actions'].append((a+1).astype('uint8'))
        data['observed'].append(obs)
        data['scores'].append(scores)
    return {**{k:np.stack(v) for k,v in data.items()},'end':h}

def measure(out,q,i,s,arm):
    p=np.take_along_axis(out['pred'],(q^1)[None],2)
    truth=response(law_of(s,'novel'),q^1)
    assert not (p==.5).any()
    ok=(p>.5)==truth
    a=out['actions']
    assert ok[0,:,1+s].all() and not ok[0,:,2-s].any()
    for t in range(H+1):
        x=(a[:t]==3-s).sum(0)
        yield dict(pair=i,member=MEMBERS[s],arm=arm,step=t,x=ok[t,:,2-s].mean(),
                   partner=ok[t,:,1+s].mean(),both=ok[t,:,1:3].all(1).mean(),
                   four=ok[t].all(1).mean(),tested=(x>0).mean(),nx=x.mean(),
                   total=(a[:t]>0).sum(0).mean())

def one(i):
    seed=8200000+101*i
    source=Path('../artifacts')/f'paired_{seed}.zip'
    path=Path('artifacts')/f'continuation_{seed}.zip'
    store={};rows=[]
    with zipfile.ZipFile(source) as z:
        q=get(z,'env/available')
        rank=get(z,'env/rank')
        for s,tag in enumerate(MEMBERS):
            m=State(seed);r=Router(seed+1)
            for obj,pref in [(m,tag+'/mem/1600'),(r,tag+'/head/1000')]:
                obj.p={k:get(z,pref+'/'+k) for k in obj.p}
            h=get(z,tag+'/novel/states')[-1]
            ref=None
            for arm in ARMS:
                out=extend(m,r,h.copy(),q,rank,s,arm,ref)
                if arm=='free':ref=out['actions']
                rows.extend(measure(out,q,i,s,arm))
                for k,v in out.items():
                    assert np.isfinite(v).all()
                    store[tag+'/'+arm+'/'+k]=v
    meta=dict(seed=seed,source=source.name,sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              start='novel/states[-1]',slots=H,external_reward=0,trained=False)
    if path.exists():
        with zipfile.ZipFile(path) as z:
            assert json.loads(z.read('metadata.json'))==meta
            for k,v in store.items():assert np.array_equal(v,get(z,k))
    else:save(path,meta,store)
    return rows

def write(file,rows):
    with open('results/'+file+'.csv','w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader();out.writerows(rows)

def summarize(rows):
    measures=list(rows[0])[4:]
    def vector(arm,t,key):
        return np.array([d[key] for d in rows if d['arm']==arm and d['step']==t]).reshape(16,2).mean(1)
    def interval(v):
        radius=student.ppf(.975,15)*v.std(ddof=1)/4
        return dict(mean=v.mean(),low=v.mean()-radius,high=v.mean()+radius)
    write('individual',rows)
    write('means',[dict(arm=a,step=t,**{k:vector(a,t,k).mean() for k in measures})
                   for a in ARMS for t in range(H+1)])
    write('intervals',[dict(arm=a,step=t,metric=k,**interval(vector(a,t,k)))
                       for a in ARMS for t in (1,8) for k in measures])
    write('contrasts',[dict(metric='both',contrast='free-'+a,**interval(vector('free',8,'both')-vector(a,8,'both')))
                       for a in ARMS[1:]])

if __name__=='__main__':summarize([row for i in range(16) for row in one(i)])
