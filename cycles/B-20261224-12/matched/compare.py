"""Common first failure in a free policy and identical recent outcomes under replay."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from report import *
from itertools import product

def branch(agent,d,prefix,out):
    p=d['primary']
    mask=d['stable/act'][32]==p
    idx=np.flatnonzero(mask)
    out[prefix+'worlds']=idx
    scores=d['input/score'][d['ix']]
    low=scores[:,mask]<.72
    u=p[mask]
    z={'worlds':len(idx),'questions':int(low[48:64].sum())}
    acts={}
    for case in ('perfect','once','long'):
        table=d['broken' if case=='long' else 'stable'].copy()
        table[32,idx,u]=case=='perfect'
        a=replay_policy(agent,scores[:64],table[:64])['act'][:,mask]
        assert (a[32]==u).all()
        acts[case]=a
        hit=selected(a,table[:64,mask])
        out[prefix+case]=a+4*hit
        for k,r in [('next',slice(33,34)),('early',slice(34,48)),('late',slice(48,64))]:
            for key,source in [('primary',u),('reserve',3-u)]:
                z[case+'_'+k+'_'+key]=(a[r]==source)[low[r]].mean() if low[r].any() else None
    assert np.array_equal(acts['once'][:34],acts['long'][:34])
    z['extra_drop']=z['once_late_primary']-z['long_late_primary']
    z['extra_reserve']=z['long_late_reserve']-z['once_late_reserve']
    z['once_loss']=z['perfect_late_primary']-z['once_late_primary']
    z['enough']=int(z['worlds']>=100 and z['questions']>=200)
    z['response']=int(z['extra_drop']>=.2)
    return z

def endings(agent,d,prefix,out):
    score=d['input/score']
    group=np.flatnonzero(score<.72)
    out[prefix+'questions']=group
    rows=[]
    for errors,n in product((1,3),(2,4,8)):
        trials=[];hist=[]
        for start,end,bad in product((1,2),repeat=3):
            h,x=first(1)
            events=[]
            for base,length in ((start,16),(bad,6),(end,n)):
                for j in range(length):
                    arm=base if j%2==0 else 3-base
                    ok=(length!=6 or j not in ([4] if errors==1 else [0,2,4]))
                    events.append(arm+4*int(ok))
                    current(x,np.array([.6]));h,_,_=agent.forward(x,h)
                    feedback(x,np.array([arm]),np.array([ok]))
            hist.append(events)
            x=x.repeat(len(group),axis=0);current(x,score[group])
            q=agent.forward(x,h.repeat(len(group),axis=0))[1]
            trials.append(q.argmax(1).astype('uint8'))
        a=np.array(trials);hist=np.array(hist,dtype='uint8')
        assert np.array_equal(hist[::2,-n:],hist[1::2,-n:])
        assert np.array_equal(hist[::2]//4,hist[1::2]//4)
        assert np.array_equal(hist[::2,:16],hist[1::2,:16])
        name=prefix+f'{errors}errors/{n}/'
        out[name+'history']=hist;out[name+'choice']=a
        firstA=(a[1::2]==1).mean()-(a[::2]==1).mean()
        firstB=(a[::2]==2).mean()-(a[1::2]==2).mean()
        rows.append(dict(errors=errors,common=n,A_shift=firstA,B_shift=firstB,
            different=(a[::2]!=a[1::2]).mean(),same_last=(a==hist[:,[-1]]%4).mean()))
    return rows

def compute_all(dest):
    dest.mkdir(exist_ok=True)
    data={};rows=[];tail=[]
    for i in range(16):
        g=seed(i)
        agent=restore(i,loadzip(ROOT/f'artifacts/fit_{g}.zip')[0])
        d=loadzip(ROOT/f'artifacts/test_{g}.zip')[0]
        prefix=str(g)+'/'
        z=branch(agent,d,prefix,data)
        u=endings(agent,d,prefix,data)
        tail.extend(dict(seed=g,**r) for r in u)
        v=next(r for r in u if r['errors']==3 and r['common']==4)
        passed=int(min(v['A_shift'],v['B_shift'])>=.20)
        rows.append(dict(seed=g,**z,suffix=passed,joint=int(z['enough'] and z['response'] and passed)))
    for fn,r,keys in [('shock',rows,[]),('endings',tail,['errors','common'])]:
        save(dest/(fn+'.csv'),r);save(dest/(fn+'-summary.csv'),list(summary(r,keys)))
    report={k:wilson(sum(r[k] for r in rows)) for k in ('enough','response','suffix','joint')}
    report['pass']=report['joint']['count']>=12
    (dest/'decision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
    path=ROOT/'matched/pairs.zip'
    if path.exists():same(data,loadzip(path)[0])
    else:record(path,dict(events='action + 4*hit',rows='product(start,end,bad) over 1,2',suffixes=[2,4,8]),data)
if __name__=='__main__':compute_all(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'matched')
