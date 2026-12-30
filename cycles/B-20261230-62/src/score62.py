"""External evaluation after freezing all decisions. One physical success per row."""
import pandas as pd
from scipy.stats import t as student
from scipy.special import expit
from train62 import ROOT,execute,effective,measure,load,np
from decide62 import (RUNS,STORE,HOLD,OLD,read,bank,filehash,GROUPS,FREE,ARMS,unpack,
                      ProcessPoolExecutor)
from run61 import test
OUT = ROOT/'results'


def rates(d,idx,valid,z,paired):
    q = d['q']
    n,t = d['c'].shape
    ok = {}
    for key in ARMS:
        if key in d:
            a = d[key] if key=='old' else d[key][idx]
            ok[key] = valid[np.arange(n),a][z]
    use = d['use'][idx,z]
    mask = np.unpackbits(d['mask'][idx],axis=1,count=t).astype(bool)[z]
    correct = effective(d['s'],d['c'],d['m'])[z]==q[z,None]
    tp = int((mask&correct).sum())
    k = mask.sum(1)
    legacy = 3*33*24*t+24*2
    route = 2*(16*32+32)
    mac = route+np.where(use,16*k+8,legacy)
    r = dict(n=len(use),reads=1,trials=1,cost=.2,utility=ok['policy'].mean()-.2,
        use=use.mean(),kept=k.mean(),tp=tp,selected=k.sum(),target=correct.sum(),
        predicted_old=d['value'][idx,z,0].mean(),predicted_new=d['value'][idx,z,1].mean(),
        shuffled_old=d['perm'][idx,z,0].mean(),length=t,updates=np.where(use,k,t).mean(),
        mac=mac.mean(),max_mac=mac.max(),baseline_mac=legacy,
        **{key:v.mean() for key,v in ok.items()})
    if paired:
        assert np.array_equal(z[::2],z[1::2])
        r['joint'] = (ok['policy'][::2]&ok['policy'][1::2]).mean()
        r['new_joint'] = (ok['new'][::2]&ok['new'][1::2]).mean()
    return r


def per_line(seed):
    b = bank(seed)
    h,data = read(STORE/f'choices_{seed}.zip')
    assert h['bank']==b['parent'] and h['models']==[filehash(STORE/f'model_{k}.zip') for k in RUNS]
    probes,rows,frames = {},[],[]
    for name in GROUPS:
        d = unpack(data,name)
        s,c,q,m,p = [d[k] for k in ('s','c','q','m','p')]
        e = effective(s,c,m)
        active = execute(e,c,q)
        n = len(s)
        codes = np.zeros((n,2),dtype='i1')
        for i,(pair,a) in enumerate(zip(p,active)):
            obj = pair[a]
            for j,trial in enumerate(pair):
                if (obj,trial) not in probes:
                    probes[obj,trial] = test(b['weights'][obj],*b['tests'][trial])[0]
                codes[i,j] = probes[obj,trial]
        valid = codes>0
        assert (valid.sum(1)==1).all() and valid[np.arange(n),active].all()
        paired = name not in FREE
        if paired:
            assert (active[::2]!=active[1::2]).all()
            assert np.array_equal(s[::2],s[1::2]) and np.array_equal(p[::2],p[1::2])
        if name=='early':
            target = active.copy()
        if name in ('short','late','linked','extra'):
            assert np.array_equal(target,active)
        flips = ((c==2)&(e==q[:,None])).sum(1)
        frames.append(pd.DataFrame(dict(line=seed,group=name,episode=np.arange(n),q=q,mode=m,
               a_id=b['ids'][p[:,0]],b_id=b['ids'][p[:,1]],active=active,flips=flips,
               a_code=codes[:,0],b_code=codes[:,1])))
        for i,run in enumerate(RUNS):
            rows.append(dict(line=seed,run=run,group=name,
                **rates(d,i,valid,np.ones(n,bool),paired)))
            if name=='linked':
                rows.append(dict(line=seed,run=run,group='one_flip',
                    **rates(d,i,valid,flips==1,True)))
    return rows,pd.concat(frames,ignore_index=True)


def report(lines):
    avg = []
    for (run,name),b in lines.groupby(['run','group'],sort=False):
        a = b.drop(columns=['line','run','group']).mean().to_dict()
        for k in ('n','tp','selected','target'):
            a[k] = b[k].sum()
        a['precision'] = a['tp']/max(1,a['selected'])
        a['recall'] = a['tp']/a['target']
        a['max_mac'] = b.max_mac.max()
        v = b.policy-b.old
        w = student.ppf(.975,len(b)-1)*v.sem()
        avg.append(dict(run=run,group=name,**a,gain=v.mean(),low=v.mean()-w,high=v.mean()+w))
    df = pd.DataFrame(avg)
    df.to_csv(OUT/'summary.csv',index=False)
    check = []
    for seed in RUNS:
        b = df[df.run==seed].set_index('group')
        e,s,l,x,f = [b.loc[k] for k in ('early','short','late','linked','one_flip')]
        drop = min(s.old,l.old)-e.old
        pred = min(s.predicted_old,l.predicted_old)-e.predicted_old
        contrast = l.predicted_old-e.predicted_old
        sham = l.shuffled_old-e.shuffled_old
        detect = drop>=.25 and pred>=.20 and contrast>sham and e.use>=.9 and e.use-l.use>=.40
        select = min(e.precision,e.recall)>=.9 and e.new-max(e['open'],e.random)>=.25
        restore = (e.policy>=.9 and e.joint>=.8 and s.policy-e.policy<=.05 and e.low>0
                   and e.mac<=e.baseline_mac and e.updates<=e.length and (lines.cost<=.2).all())
        cross = (x.policy>=.9 and x.joint>=.8 and min(x.precision,x.recall)>=.9
                 and f.policy-f.local>=.30)
        check.append(dict(run=seed,actual_drop=drop,forecast_drop=pred,contrast=contrast,
            shuffled=sham,route_gap=e.use-l.use,detect=detect,select=select,restore=restore,
            main=detect and select and restore,linked=cross,one_flip_advantage=f.policy-f.local,
            free=b.loc['free','policy']>=.9,free_link=b.loc['free_link','policy']>=.9,
            extra=b.loc['extra','policy']>=.9,late=l.old-l.policy<=.05))
    verdict = pd.DataFrame(check)
    verdict.to_csv(OUT/'criteria.csv',index=False)
    print(verdict.round(5).to_string(index=False))
    print('Main:',verdict.main.sum(),'/ 5',verdict.main.sum()>=4)
    print(df.groupby('group').mean()[['old','new','policy','joint','local','open','random','last',
            'swap','use','predicted_old','predicted_new','precision','recall','updates','mac']].round(5).to_string())


def gate_table():
    out = []
    for run in RUNS:
        w = load(run)[0]
        for (m,q,s,c),g in np.ndenumerate(w['g'].reshape(2,3,3,3)):
            out.append(dict(run=run,mode=m,q=q,s=s,c=c,prob=expit(g),keep=int(g>=0),
                            affects=int((s+m*(c==2))%3==q)))
    pd.DataFrame(out).to_csv(OUT/'gates.csv',index=False)


if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(per_line,HOLD))
    lines = pd.DataFrame([r for l,_ in results for r in l])
    lines.to_csv(OUT/'lines.csv',index=False)
    pd.concat([f for _,f in results],ignore_index=True).to_csv(OUT/'trials.csv.gz',
            index=False,compression=dict(method='gzip',mtime=0))
    gate_table()
    report(lines)
