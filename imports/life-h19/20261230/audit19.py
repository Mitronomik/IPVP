"""Audit H19 without importing the simulator, controller or fitting code."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.stats import t as student

MODES = ('full','nodes','scalar','noworld','history','direct','fixed','charged','commit','alwaysT','logged')
equal = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2e-13,rtol=2e-11)


def load(root,name):
    with np.load(root/(name+'.npz'),allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def check_bill(log,ledger):
    route,act,n,m,_,probe,control = np.moveaxis(log[...,:7],-1,0)
    assert np.isin(n,(3,6,9)).all() and (m<=9).all()
    equal(m,n+3*act)
    equal(m[...,:-1],n[...,1:])
    equal(probe,np.where(route==2,np.where(n==3,180000,367920),0))
    assert not np.any((n==9)&(route!=0))
    assert np.all((route==2)|(route==act))
    price = (m*(m+6)*1200)[...,None]
    extra = (probe+control)[...,None]*np.array([1,0,0,0])
    equal(ledger[...,3],(810000-extra)//price)
    equal(ledger[...,2],extra+price*ledger[...,3])


def confirm_tests(d,s):
    j = d['ledger']
    costs = (.8*j[...,0]+.2*j[...,1]+5e-10*j[...,2]).mean((2,3))
    old = j[:,:,:,2:,1].mean((0,2,3))
    probs = []
    for i,name in enumerate(MODES):
        close(s['mean_loss'][name],costs[:,i].mean())
        close(s['old'][name],old[i])
        if i:
            row = s['tests'][name]
            diff = costs[:,i]-costs[:,0]
            m,se = diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff))
            half = se*student.isf(.025,len(diff)-1)
            p = 2*student.sf(abs(m)/se,127) if se else float(m==0)
            probs.append((p,name))
            close([row[k] for k in ('mean','low','high','p')],[m,m-half,m+half,p])
            close(row['series'],[a.mean() for a in np.split(diff,4)])
            assert row['positive']==np.count_nonzero(diff>0)
    passed = {}
    adj = 0.
    for i,(p,key) in enumerate(sorted(probs)):
        adj = min(1.,max(adj,(10-i)*p))
        row = s['tests'][key]
        close(row['holm'],adj)
        passed[key] = adj<=.05 and row['low']>0 and np.count_nonzero(np.array(row['series'])>0)>=3
        assert passed[key]==row['passed']
    log = d['log'][:,0]
    a,b,n = log[...,0],log[...,1],log[...,2]
    choices = [(b==0)&(n<9),b==1,a==2,(a!=2)&(n<9)]
    counts = dict(zip(('F','G','T','skip'),[int(c.any(1).sum()) for c in choices]))
    assert counts==s['lines'] and s['probes']==(a==2).sum() and s['growth']==(b==1).sum()
    assert s['eligible']==(n<9).sum()
    primary = all(passed[k] for k in ('nodes','scalar','noworld'))
    assert primary==s['primary'] and s['retention']==(old[0]<=1.05*old[6])
    assert s['practical']==(primary and min(counts.values())>=12 and s['retention'] and
                             all(passed[k] for k in ('fixed','charged','direct','logged')))


def check_context(g,route,act,fb,trial):
    x = g['x']
    start = .08*x[...,1]+.02*x[...,2]
    error = .8*fb[...,0]+.2*fb[...,1]
    progress = start-error[...,-1]
    close(x[:,1:,5],10*progress[:,:-1])
    equal(x[:,0,5],0)
    reward = start-(error+5e-10*fb[...,2]).mean(-1)
    event = np.concatenate((progress[...,None],np.eye(3)[route.astype(int)],act[...,None],
            10*reward[...,None],100*(trial[...,1:3]-trial[...,3:5])*(route==2)[...,None]),axis=-1)
    equal(g['history'][:,0],0.)
    close(g['history'][:,1:],event[:,:-1])
    obs = g['calibration']
    p,commands,target = np.split(obs,3,axis=-1)
    delta = target-p
    effects = np.einsum('ntia,ntib->ntab',commands,delta)/4
    pos = np.einsum('ntia,ntib->ntab',p,delta)/4
    result = np.concatenate((effects.reshape(-1,4,4),pos.reshape(-1,4,4),
            (delta**2).mean(-2),delta.mean(-2)),axis=-1)
    close(g['world'],result)
    equal(g['node'][...,12].sum(-1),np.rint(x[...,0]*12))


def J(blocks):
    return (.8*blocks[...,0]+.2*blocks[...,1]+5e-10*blocks[...,2]).mean(-1)


def audit(root):
    w = load(root,'models')
    report = json.loads((root/'summary.json').read_text())
    assert len([k for k in w if k.endswith('_trace')])==23
    for part,seed,count in [('terminal',190901,48),('prior',191001,160),('cal',191051,32),
                            ('test',191101,32),('confirm',191201,32)]:
        d = load(root,part)
        g = load(root,part+'-graph')
        equal(d['seeds'],[(s,i) for s in range(seed,seed+4) for i in range(count)])
        equal(d['warm'],[12 if i//2%2==0 else 160 for _,i in d['seeds']])
        assert all(''.join(map(str,row)) in ('0011','1100','0110','1001') for row in d['law'])
        assert all((a==b and c==d and b!=c) or (a==d and b==c and a!=b) for a,b,c,d in d['motor'])
        if part in ('prior','terminal','cal'):
            check_context(g,d['route'],d['act'],d['feedback'],d['trial'])
            arm = d['route']
            assert np.isin(arm,(0,1,2)).all()
            equal(d['act'],np.where(arm==2,d['panel_act'],arm))
            i,j = np.indices(arm.shape)
            chosen = d['panel'][i,j,(arm==2).astype(int),d['act']]
            equal(chosen[...,2:],d['feedback'][...,2:])
            billed = int(d['panel'][...,2].sum())
            used = int(chosen[...,2].sum())
            print(part,'MAC across branches',billed,'executed',used,'additional',billed-used)
            continue
        equal(d['modes'],MODES)
        signals = load(root,part+'-signals')
        weights = load(root,part+'-weights')
        for i,j in np.ndindex(128,4):
            assert hashlib.sha256(weights['full'][i,j].tobytes()).digest()==weights['hashes'][i,0,j].tobytes()
        log = d['log']
        check_bill(log,d['ledger'])
        equal(signals['feedback'][...,2:],d['ledger'][...,2:])
        equal(log[...,6],np.broadcast_to(np.where(np.arange(11)==6,0,12000)[None,:,None],log.shape[:-1]))
        check_context(g,log[:,0,:,0],log[:,0,:,1],signals['feedback'][:,0],signals['trial'][:,0])
        score = signals['scores_path']
        eligible = log[...,2]<9
        equal(log[...,4],np.where(eligible,score[...,1]>0,0))
        action = score.argmax(-1)
        action[:,5] = log[:,5,:,4]
        action[:,6:8] = 0
        action[:,9] = 2
        equal(log[...,0],np.where(eligible,action,0))
        close(score[:,0],d['scores'][:,:,0])
        close(d['scores'][...,1:],d['predictions'].mean(-2)-.5*d['predictions'].std(-2))
        trial = signals['trial']
        equal(trial[log[...,0]!=2],0)
        x = log[...,2]/12
        close(x[:,0],g['x'][...,0])
        equal(log[:,8,:,1],log[:,8,:,4])
        confirm_tests(d,report[part])
        print(part,'5632 choices, 22528 generation budgets, 10 paired tests, corrections and gate OK')
    assert report['passed']==all(report[k]['practical'] for k in ('test','confirm'))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    audit(Path(sys.argv[1]))
