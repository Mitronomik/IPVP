"""Audit H18 without importing the simulator, controller or fitting code."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.special import softmax,expit
from scipy.stats import t as student

MODES = ('full','blank','shuffle','recent','direct','fixed','commit','plateau','alwaysT')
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


def heads(w,x,events):
    # Rebuild the entire history causally, including the null key.
    e = events[:,:3]
    q = np.reshape(x @ w['prior_q'],(len(x),4,2,4))
    key = np.tanh(e @ w['prior_k'])
    score = np.einsum('ntjk,nsk->ntjs',q,key)/2
    ix = np.arange(3)[None,:]>=np.arange(4)[:,None]
    score = np.where(ix[None,:,None,:],-np.inf,score)
    att = softmax(np.pad(score,((0,0),(0,0),(0,0),(0,1))),axis=-1)
    val = np.tanh(e @ w['prior_v'])*expit(e @ w['prior_g'])
    context = np.einsum('ntjs,nsk->ntjk',att[...,:3],val).reshape(len(x),4,8)
    z = np.concatenate((x,context),axis=-1)
    return mlp(w,'prior_',z),att


def mlp(w,p,z):
    return (np.tanh(z @ w[p+'a']+w[p+'b']) @ w[p+'c']+w[p+'d'])/100


def events(d,signals,exam):
    fb = signals['feedback']
    log = d['log']
    x = signals['context']
    close(x[...,0],log[...,2]/12)
    close(x[...,1:3]/10,log[...,7:9])
    close(x[...,5]/10,log[...,9])
    pre = .8*log[...,7]+.2*log[...,8]
    error = .8*fb[...,0]+.2*fb[...,1]
    reward = pre-(error+5e-10*fb[...,2]).mean(-1)
    close(signals['reward'],reward)
    delta = pre-error[...,-1]
    close(log[...,1:,9],delta[...,:-1])
    equal(log[...,0,9],0.)
    event = signals['event']
    close(event[...,:7],x)
    equal(event[...,7:10],np.eye(3)[log[...,0].astype(int)])
    equal(event[...,10],log[...,1])
    close(event[...,11],10*reward)
    close(event[...,12],10*delta)
    trial = signals['trial']
    close(event[...,13:15],100*(trial[...,1:3]-trial[...,3:]))
    equal(event[...,15],1)
    equal(trial[log[...,0]!=2],0)
    if exam:
        equal(fb[...,2:],d['ledger'][...,2:])
    else:
        assert 'panel' not in d and 'ledger' not in d
        for t in range(4):
            equal(d['memory'][:,t,:t,:-1],event[:,:t])
            equal(d['memory'][:,t,:t,-1],1)
            equal(d['memory'][:,t,t:],0)
        close(d['post'],np.concatenate((x,10*trial,event[...,13:15]),axis=-1))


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
        adj = min(1.,max(adj,(8-i)*p))
        row = s['tests'][key]
        close(row['holm'],adj)
        passed[key] = adj<=.05 and row['low']>0 and np.count_nonzero(np.array(row['series'])>0)>=3
        assert passed[key]==row['passed']
    log = d['log'][:,0]
    a,b,n = log[...,0],log[...,1],log[...,2]
    choices = [(b==0)&(n<9),b==1,a==2,(a!=2)&(n<9)]
    count = [int(c.any(1).sum()) for c in choices]+[int((b==0).all(1).sum()),int((a!=2).all(1).sum())]
    assert dict(zip(('F','G','probe','skip','never_grow','never_probe'),count))==s['counts']
    primary = min(count[:5])>=12 and all(passed[k] for k in ('fixed','direct','plateau'))
    assert primary==s['primary'] and s['retention']==(old[0]<=1.05*old[5])
    assert s['practical']==(primary and s['retention'] and all(passed.values()))
    limits = d['limited_ledger']
    for i,key in enumerate(('one','reserve')):
        r = s['timing'][key]
        paid = d['limited_log'][:,i,:,0]==2
        equal(paid.sum(0),r['by_time'])
        assert (paid.sum(1)<=1).all() and (not i or not paid[:,:2].any())
        assert r['left_at_third']==(~paid[:,:2].any(1)).sum()
        assert r['unused']==(~paid.any(1)).sum()
        assert r['can_grow_at_third']==(d['limited_log'][:,i,2,2]<9).sum()
        z = limits[:,i]
        close(r['mean'],(.8*z[...,0]+.2*z[...,1]+5e-10*z[...,2]).mean())
    close(s['timing']['one_minus_reserve'],s['timing']['one']['mean']-s['timing']['reserve']['mean'])


def audit(root):
    w = load(root,'models')
    summary = json.loads((root/'summary.json').read_text())
    for name in ('loss_a','loss_b'):
        assert w[name].shape==(160,) and np.isfinite(w[name]).all()
    for part,seed,count in [('terminal',180901,96),('prior',181001,160),('test',181101,32),('confirm',181201,32)]:
        d = load(root,part)
        l = d['log']
        equal(d['seeds'],[(s,i) for s in range(seed,seed+4) for i in range(count)])
        equal(d['warm'],[12 if i//2%2==0 else 160 for _,i in d['seeds']])
        assert all(''.join(map(str,row)) in ('0011','1100','0110','1001') for row in d['law'])
        if part in ('terminal','prior'):
            events(d,d,False)
            equal(l[...,6],12000)
            check_bill(l,d['feedback'])
            if part=='prior':
                ix = l[...,0]==2
                close(d['after'][ix],mlp(w,'terminal_',d['post'][ix]))
                equal(l[...,1][ix],d['after'][ix].argmax(1))
            continue
        equal(d['modes'],MODES)
        signal = load(root,part+'-signals')
        events(d,signal,True)
        weights = load(root,part+'-weights')
        for i,j in np.ndindex(128,4):
            assert hashlib.sha256(weights['full'][i,j].tobytes()).digest()==weights['hashes'][i,0,j].tobytes()
        check_bill(l,d['ledger'])
        check_bill(d['limited_log'],d['limited_ledger'])
        equal(d['limited_log'][...,6],12000)
        equal(l[...,6],np.broadcast_to(np.where(np.arange(9)==5,0,12000)[None,:,None],l.shape[:-1]))
        score,att = heads(w,signal['context'][:,0],signal['event'][:,0])
        close(score,d['scores'][:,0])
        close(att,signal['attention'][:,0])
        equal(l[:,0,:,0],np.where(l[:,0,:,2]==9,0,score.argmax(-1)))
        equal(l[...,4],d['scores'][...,:2].argmax(-1))
        post = np.concatenate([signal['context'],10*signal['trial'],signal['event'][...,13:15]],axis=-1)
        ix = l[...,0]==2
        close(signal['after'][ix],mlp(w,'terminal_',post[ix]))
        acts = signal['after'].argmax(-1)
        acts[:,6] = l[:,6,:,4]
        equal(l[...,1],np.where(ix,acts,l[...,0]))
        equal(l[:,4,:,0],np.where(l[:,4,:,2]==9,0,l[:,4,:,4]))
        equal(l[:,5,:,0],0)
        equal(l[:,7,1:,0],((l[:,7,1:,2]<9)&(l[:,7,1:,9]<.001)).astype(int))
        equal(l[:,8,:,0],np.where(l[:,8,:,2]==9,0,2))
        confirm_tests(d,summary[part])
    assert summary['passed']==all(summary[k]['practical'] for k in ('test','confirm'))
    print('4096 training decisions, 11264 deployed decisions, 45056 budgets, full forecasts, paid decisions and eight contrasts per cohort OK')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    audit(Path(sys.argv[1]))
