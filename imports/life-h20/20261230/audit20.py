"""Independent score and transfer-ledger checks. Does not import Life."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import t as student

MODES = ('full','blind','nomap','shuffle','nohistory','stale')
eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-13,rtol=1.e-10)


def at(data,a):
    return np.take_along_axis(data,a[...,None],axis=-1)[...,0]


def verify_load(folder):
    for name,base,n in [('diagnosis',200901,160),('routing',201001,48),('test',201101,32),('confirm',201201,32)]:
        with np.load(folder/(name+'.npz'),allow_pickle=False) as d, np.load(folder/(name+'-raw.npz'),allow_pickle=False) as raw:
            eq(d['seeds'],[(s,j) for s in range(base,base+4) for j in range(n)])
            eq(d['width'],3+3*(d['seeds'][:,1]%2))
            eq(np.sort(d['cause'],axis=1),np.broadcast_to(np.arange(3)[None,:,None],d['cause'].shape))
            close(raw['observed_alarm'],np.repeat(d['alarm'][:,None],3,axis=1))
            signal = d['contrib'][np.arange(4*n)[:,None],np.arange(4),d['target']]
            close(signal*raw['loss_gain'][...,None],d['alarm'])
            assert np.all(np.linalg.norm(d['alarm'],axis=-1)>0)
            print(name,len(signal),'lines, max alarm discrepancy',np.max(abs(raw['observed_alarm']-d['alarm'][:,None])))
    with np.load(folder/'models.npz',allow_pickle=False) as w:
        trace = [w[k] for k in w.files if k.endswith('_trace')]
        assert len(trace)==12 and all(z.shape==(120,) and np.isfinite(z).all() for z in trace)


def cohort(d,s):
    eq(d['modes'],MODES)
    q,a,y = d['route'],d['action'],d['cause']
    pred = d['prob'].argmax(-1)
    conf = d['prob'].max(-1)
    close(d['prob'].sum(-1),1)
    eq(a,np.where(conf<.6,0,np.where(pred==0,d['node']+1,pred+6)))
    eq(q[...,0],d['scores'].argmin(-1))
    eq(q[...,1],0)
    eq(q[...,2:],np.repeat(q[...,:1],4,axis=-1))
    eq(d['prob'][:,:,0,1],np.repeat(d['prob'][:,:1,0,1],3,axis=1))
    close((pred[:,:,0,1]==y[:,:,0]).mean(),1/3)
    panel = np.take_along_axis(d['loss'],a,axis=-1)
    bill = d['tariff'][np.arange(128)[:,None,None,None],np.arange(4)[None,None,:,None],q]
    j = panel+.00025*(a>0)+bill
    base = d['loss'][...,0]
    alarm = d['alarm'][:,None]
    ratio = (alarm*d['reading'][...,1,:]).sum(-1)/(alarm**2).sum(-1)
    idx = np.argmax((d['contrib']**2).sum(-1),axis=-1)[:,None]
    simple = np.select([ratio<-.5,ratio>.5],[7,8],default=1+idx)
    eq(simple,d['rule'])
    fixed = at(d['loss'],simple)+.00025+d['tariff'][:,None,:,2]
    close(fixed.mean(),s['rule'])
    close(base.mean(),s['passive'])
    c = pred==y[...,None]
    for i,k in enumerate(MODES):
        close(s['cost'][k],j[...,i].mean())
        close(s['accuracy'][k],c[...,i].mean())
    def mean(x):
        return x.reshape(128,-1).mean(1)
    full = j[...,0]
    accuracy = mean(c[...,0])
    diffs = dict(chance=accuracy-1/3,blind=accuracy-mean(c[...,1]),passive=mean(base-full),
                 skip=mean(j[...,1]-full),simple=mean(fixed-full),nomap=mean(j[...,2]-full))
    pvalues = {}
    for k,x in diffs.items():
        avg = x.mean()
        se = x.std(ddof=1)/np.sqrt(len(x))
        p = student.sf(abs(avg)/se,127)*2 if se else float(not avg)
        pvalues[k] = p
        r = s['tests'][k]
        half = se*student.isf(.025,127)
        close([r[f] for f in ('mean','low','high','p')],[avg,avg-half,avg+half,p])
        close(r['series'],[a.mean() for a in np.split(x,4)])
    passed = {}
    prev = 0.
    for i,k in enumerate(sorted(pvalues,key=pvalues.get)):
        prev = min(1.,max(prev,pvalues[k]*(6-i)))
        r = s['tests'][k]
        close(prev,r['holm'])
        passed[k] = prev<=.05 and r['low']>0 and sum(v>0 for v in r['series'])>=3
        assert r['passed']==passed[k]
    eq(s['confusion'],[[np.sum((y==i)&(pred[...,0]==k)) for k in range(3)] for i in range(3)])
    eq(s['route'],np.bincount(q[...,0].ravel(),minlength=4))
    correct = a[...,0]==np.where(y==0,d['target'][:,None]+1,y+6)
    assert s['correct']==correct.sum() and s['decline']==(a[...,0]==0).sum()
    assert s['improved']==(full<base).sum() and s['worse']==(full>base).sum()
    extra = True
    for i,k in enumerate(('self','motor','world')):
        mask = y==i
        r = s['by_cause'][k]
        close(r['gain'],(base-full)[mask].mean())
        close(r['recall'],c[...,0][mask].mean())
        close(r['confidence'],conf[...,0][mask].mean())
        assert r['count']==mask.sum() and r['correct_action']==correct[mask].sum()
        assert r['decline']==(a[...,0][mask]==0).sum()
        extra &= r['gain']>0 and r['recall']>=.6
    assert s['primary']==all(passed[k] for k in ('chance','blind','passive','skip'))
    assert s['practical']==(all(passed.values()) and extra)


def run(folder):
    verify_load(folder)
    s = json.loads((folder/'summary.json').read_text())
    for name in ('test','confirm'):
        with np.load(folder/(name+'.npz'),allow_pickle=False) as d:
            cohort(d,s[name])
        print(name,'1536 cases, 6 policies, costs, repairs, confusion and 6 paired contrasts OK')
    assert s['passed']==(s['test']['practical'] and s['confirm']['practical'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(Path(sys.argv[1]))
