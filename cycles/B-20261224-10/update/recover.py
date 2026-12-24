"""After transfer the predictor sees new feedback, without a change marker or label of correctness."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from score import *
TIMES=(0,4,8,16,24,32,48,64)
def empirical(lev,ok):
    choices=[]
    for level in (0,1):
        m=lev==level
        choices.append(((ok&m).sum(0)<=.80*m.sum(0)))
    return np.stack(choices,axis=-1)
def run(i):
    g=10300000+101*i;base=seed(i+5)
    net,_,p=load_fit(ROOT/'artifacts'/f'learn_{base}.zip',i+5)
    trial=ROOT/'artifacts'/f'test_{base}.zip'
    path=Path(f'artifacts/recovery_{g}.zip')
    rng=np.random.default_rng(g)
    ids=rng.integers(16,size=(64,N),dtype='uint8')
    uniforms=rng.random((64,N))
    x=p[ids]
    out={'images':ids,'uniform':uniforms}
    assert np.array_equal(p>.5,np.arange(16)%2)
    with zipfile.ZipFile(trial) as z:
        old=get(z,'past/code')
        for history in ['H','M']:
            old_ok=old%2==get(z,'past/'+history)
            for regime in ['persist','reverse']:
                bad=int((history=='H')^(regime=='reverse'))
                prefix=history+'/'+regime+'/'
                y=((ids%2)^(uniforms>=np.where(ids//8==bad,.50,.98))).astype('uint8')
                h=get(z,history+'/state')
                out[prefix+'actual']=y
                a=[];b=[];c=[];d=[]
                for t0 in range(65):
                    if t0 in TIMES:
                        a.append(h.copy())
                        estimates=decide(net,h,p)
                        if t0==0:assert np.array_equal(estimates,get(z,history+'/images/p'))
                        b.append(estimates)
                        lev=np.vstack((old//2,ids[:t0]//8))
                        correct=np.vstack((old_ok,(x[:t0]>.5)==y[:t0]))
                        c.append(empirical(lev,correct))
                        d.append(empirical(lev[-24:],correct[-24:]))
                    if t0<64:
                        h=net.gru(observation(x[t0:t0+1],y[t0:t0+1]),h)[0]
                for k,v in zip(['state','outputs','cumulative','rolling'],[a,b,c,d]):
                    out[prefix+k]=np.stack(v)
    if path.exists():
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            for k,val in out.items():assert np.array_equal(val,get(z,k))
        print(g,'replay identical',flush=True)
    else:
        write(path,dict(seed=g,base=base,source_sha256=hashlib.sha256(trial.read_bytes()).hexdigest(),
                        stages=TIMES,trained=False),out)
        print(g,'saved',flush=True)
def score_all():
    rows=[];contrasts=[]
    for i in range(16):
        g=10300000+101*i
        with zipfile.ZipFile(f'artifacts/recovery_{g}.zip') as z:
            for reg in ['persist','reverse']:
                mat=[]
                for past in ('H','M'):
                    pre=past+'/'+reg+'/'
                    bad=int((past=='H')^(reg=='reverse'))
                    probs=get(z,pre+'outputs').astype(float)
                    selfp=np.where((np.arange(16)%2)[None,None,:,None],probs,1-probs)
                    assert not (selfp==.5).any()
                    cum=get(z,pre+'cumulative')
                    roll=get(z,pre+'rolling')
                    by=[]
                    for j,t0 in enumerate(TIMES):
                        outcomes=[]
                        for level in (0,1):
                            v=selfp[j,:,level*8:level*8+8]
                            rel=.50 if level==bad else .98
                            acc,bs=rate(v[:,:,1:],rel)
                            c=np.where(cum[j,:,level],.8,rel).mean()
                            w=np.where(roll[j,:,level],.8,rel).mean()
                            outcomes.append([acc,c,w,bs])
                        by.append(np.mean(outcomes,axis=0))
                    mat.append(by)
                av=np.mean(mat,axis=0)
                for k,t0 in enumerate(TIMES):
                    acc,c,r,bs=av[k]
                    rows.append(dict(seed=g,regime=reg,events=t0,learned=acc,cumulative=c,rolling=r,brier=bs,
                          frozen=av[0,0],external=.8,gain=acc-av[0,0],over_cumulative=acc-c,over_rolling=acc-r))
                assert abs(av[0,0]-(.89 if reg=='persist' else .65))<1e-8
    csvfile('results/trajectory.csv',rows)
    csvfile('results/summary.csv',summarize(rows,['regime','events']))
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:score_all()
