"""Reconstruct choices and labels from raw records, with no learner or evaluator imports."""
import io,sys,csv,zipfile
import numpy as np
from scipy.special import expit
def arrays(path):
    with zipfile.ZipFile('artifacts/'+path+'.zip') as z:
        return {k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False) for k in z.namelist() if k.endswith('.npy')}
def split(c):return np.stack([c%2,(c//2)%2,(c//4)%2],axis=-1).astype(int)
def rows(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def recalc(w,arm,first,repeat,precision=np.float32):
    m={k:w[f'{arm}/1200/'+k].astype(precision) for k in ['U','u','W','b','V','v']}
    left=(split(first)*2-1).astype(precision)
    right=(split(repeat)*2-1).astype(precision)
    h=np.zeros((len(left[0]),16),precision)
    for x,y in zip(left[:-1],right):
        u=np.concatenate((x,y),axis=1) if arm!='D' else x*y
        mix,reset=np.split(expit(np.hstack((u,h))@m['W']+m['b']),2,axis=1)
        tmp=np.tanh(np.hstack((u,reset*h))@m['U']+m['u'])
        h=tmp+(h-tmp)*mix
    return np.sum((h@m['V']+m['v'])*left[-1],axis=1)
def verify_pair(v,w,arm,group):
    first=v['first']
    col=v['c']
    x=split(first[-1])
    cvec=np.eye(3,dtype=bool)[col]
    assert np.array_equal(v['truth_P']^v['common'],v['truth_S'])
    assert np.array_equal(split(first),np.where(cvec,(v['truth_P']^v['odd_flip'])[...,None],
                              v['truth_S'][...,None]^split(v['pair_flip'])))
    q=np.sum(x!=x[cvec][:,None],axis=1)==2
    mode='echo' if group=='fresh' else 'main'
    results=[];changes=0
    for j,k in enumerate(['S','P']):
        tag=f'{arm}/{k}/' if mode=='main' else f'{arm}/echo/{k}/'
        repeat=v[k] if mode=='main' else v[k+'_echo']
        if mode=='echo':
            assert np.array_equal(split(repeat),np.where(cvec^bool(j),split(first[:-1]),split(v[k])))
            z=recalc(w,arm,first,v[k])
            assert np.array_equal(z,v[f'{arm}/clean/{k}/logits'])
        z=recalc(w,arm,first,repeat)
        assert np.array_equal(z,v[tag+'logits'][-1] if mode=='main' else v[tag+'logits'])
        changes+=int(((recalc(w,arm,first,repeat,np.float64)>=0)!=(z>=0)).sum())
        assert np.array_equal(z>=0,v[tag+'answer'])
        wrong=x!=v['truth_'+k][-1,:,None]
        predicted=x!=(z>=0)[:,None]
        assert np.array_equal(predicted,split(v[tag+'accused']))
        results.append((np.all(wrong==predicted,axis=1),wrong.sum(1),x[cvec]==(z>=0)))
    correct=np.stack([r[0] for r in results])
    nwrong=np.stack([r[1] for r in results])
    exact=correct[:,q].mean()
    two=correct[(nwrong==2)&q].mean()
    one=correct[(nwrong==1)&q].mean()
    diff=results[1][2][q].mean()-results[0][2][q].mean()
    n=min(int(np.sum(q&(col==j))) for j in range(3))
    cover=n>=150 and min(int(np.sum((nwrong==j)&q)) for j in [1,2])>=300
    strong=exact>=.75 and min(two,one)>=.65
    if mode=='echo':return exact,cover and strong,changes
    reset=np.stack([v[arm+'/'+tag+'/logits'][0] for tag in ['S','P']])
    assert np.array_equal(reset[0],reset[1])
    vote=nwrong==1
    d=exact-vote[:,q].mean()
    dr=exact-((reset>=0)==np.stack([v['truth_S'][-1],v['truth_P'][-1]]))[:,q].mean()
    gains=[]
    for j in range(3):
        part=q&(col==j)
        gains.append(correct[:,part].mean()-vote[:,part].mean())
    passed=cover and strong and min(d,dr)>=.15 and min(gains)>0 and diff>=.4
    return dict(critical=exact,pair_recall=two,single_recall=one,switch=diff,vs_majority=d,
                vs_reset=dr,joint=int(passed)),changes
def primary(group):
    criteria=rows(f'results/{group}/criteria')
    for seed in sorted(set(r['seed'] for r in criteria)):
        w=arrays('fit_'+seed);d=arrays('test_'+seed)
        changes=0
        for arm in 'RD':
            v={k[5:]:a for k,a in d.items() if k.startswith('main/')}
            result,flips=verify_pair(v,w,arm,group);changes+=flips
            row=next(r for r in criteria if r['arm']==arm and r['seed']==seed)
            assert all(abs(float(row[k])-a)<1.e-12 for k,a in result.items())
            z=recalc(w,arm,d['twins/first'],d['twins/past'])
            assert np.array_equal(z>=0,d['twins/'+arm+'/past/answer'])
            u,v=d['twins/U'][-1],d['twins/V'][-1]
            m=u!=v
            assert np.all(((z[m]>=0)==u[m])!=((z[m]>=0)==v[m]))
            for k in ('S','P'):
                z=recalc(w,arm,d['transfer/first'],d['transfer/'+k])
                assert np.array_equal(z>=0,d['transfer/'+arm+'/'+k+'/answer'])
        print(group,seed,'masks and primary criteria exact; float64 changes',changes,flush=True)
def additional():
    for row in rows('fresh/pairs'):
        if row['mode']!='echo':continue
        seed=row['seed'];w=arrays('fit_'+seed);d=arrays('test_'+seed)
        e,_,flips=verify_pair(d,w,'E','fresh')
        f,ok,more=verify_pair(d,w,'F','fresh')
        assert abs(f-e-float(row['gain']))<1e-12
        assert int(ok and f-e>=.15)==int(row['joint'])
        print('fresh',seed,'masks and contrast exact; float64 changes',flips+more,flush=True)
def stress():
    stats=rows('stability/scores')
    for j in range(4):
        paths=arrays('stress_'+str(j))
        for i in range(4*j,4*j+4):
            seed=str(13200000+101*i)
            w=arrays('fit_'+seed);d=arrays('test_'+seed)
            x=split(d['main/first'][-1])
            c=d['main/c']
            q=(x!=x[np.arange(len(c)),c,None]).sum(1)==2
            for case in ('fresh','retain25','retain50','retain75','retain100','equal93'):
                for arm in 'RD':
                    exact=[]
                    for tag in 'SP':
                        prefix=seed+'/'+case+'/'+tag+'/'
                        mask=paths[prefix+'reuse']
                        first=d['main/first']
                        v=(mask&first[:-1])|((7-mask)&d['main/'+tag])
                        if case=='retain100':
                            assert np.array_equal(split(mask).astype(bool),np.broadcast_to(np.eye(3,dtype=bool)[c]^(tag=='P'),(*mask.shape,3)))
                        if case in ('retain100','equal93'):
                            z=recalc(w,arm,first,v)
                            assert np.array_equal(z,paths[prefix+arm+'_raw'])
                        pred=paths[prefix+arm]
                        assert np.array_equal(pred,paths[prefix+arm+'_raw']>=0)
                        exact.append((pred[q]==d['main/truth_'+tag][-1,q]).mean())
                    row=next(r for r in stats if r['seed']==seed and r['method']==arm and r['case']==case)
                    assert abs(float(row['critical'])-np.mean(exact))<1e-12
            print('stress',seed,'all metrics exact; retain100 and equal93 rescored from weights',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='basic':primary('pilot');primary('main');stress()
    if sys.argv[1]=='fresh':additional()
