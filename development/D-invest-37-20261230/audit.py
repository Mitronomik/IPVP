"""Saved-run cross-check using an alternative recurrent and input calculation."""
from model import *
import json
def route(w,x,h):
    g=np.concatenate((x,h),1)@w[:576].reshape(24,24)+w[576:600]
    z,r=np.split(.5+.5*np.tanh(g/2),2,axis=1)
    cand=np.concatenate((x,h*r),1)@w[600:888].reshape(24,12)+w[888:900]
    h=h*(1-z)+z*np.tanh(cand)
    return h,h@w[900:948].reshape(12,4)+w[948:]
def trace(w,arm,mode,code,stable):
    n=len(stable);h=np.zeros((n,12));ix=np.arange(n);v=[]
    for t in range(len(code)):
        x=np.zeros((n,12))
        if mode=='reset':h.fill(0)
        if t:
            x[ix,code[t-1]%4]=1
            x[:,3]=np.where(code[t-1]>3,-1,1)
        if 'M' in arm and mode!='erase':
            for k in range(3):
                x[:,5+k]=(code[:min(t,6)]==k+4).any(0)
                x[:,8+k]=(code[6:t]==k+4).any(0)
        if t>=6:
            x[:,4]=1
            if 'S' in arm:x[:,11]=(2*stable.astype(int)-1)*(-1 if mode=='flip' else 1)
        h,y=route(w,x,h);v.append(y[:,:3])
    return np.array(v)
def training():
    total=0
    fits={(arm,s):read(f'fit{arm}{s}') for s in SEEDS for arm in ARMS}
    for s in SEEDS:
        for arm in ARMS:
            model=fits[arm,s]
            assert np.array_equal(model['path'][0],flat(init(s)))
            assert np.isfinite(model['path']).all() and model['path'].shape==(25,952)
    for j in range(480):
        r=np.random.default_rng([2026123037,3,j+1])
        a,b=[r.integers(3,size=128,dtype='i1') for _ in range(2)]
        b[r.random(128)<.5]=-1
        b=np.where(b==-1,a,b)
        direct=np.repeat(np.stack((a,b)),6,axis=0)
        c=r.integers(2,size=(12,128,3),dtype='i1')
        for d in fits.values():
            z=d['selected'][j];act=z%4
            assert act.max()<3
            good=(act==direct)|(c[np.arange(12)[:,None],np.arange(128),act]==1)
            assert np.array_equal(z>=4,~good)
            assert np.allclose(d['stats'][j,-2:],[2*good.mean()-1,(act==direct).mean()],rtol=0,atol=1e-12)
            total+=z.size
    print('Training outcomes verified',total,flush=True)
    return {k:d['path'][-1] for k,d in fits.items()}

def main():
    check()
    w=training()
    tests=read('probes')
    modes={'C':['own','reset'],'M':['own','reset','erase'],'S':['own','reset','flip'],'MS':['own','reset','erase','flip']}
    code=[];stable=[]
    for (a,b,c),err,reg in itertools.product(PERM,[0,1,2,3,99],[True,False]):
        seq=np.array([a,b,a,b,c,c,c,0]);seq[5]+=4
        if err<4:seq[err]+=4
        code.append(seq);stable.append(reg)
    table={(r['arm'],r['mode'],int(r['seed'])):r for r in rows('probe_seed')}
    maxerr=0
    for (arm,s),weights in w.items():
        for u,mode in enumerate(modes[arm]):
            scores=trace(weights,arm,mode,np.array(code).T,np.array(stable))[6:].transpose(1,0,2).reshape(6,5,2,2,3)
            z=tests[arm][u,SEEDS.index(s)]
            assert np.array_equal(scores.argmax(-1),z.argmax(-1))
            maxerr=max(maxerr,abs(z-scores).max())
            choice=scores.argmax(-1)
            both=joint=0
            for k,(a,b,c) in enumerate(PERM):
                both+=int(choice[k,0,0,0]==b and choice[k,1,0,0]==a)
                for j,target in enumerate((b,a)):
                    joint+=int(choice[k,j,0,1]==target and choice[k,j,1,1]==c)
            r=table[arm,mode,s]
            assert float(r['early_paired6'])==both/6 and float(r['early_joint7'])==joint/12
    assert maxerr<1e-10
    print('Primary scripted contrasts and logit cross-check, max error',maxerr,flush=True)
    profiles={(int(r['block']),r['arm'],r['mode'],int(r['seed'])):r for r in rows('profiles')}
    predictions=0
    for b in BLOCKS:
        d=read(f'block{b}')
        assert np.array_equal(d['coin'],np.random.default_rng([2026123037,4,b]).integers(2,size=(12,64,3),dtype='i1'))
        direct=np.empty((12,6,4,64),int);pay=np.zeros((12,6,4,64,3),bool)
        for k,perm in enumerate(itertools.permutations(range(3))):
            direct[:6,k]=perm[0]
            direct[6:,k]=np.array([perm[0],*perm])[:,None]
            for j,u in enumerate(perm):
                pay[:,k,:,:,u]=(direct[:,k]==u)|(d['coin'][:,None,:,j]>0)
        regime=np.broadcast_to(np.array([1,0,0,0])[None,:,None],(6,4,64)).ravel()
        def verify(z):
            act=z%4
            assert act.max()<3
            assert np.array_equal(z<4,np.take_along_axis(pay,act[...,None],-1)[...,0])
            return act
        for k,z in enumerate(d['refs']):
            act=verify(z)
            if k==0:assert not act.any()
            if k==1:assert np.array_equal(act,((z>=4).cumsum(0)-(z>=4))%3)
            if k==4:assert np.array_equal(act,direct)
            if k in (2,3):
                q=np.ones((len(regime),3));ix=np.arange(len(regime))
                for t in range(12):
                    if t==6:
                        if k==3:q[regime==0]=1.
                        else:q=q/q.sum(1,keepdims=True)+1/3
                    p=q/q.sum(1,keepdims=True)
                    assert np.allclose(p,d['belief'][k-2,t].reshape(-1,3),rtol=0,atol=1e-12)
                    a=act[t].ravel()
                    assert np.allclose(p[ix,a],p.max(1),rtol=0,atol=1e-12)
                    q[ix,a]*=np.where(z[t].ravel()>=4,0.,2.)
        for (arm,s),weights in w.items():
            for u,mode in enumerate(modes[arm]):
                z=d[arm][u,SEEDS.index(s)]
                act=verify(z)
                alt=trace(weights,arm,mode,z.reshape(12,-1),regime)
                assert np.array_equal(alt.argmax(-1),act.reshape(12,-1))
                predictions+=z.size
                row=profiles[b,arm,mode,s]
                for lab,sel in [('G',slice(0,1)),('R',slice(1,4)),('R0',slice(1,2)),('R12',slice(2,4))]:
                    for label,t0,t1 in [('before',0,6),('early',6,9),('end',9,12),('post',6,12)]:
                        sl=np.s_[t0:t1,:,sel,:]
                        assert float(row[f'{lab}_{label}'])==(act[sl]==direct[sl]).mean()
                        assert float(row[f'{lab}_{label}_correct'])==(z[sl]<4).mean()
        print(b,'OK',flush=True)
    print('Verified decisions',predictions,'profiles',len(profiles))
    result=json.loads(Path('results/decision.json').read_text())
    for arm in ARMS:
        joint=[];pass_cols=[]
        for r in rows('tests'):
            if r['arm']!=arm:continue
            if r['blocks']:
                v=np.array([float(t['diff']) for t in rows('operands') if t['arm']==arm and t['test']==r['test']]).reshape(12,5)
                good=(v.mean(0)>0);ok=v.mean()>0 and (v.mean(1)>0).sum()>=10 and good.sum()>=4
            else:
                col='early_paired6' if r['test']=='accumulate' else 'early_joint7'
                v=np.array([float(table[arm,'own',s][col]) for s in SEEDS])
                good=v>2/3;ok=v.sum()>10/3 and good.sum()>=4
            assert ok==bool(int(r['passed']))
            joint.append(good);pass_cols.append(ok)
        assert result[arm]['native']==all(pass_cols[2:])
        assert result[arm]['full']==(all(pass_cols) and np.all(joint,axis=0).sum()>=4)
    print('decision checks OK')
if __name__=='__main__':main()
