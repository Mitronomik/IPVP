"""Cross-check behavior, reward, budget and verdict from the archived trajectories."""
from common import *
from exam36 import tape
assert hashlib.sha256((B35/'audit35.py').read_bytes()).hexdigest()=='29ce5b794842a88f6854162e1387ff71ce8c189564e423e359b6428575416817'
from audit35 import issued,pick,checktrain,route,probes

def trace(w,p,v,mode):
    v=v.reshape(64,-1).astype(int);n=v.shape[1];r=np.arange(n)
    h=np.zeros((n,12));x=np.zeros((n,8))
    for j in range(64):
        if mode.endswith('reset'):h.fill(0)
        elif j:
            z=v[j-1];act=z%4;x[:,1:5]=0;x[r,1+act]=1
            x[:,5]=x[:,0];x[:,6]=2*(z//4%2)-1
            x[:,7]=(np.where((z>=8)&(not mode.endswith('masked')),-40,np.where(x[:,6]==1,40,25))-(act!=3))/40
        x[:,0]=np.tile(p[j],18)*2-1
        h,y=route(w,x,h)
        a=y[:,:(4 if mode.startswith('free') else 3)].argmax(1)
        if mode=='P':a[x[:,0]<0]=3
        assert np.array_equal(a,v[j]%4)

def verify(blocks):
    weights=[[(read(f'fit{s}') if arm=='D36' else prior(s))['path'][j//20] for s in SEEDS] for arm in ARMS for j in STAGES]
    profile={(int(r['block']),r['panel'],r['arm'],int(r['stage']),r['mode'],int(r['seed'])):r for r in rows('profiles')}
    alt={(int(r['block']),r['panel'],r['method']):r for r in rows('alternatives')}
    total=0;peak=0;counter=0
    for b in blocks:
        t=read(f'tape{b}')
        for k,v in tape(b).items():assert np.array_equal(t[k],v)
        pr=read(f'probe{b}')['prob']
        for k in range(4):
            for i in range(5):peak=max(peak,probes(t,weights[k][i],pr[k,i]))
        for nm in PANELS:
            d=read(nm+str(b));twice=nm=='Twice'
            cutoff=t['late' if twice else 'tau']
            now=np.arange(64)[:,None,None,None]
            role=np.where(now>=cutoff,np.array([1,0,2] if twice else [0,1,2])[:,None],
                          (now>=t['early']).astype(int) if twice else 0)
            live=PERM[np.arange(6)[None,:,None,None],role]
            exp=lambda a:np.broadcast_to(t[a][:,None,None],live.shape+t[a].shape[2:])
            rec,y,ev=issued(exp('p'),exp('bit'),exp('z'),exp('noise') if nm=='Noise' else False,
                            exp('fake'),role,(nm=='Echo')&(role!=0),PERM[:,None,None])
            def check(z,r):
                end=z[-16:];hit=end==live[-16:];buy=end[:,:,1:]<3
                def test(key,v):assert abs(float(r[key])-v)<1e-10,(b,nm,key,r[key],v)
                test('stable',hit[:,:,0].mean());test('buy',buy.mean());test('live',hit[:,:,1:].mean())
                test('quality',hit[:,:,1:].sum()/max(1,buy.sum()));test('paired',(hit[:,:,1:].sum(0)>=12).all(1).mean())
                for src in range(3):
                    for tgt in range(3):
                        if src!=tgt:
                            sel=(live[-1,:,:1]==src)&(live[-1,:,1:]==tgt)
                            test(f'route{src}{tgt}',hit[:,:,1:][:,sel].mean())
                for label,val in [('actual',pick(y,z)),('expected',pick(ev,z)),
                                   ('same_times_uniform',np.where(z==3,ev[...,3],ev[...,:3].sum(-1)/3))]:
                    test(label,np.mean([val[start:,:,1:,j].mean() for j,start in enumerate(cutoff)]))
            for idx,method in enumerate(('skip','zero','zeroP','cycle','cycleP','direct')):
                z=d['alt'][idx]
                if method.startswith('cycle'):
                    loss=(pick(y,z)<0)&(z<3)
                    at=(loss.cumsum(0)-loss)%3
                    assert np.array_equal(z,np.where((exp('p')==0)&(method=='cycleP'),3,at))
                else: assert (z==dict(skip=3,zero=0,zeroP=(1-exp('p'))*3,direct=live)[method]).all()
                check(z,alt[b,nm,method])
            for ar,arm in enumerate(ARMS):
                for st,stage in enumerate(STAGES):
                    for k,mode in enumerate(MODES):
                        for i,s in enumerate(SEEDS):
                            log=d['selected'][ar,st,k,i];act=log%4
                            assert np.array_equal(pick(rec,act),log)
                            trace(weights[ar*2+st][i],t['p'],log,mode)
                            check(act,profile[b,nm,arm,stage,mode,s])
                            total+=act.size;counter+=1
        print(b,'OK',flush=True)
    assert peak<1e-10
    print(total,'decisions',counter,'profiles',peak,'maximum probe error')

def verify_summary():
    checktrain()
    for s in SEEDS:
        u=read(f'fit{s}');p=prior(s)
        assert np.array_equal(u['path'][0],p['path'][0]) and np.array_equal(u['permutations'],p['permutations'])
        for j in range(1,19):
            assert all(np.array_equal(a[...,3],b[...,3]) for a,b in zip(base.restore(u['path'][0])[-2:],base.restore(u['path'][j])[-2:]))
        for e in (120,240,360):
            assert (read(f'log{s}_{e}')['selected']%4<3).all()
    from collections import defaultdict
    ops=defaultdict(list)
    for r in rows('operands'):
        ops[r['panel'],r['arm'],r['part'],r['test']].append(float(r['diff']))
    for r in rows('decision'):
        parts=list('ABC') if r['part']=='ABC' else [r['part']]
        z=np.stack([v for (p,a,k,m),v in ops.items() if p==r['panel'] and a==r['arm'] and k in parts]).reshape(-1,12,5)
        blocks=z.mean(2)>0;seeds=z.mean(1)>0
        ok=(z.mean((1,2))>0)&(blocks.sum(1)>=10)&(seeds.sum(1)>=4)
        nb,ns=blocks.all(0).sum(),seeds.all(0).sum()
        assert tuple(map(int,[r[key] for key in ('total','met','common_blocks','common_seeds','passed')]))==(len(z),ok.sum(),nb,ns,int(ok.all() and nb>=10 and ns>=4))
    print(len(ops),'contrasts, training mask, paired origins and decisions OK')

if __name__=='__main__':
    check('LOCK.sha256')
    if len(sys.argv)==1:verify_summary();verify(BLOCKS)
    elif sys.argv[1]=='summary':verify_summary()
    else:verify(BLOCKS[int(sys.argv[1])::4])
