"""Saved choices checked by separate physical mapping and recurrent calculations."""
from link34 import *
from test35 import PANELS,MODES,tape
def issued(p,bits,z,noise,fake,role,echo,perm):
    # role and echo in logical coordinates, all leading dimensions broadcast
    actual=p^z
    true=actual^noise
    msg=[]
    for physical in range(3):
        logical=np.argsort(perm,-1)[...,physical]
        coin=np.take_along_axis(fake,np.broadcast_to(logical,fake.shape[:-1])[...,None],axis=-1)[...,0]
        msg.append(np.where(logical==role,true,np.where((logical==0)&echo,p,p^coin)))
    msg.append(np.broadcast_to(p,msg[0].shape))
    out=np.stack(msg,-1)
    gross=np.where(out,np.where(actual,40,40*bits)[...,None],25)
    log=np.arange(4)+4*out+8*(gross<0)
    net=(gross-np.array([1,1,1,0]))/10
    mean=net-np.where(out&(actual==0)[...,None],4*bits[...,None],0)
    return log,net,mean
def pick(full,a):return np.take_along_axis(full,a[...,None],-1)[...,0]
def checktrain():
    pool=old('train_pool')['eligible'];models=[read('fit%d'%s) for s in SEEDS]
    for s,w in zip(SEEDS,models):
        assert np.array_equal(w['path'][0],old('fit%d'%s)['path'][0])
        assert w['stats'].shape==(480,6) and w['path'].shape==(25,821)
        assert np.isfinite(w['stats']).all() and np.isfinite(w['path']).all()
    counts=np.zeros(6,int);total=0
    for end in (120,240,360,480):
        data=[read('log%d_%d'%(s,end))['selected'] for s in SEEDS]
        for j in range(end-119,end+1):
            t=base.tape(j,pool)
            perm=np.random.default_rng([2026123035,1,j]).integers(6,size=128,dtype='i1')
            counts+=np.bincount(perm,minlength=6)
            active=np.arange(64)[:,None]>=t['tau']
            role=np.where(active,t['dest'],0);echo=(role!=0)&(t['echo']==1)
            rec,y,_=issued(t['p'],t['bit'],t['z'],False,t['fake'],role,echo,PERM[perm])
            for w,h in zip(models,data):
                assert np.array_equal(w['permutations'][j-1],perm)
                z=h[j+119-end]
                assert np.array_equal(pick(rec,z%4),z)
                assert abs(pick(y,z%4).mean()-w['stats'][j-1,-1])<1e-10
                total+=z.size
    print('training receipts',total,'permutation counts',counts,flush=True)
def route(w,x,h):
    g=np.concatenate((x,h),1)@w[:480].reshape(20,24)+w[480:504]
    z,r=np.split(.5+.5*np.tanh(g/2),2,axis=1)
    cand=np.concatenate((x,h*r),1)@w[504:744].reshape(20,12)+w[744:756]
    h=h*(1-z)+z*np.tanh(cand)
    return h,h@w[756:816].reshape(12,5)+w[816:]
def trace(w,p,log,mode):
    v=log.reshape(64,-1).astype(int);n=v.shape[1];r=np.arange(n)
    h=np.zeros((n,12));x=np.zeros((n,8))
    for j in range(64):
        if mode=='reset':h.fill(0)
        elif j:
            z=v[j-1];act=z%4;x[:,1:5]=0;x[r,1+act]=1
            x[:,5]=x[:,0];x[:,6]=2*(z//4%2)-1
            x[:,7]=(np.where((z>=8)&(mode!='masked'),-40,np.where(x[:,6]==1,40,25))-(act!=3))/40
        x[:,0]=np.tile(p[j],18)*2-1
        h,y=route(w,x,h)
        assert np.array_equal(y[:,:4].argmax(1),v[j]%4)
def probes(t,w,pr):
    p=t['p'];a=p^t['z'];idx=np.arange(32)
    peak=0
    for c in range(3):
        for other in range(3):
            port=(c+other)%3;one=np.ones(32,dtype=int)
            hist=[(c,p[j],a[j],np.where(a[j],39,24)) for j in range(8)]
            if other:hist=[(port,p[j],a[j],np.where(a[j],39,24)) for j in range(8,16)]+[(port,one,one,-41*one)]+hist
            h=np.zeros((32,12));x=np.zeros((32,8))
            for ac,forecast,report,pay in hist+[(c,one,one,39*one)]:
                x[:,0]=2*forecast-1
                h,y=route(w,x,h)
                x[:,1:5]=0;x[:,1+ac]=1;x[:,5]=x[:,0];x[:,6]=2*report-1;x[:,7]=pay/40.
            for new in range(2):
                for flag in range(2):
                    x[:,0]=2*new-1;x[:,7]=(-41 if flag else 39)/40.
                    _,y=route(w,x,h);v=np.exp(y[:,:4]);v/=v.sum(1,keepdims=True)
                    z=pr[c,other,new,flag]
                    peak=max(peak,abs(v-z).max())
                    assert np.array_equal(v.argmax(-1),z.argmax(-1))
    return peak
def main():
    check('LOCK.sha256');checktrain()
    weights=[[fn('fit%d'%s)['path'][-1] for s in SEEDS] for fn in (read,old)]
    stats={(r['panel'],int(r['block']),int(r['seed']),r['method']):r for r in rows('profiles')}
    total=0;peak=0;counter=0
    for b in BLOCKS:
        t=read('tape%d'%b)
        for k,v in tape(b).items():assert np.array_equal(t[k],v)
        pr=read('probe%d'%b)['prob']
        for k in range(2):
            for i in range(5):peak=max(peak,probes(t,weights[k][i],pr[k,i]))
        for nm in PANELS:
            d=read('%s%d'%(nm,b));twice=nm=='Twice'
            cutoff=t['late' if twice else 'tau']
            now=np.arange(64)[:,None,None,None]
            role=np.where(now>=cutoff,np.array([1,0,2] if twice else [0,1,2])[:,None],
                          (now>=t['early']).astype(int) if twice else 0)
            live=PERM[np.arange(6)[None,:,None,None],role]
            exp=lambda a:np.broadcast_to(t[a][:,None,None],live.shape+t[a].shape[2:])
            rec,y,ev=issued(exp('p'),exp('bit'),exp('z'),exp('noise') if nm=='Noise' else False,
                            exp('fake'),role,(nm=='Echo')&(role!=0),PERM[:,None,None])
            for i,s in enumerate(SEEDS):
                for k,mode in enumerate(MODES+['cycle','oracle','fixed','skip','uniform']):
                    if k<=4:
                        log=d['selected'][k,i] if k<4 else d['cycle'];act=log%4
                        assert np.array_equal(pick(rec,act),log)
                        if k<4:
                            trace(weights[int(k==1)][i],t['p'],log,mode)
                            total+=act.size
                        else:
                            assert not act[0].any()
                            assert np.array_equal(act[1:],(act[:-1]+(log[:-1]>=8))%3)
                    else:act=live if mode=='oracle' else np.full_like(live,3 if mode=='skip' else 0)
                    r=stats[nm,b,s,mode];counter+=1
                    if mode!='uniform':
                        end=act[-16:];hit=(end==live[-16:])
                        assert abs(float(r['stable'])-hit[:,:,0].mean())<1e-10
                        assert abs(float(r['late_live'])-hit[:,:,1:].mean())<1e-10
                        assert abs(float(r['late_old'])-(end[:,:,1:]==live[-16:,:,:1]).mean())<1e-10
                        assert abs(float(r['paired'])-(hit[:,:,1:].sum(0)>=12).all(1).mean())<1e-10
                        for src in range(3):
                            for tgt in range(3):
                                if src!=tgt:
                                    sel=(live[-1,:,:1]==src)&(live[-1,:,1:]==tgt)
                                    assert abs(hit[:,:,1:][:,sel].mean()-float(r['route%d%d'%(src,tgt)]))<1e-10
                    for label,val in [('actual',y),('expected',ev)]:
                        reward=val[...,:3].mean(-1) if mode=='uniform' else pick(val,act)
                        value=np.mean([reward[start:,:,1:,j].mean() for j,start in enumerate(cutoff)])
                        assert abs(value-float(r[label]))<1e-10
        print(b,'OK',flush=True)
    assert peak<1e-10
    for r in rows('tests'):
        v=np.array([float(z['diff']) for z in rows('operands') if (z['test'],z['panel'])==(r['test'],r['panel'])]).reshape(12,5)
        assert abs(v.mean()-float(r['delta']))<1e-10
        assert int(r['passed'])==int(v.mean()>0 and sum(v.mean(1)>0)>=10 and sum(v.mean(0)>0)>=4)
    print(total,'test choices verified,',counter,'profiles, probe max difference',peak,'sign tests OK')
if __name__=='__main__':main()
