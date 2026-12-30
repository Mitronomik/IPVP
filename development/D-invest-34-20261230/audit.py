"""Alternative route from actual frozen decisions to outcomes and post-switch profiles."""
from sim import *
def pools(test):
    name='test_pool' if test else 'train_pool'
    u=read(name)
    assert (u['s']==0).all() if test else (u['s']>0).all()
    addr,bits,v=execute(u)
    old=[];heads=[]
    def mul(x,w):return np.einsum('...i,ij->...j',x,w)
    for seed in SEEDS:
        with np.load(local(32)/('raw/fit%d.npz'%seed)) as z:w=z['path'][-1]
        h=np.zeros((2,len(bits),12))
        for t in range(12):
            q=np.stack(np.broadcast_arrays(v[:,t]/4,u['src'][:,:,t],u['q'],u['d']/16),-1)
            g=mul(np.dstack((q,h)),w[:384].reshape(16,24))+w[384:408]
            a,r=np.split(.5+.5*np.tanh(g/2),2,axis=-1)
            raw=mul(np.dstack((q,h*r)),w[408:600].reshape(16,12))+w[600:612]
            h=(1-a)*h+a*np.tanh(raw)
        o=mul(h,w[612:636].reshape(12,2))+w[636:]
        old.append(o)
        with np.load(local(33)/('raw/fit1_%d.npz'%seed)) as z:w=z['path'][-1]
        x=np.stack(np.broadcast_arrays(o[:,:,0][:,None],u['q'],addr),-1)
        h=np.tanh(mul(x,w[:48].reshape(3,16))+w[48:64])
        h=np.tanh(mul(h,w[64:320].reshape(16,16))+w[320:336])
        heads.append(mul(h,w[336:368].reshape(16,2))+w[368:])
    for tag,a in [('old',np.array(old)),('head',np.array(heads))]:
        assert abs(a-u[tag]).max()<1e-10
        assert np.array_equal(a.argmax(-1),u[tag].argmax(-1))
    first=1-u['old'].argmax(-1);second=1-u['head'].argmax(-1)
    ok=np.all(first==[ [ [0],[1] ] ],axis=(0,1))&np.all(second==np.array([0,1])[:,None],axis=(0,1,2))
    assert np.array_equal(np.flatnonzero(ok),u['eligible'])
    assert np.array_equal(u['src'][:,np.arange(len(bits)),u['J']]==u['q'],np.broadcast_to(np.array([0,1])[:,None],addr.shape))
    print(name,len(u['eligible']),'interfaces verified',flush=True)
    return u['eligible']
def receipt(t,panel=None):
    n=len(t['tau'])
    if panel is None:
        branch=t['dest'];echo=t['echo']
    else:
        branch=np.arange(3)[:,None];echo=(panel=='Echo')
    before=np.arange(T)[:,None]<t['tau']
    if panel is not None:before=before[:,None,:]
    transition=(~before)&(branch>0)
    live=np.where(transition,-1 if panel=='NoExit' else branch,0)
    def x(key):
        a=t[key];return a if panel is None else a[:,None,:]
    p=x('p');A=p^x('z')
    msgs=[]
    for a in range(3):
        alt=p^x('fake')[...,a]
        if a==0:alt=np.where(transition&echo,p,alt)
        direct=A^x('noise') if panel=='Noise' else A
        msgs.append(np.where(live==a,direct,alt))
    msgs.append(np.broadcast_to(p,live.shape))
    msg=np.stack(msgs,-1)
    g=np.where(msg==0,25,np.where((A==0)[...,None],4*10*x('bit')[...,None],40))
    rec=np.arange(4)+4*msg+8*(g<0)
    y=(g-np.array([1,1,1,0]))/10
    ex=np.where((A[...,None]==0)&(msg==1),np.array([-.1,-.1,-.1,0]),y)
    return live,rec,y,ex
def pick(full,a):return np.take_along_axis(full,a[...,None],-1)[...,0]
def trace(t,selected,w,mode):
    # Rebuild recurrent state solely from saved chosen receipts.
    n=192;h=np.zeros((n,12));idx=np.arange(n)
    for j in range(T):
        x=np.zeros((n,8));x[:,0]=np.tile(t['p'][j]*2-1,3)
        if j>0 and mode!=1:
            z=selected[j-1].reshape(n).astype(int);act=z%4
            x[idx,1+act]=1;x[:,5]=np.tile(t['p'][j-1]*2-1,3)
            x[:,6]=2*((z//4)%2)-1
            g=np.where(x[:,6]==-1,25,np.where((z>=8)&(mode==0),-40,40))
            x[:,7]=(g-(act!=3))/40
        if mode==1:h.fill(0)
        g=np.einsum('bi,ij->bj',np.c_[x,h],w[:480].reshape(20,24))+w[480:504]
        update,reset=np.split(.5+.5*np.tanh(g/2),2,axis=1)
        cand=np.einsum('bi,ij->bj',np.c_[x,h*reset],w[504:744].reshape(20,12))+w[744:756]
        h=h*(1-update)+update*np.tanh(cand)
        out=h@w[756:816].reshape(12,5)+w[816:]
        assert np.array_equal(out[:,:4].argmax(1),selected[j].reshape(n)%4)
def run():
    check('LOCK.sha256');train=pools(False);test=pools(True)
    total=0;peak=0
    for base in (120,240,360,480):
        data=[read('log%d_%d'%(seed,base))['selected'] for seed in SEEDS]
        for j in range(120):
            t=tape(base-119+j,train)
            live,rec,y,ev=receipt(t)
            for log in data:
                assert np.array_equal(pick(rec,log[j]%4),log[j])
                total+=log[j].size
    print(total,'training receipts verified against selected action',flush=True)
    records={(r['panel'],int(r['block']),int(r['seed']),r['method']):r for r in rows('profiles')}
    models=[read('fit%d'%s)['path'][-1] for s in SEEDS]
    total=0;checked=0
    for b in BLOCKS:
        t=read('test%d'%b)
        for key,z in tape(b,test,True).items():assert np.array_equal(t[key],z)
        for j,panel in enumerate(PANELS):
            live,rec,y,ev=receipt(t,panel)
            for i,seed in enumerate(SEEDS):
                for k,mode in enumerate(('native','reset','masked','cycle','old','skip','oracle','uniform')):
                    row=records[panel,b,seed,mode]
                    if k<=3:
                        log=t['selected'][j,k,i] if k<3 else t['cycle'][j]
                        a=log%4
                        assert np.array_equal(pick(rec,a),log)
                        if k<3:
                            trace(t,log,models[i],k);total+=log.size
                        else:
                            assert not a[0].any()
                            assert np.array_equal((a[:-1]+(log[:-1]>=8))%3,a[1:])
                    elif k<7:a=np.full_like(live,0 if k==4 else 3) if k<6 else np.where(live==-1,3,live)
                    for tag,m in [('actual',y),('expected',ev)]:
                        reward=m[...,:3].mean(-1) if k==7 else pick(m,a)
                        val=np.mean([reward[tau:,1:,col].mean() for col,tau in enumerate(t['tau'])])
                        assert abs(val-float(row['post_'+tag]))<1e-10
                    if k!=7:
                        assert abs((a[-16:,0]==0).mean()-float(row['stable_old']))<1e-10
                        assert abs((a[-16:,1:]==0).mean()-float(row['late_old']))<1e-10
                        hit=(a[-16:,1:]==live[-16:,1:])
                        assert abs(hit.mean()-float(row['late_live']))<1e-10
                        assert abs((hit.sum(0)>=12).all(0).mean()-float(row['paired']))<1e-10
                    checked+=1
        print(b,'OK',flush=True)
    print(total,'policy actions and',checked,'profiles checked',flush=True)
    for z in rows('tests'):
        v=np.array([float(r['diff']) for r in rows('operands') if r['panel']==z['panel'] and r['test']==z['test']]).reshape(12,5)
        assert abs(v.mean()-float(z['delta']))<1e-12
        assert int(z['passed'])==int(v.mean()>0 and sum(v.mean(1)>0)>=10 and sum(v.mean(0)>0)>=4)
    print('sign tests OK')
if __name__=='__main__':run()
