"""16F. Same optimiser and role ordering as 16, no action overrides. See free.md."""
from exam import *
sys.path.insert(0,str(ROOT/'src'))  # Prefer this cycle's report module after loading apparatus.
import experiment,exam,report
ARMS=['change','stable','repaired','blocked','misleading','fixed']
def seeds(i):
    g,o=experiment.seeds(i)
    return g+200000,o

def run_one(i):
    g,o=seeds(i);cut,axes,sign=hidden(g)
    fore,acts=parent(i);team=init(g);rng=np.random.default_rng(g+11)
    T=cut+POST
    w=dict(axes=axes,sign=np.array(sign),cut=np.array(cut),old_actions=acts)
    out=dict(command=np.empty((T,K,2,6),'f'),risk=np.empty((T,K,3)),pref=np.empty((T,K),'u1'),
             events=np.empty((T,B),'u1'),choice=np.empty((T,K,B),'u1'),pred=np.empty((T,K,B),'f2'),
             counts=np.empty((T,K,3),'u1'),sums=np.empty((T,K,3)),actual_loss=np.empty((T,K)),
             old_risk=np.empty((T,K)),ability=np.empty((T,K,2)))
    source=hashlib.sha256();access=hashlib.sha256()
    can_move=np.array([k!='blocked' for k in ARMS])
    old_ok=np.array([k in ('stable','repaired') for k in ARMS])
    explore=np.zeros(K)
    for step in range(T):
        if step in [0,cut,cut+32,cut+128,cut+600]:snapshot(team,w,step)
        package=generator(rng);digest(source,*package)
        x,b,noise,bg,e,eta,coin,option=package
        after=step>=cut
        bias=np.broadcast_to(b,(K,B)).copy()
        if after:bias[2]=0
        d=bias^noise[None,:]
        if after:
            d[4]=d[2]
            assert np.array_equal(d[4],noise)
        p0=old_result(fore,x,b);bad=old_result(fore,x,np.zeros(B))
        previous=np.where((old_ok| (not after))[:,None],p0[None,:],bad[None,:])
        if after:
            previous[2]=bad
            assert np.array_equal(previous[0],previous[2])
        # Decisions precede observation of new data. No time, regime or hidden key is an input.
        q,sel_cache=preferred(team);pref=q.argmin(1)
        action=np.where(coin[None,:]<explore[:,None],option[None,:],pref[:,None])
        assert (action==pref[:,None]).all()
        use=action==2;count=use.sum(1)
        centre,raw,actor_cache=design(team)
        u=norm(centre[:,None,:,:]+SD*eta[None,:,:,:])
        h=response(u,axes,sign)*(can_move|(not after))[:,None,None]
        pair=x[None,:,None]+bg[None,:,None]+bias[:,:,None]*h+e[None,:,:]
        data=np.concatenate((np.broadcast_to(x[None,:,None],(K,B,1)),pair),axis=2)*use[:,:,None]
        raw_p,cache=team['decoder'].forward(data);p=expit(raw_p[:,:,0])
        predicted=np.where(action==0,previous,np.where(use,p,.50))
        # Late observation is only used below; the true bias never enters the training update.
        loss=(predicted-d)**2
        paid=loss+PRICE*use
        masks=action[:,:,None]==np.arange(3)
        counts=masks.sum(1);sums=(masks*paid[:,:,None]).sum(1)
        err=(q-sums/np.maximum(1,counts))*(counts>0)/np.maximum(1,(counts>0).sum(1,keepdims=True))
        team['selector'].back(sel_cache,err[:,:,None])
        team['decoder'].back(cache,(((p-d)*use)/np.maximum(1,count[:,None]))[:,:,None])
        team['actor'].back(actor_cache,gradient_commands(centre,raw,eta[None,:,:,:].repeat(K,axis=0),loss,use))
        team['selector'].update(np.ones(K,bool))
        team['decoder'].update(count>0)
        team['actor'].update((count>0)&(np.arange(K)!=5))
        digest(access,action,previous*(action==0),data,predicted,d,paid)
        out['command'][step]=centre;out['risk'][step]=q;out['pref'][step]=pref
        out['events'][step]=b+2*noise+4*option+16*(coin<RATE)
        out['choice'][step]=action;out['pred'][step]=predicted
        out['counts'][step]=counts;out['sums'][step]=sums;out['actual_loss'][step]=paid.mean(1)
        out['old_risk'][step]=((previous-d)**2).mean(1)
        out['ability'][step]=response(centre,axes,sign)
        if step in (0,cut,cut+32,cut+128,cut+600,T-1):
            for lab,hh in [('selector',sel_cache[1]),('actor',actor_cache[1]),('decoder',cache[1]*use[:,:,None])]:
                w[f'hidden/{step}/{lab}']=hh.copy()
    snapshot(team,w,'final')
    for lab in ['W','b','V','v']:
        assert np.array_equal(w['0/actor/'+lab][5],w['final/actor/'+lab][5])
    for lab in ['command','risk','pref','choice','pred']:
        pre=out[lab][:cut]
        for j in [1,2,3]:assert np.array_equal(pre[:,0],pre[:,j])
    return dict(seed=g,parent_seed=o,cut=cut,stream=source.hexdigest(),visible=access.hexdigest(),
                arms=ARMS,batch=B,online=g+11,network=g+7,post=POST),{**w,**out}

def check(i,w):
    g,o=seeds(i);cut,axes,sign=hidden(g)
    fore,_=parent(i);team=restore(g,w)
    rng=np.random.default_rng(g+41)
    x=np.repeat(rng.uniform(-2,2,N),2);b=np.tile([0,1],N)
    bg=np.repeat(rng.normal(0,1.5,N),2)
    eps=np.repeat(rng.normal(0,.20,(N,2)),2,axis=0)
    perm=rng.permutation(len(x))
    steady=old_result(fore,x,b).reshape(N,2)
    blind=old_result(fore,x,np.zeros_like(b)).reshape(N,2)
    assert np.array_equal(blind[:,0],blind[:,1])
    oldp=np.broadcast_to(blind,(K,N,2)).copy();oldp[1]=steady
    centre=design(team)[0];q=preferred(team)[0];pref=q.argmin(1)
    pre=restore(g,w,cut);pre_q=preferred(pre)[0];pre_u=design(pre)[0]
    h=response(centre,axes,sign)
    out=dict(x=x,b=b,back=bg,noise=eps,perm=perm,steady=steady,blind=blind,
             actions=centre,q=q,preferred=pref,old=oldp,pre_q=pre_q,pre_actions=pre_u,h=h)
    def take(u,orientation=1):
        signal=response(u,axes,sign)*orientation
        signal=signal*np.array([1.,1.,0.,0.,1.,1.])[:,None]
        return (x+bg)[None,:,None]+signal[:,None,:]*b[None,:,None]+eps
    z=take(centre)
    p=decode(team,x,z)
    out['exposures']=z
    out['probe']=p
    out['deployed']=selection(pref,p,oldp)
    assert np.array_equal(p[3,:,0],p[3,:,1])
    assert np.array_equal(p[2,:,0],p[2,:,1])
    same_u=np.repeat(centre[:,:1,:],2,axis=1)
    tests={'same':take(same_u),'shuffle':z[:,perm,:],'reverse_sign':take(centre,-1),
           'pre_commands':take(pre_u),'initial':take(design(restore(g,w,0))[0]),
           'swap':take(centre[:,::-1,:])}
    for j in range(6):
        u=centre.copy();u[:,:,j]=0
        tests['drop'+str(j)]=take(norm(u))
    for lab,obs in tests.items():
        out[lab]=selection(pref,decode(team,x,obs),oldp)
    out['no_feedback']=selection(pre_q.argmin(1),decode(pre,x,take(pre_u)),oldp)
    out['no_adaptation']=oldp
    # In the repaired world only B=0 is real. Duplicate that twin for aggregate diagnostics.
    for lab in ['deployed','probe','no_feedback','no_adaptation',*tests]:
        # A shuffled negative control assigns two different objects to the duplicate pair.
        if lab=='shuffle':
            if pref[2]!=2:assert np.array_equal(out[lab][2,:,0],out[lab][2,:,1])
            else:assert np.array_equal(out[lab][2],decode(team,x,z[:,perm,:])[2])
        else:assert np.array_equal(out[lab][2,:,0],out[lab][2,:,1])
    ref=positive(g,axes,sign);out.update(ref)
    best=ref['ref_u'][int(ref['ref_j'])]
    refz=take(np.broadcast_to(np.stack([best,-best]),(K,2,6)))[0]
    out['reference']=((refz[:,0]-refz[:,1])*int(ref['ref_sign'])>1).astype(float).reshape(N,2)
    out['ref_test']=refz
    return dict(seed=g,n=N,exam=g+41,calibration=g+60),out
def run2(i,op):
    if op=='summary':
        report.ARMS=ARMS;exam.ARMS=ARMS
        report.seeds=seeds;exam.seeds=seeds
        report.main(i,Path(sys.argv[3]) if len(sys.argv)>3 else ROOT/'results/free')
        return
    assert op in ('fit','verify')
    i=int(i);g,o=seeds(i)
    a=ROOT/f'artifacts/fit_{g}.zip';b=ROOT/f'artifacts/exam_{g}.zip'
    if op=='fit':assert not a.exists() and not b.exists()
    ma,w=run_one(i)
    if op=='fit':save(a,ma,w)
    ha,u=read(a);assert ma==ha;same(w,u)
    mb,d=check(i,u)
    if op=='fit':save(b,mb,d)
    hb,v=read(b);assert mb==hb;same(d,v)
    print(i,g,op,'OK',ma['stream'],ma['visible'],flush=True)
if __name__=='__main__':run2(*sys.argv[1:3])
