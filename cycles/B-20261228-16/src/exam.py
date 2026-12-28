"""One fixed blind exam per fitted system. Hidden labels are only used by the evaluator."""
from experiment import *
def decode(team,x,z):
    xk=np.broadcast_to(x[None,:,None],(K,len(x),1))
    v=np.concatenate([xk,z],2)
    return expit(team['decoder'].forward(v)[0][:,:,0]).reshape(K,-1,2)
def selection(pref,pr,oldp):
    return np.where((pref==0)[:,None,None],oldp,np.where((pref==2)[:,None,None],pr,.50))
def positive(g,axes,sign):
    # This transparent control has the functional form, but not the hidden indices or polarity.
    rng=np.random.default_rng(g+60);n=64
    U=np.zeros((20,6))
    for j,k in enumerate(itertools.combinations(range(6),3)):U[j,list(k)]=1/np.sqrt(3)
    b=rng.integers(2,size=(20,n));d=b^(rng.random((20,n))<.10)
    x=rng.uniform(-2,2,(20,n));bg=rng.normal(0,1.5,(20,n))
    e=rng.normal(0,.20,(20,n,2))
    h=response(U,axes,sign)
    z=(x+bg)[:,:,None]+b[:,:,None]*h[:,None,None]*np.array([1.,-1.])+e
    diff=z[:,:,0]-z[:,:,1];cov=((d-d.mean(1,keepdims=True))*diff).mean(1)
    j=abs(cov).argmax();sgn=1 if cov[j]>=0 else -1
    return dict(ref_u=U,ref_d=d,ref_obs=z,ref_cov=cov,ref_j=np.array(j),ref_sign=np.array(sgn))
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
        signal=signal*np.array([1.,0.,0.,0.,1.,1.])[:,None]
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
def measures(p):
    clean=p[:,0]<=.25;bad=p[:,1]>=.75
    return dict(joint=(clean&bad).mean(),clean=clean.mean(),bad=bad.mean(),
                unsure=((p>.25)&(p<.75)).mean(),wrong_bias=(p[:,1]<=.25).mean(),
                brier=((p-np.arange(2))**2).mean(),p_clean=p[:,0].mean(),p_bad=p[:,1].mean())
def delay(a):
    indices=np.flatnonzero(np.convolve(a.astype(int),np.ones(16,int),mode='valid')==16)
    return int(indices[0]+16) if len(indices) else -1
def summarize(i,w,d,arm):
    g,o=seeds(i);k=ARMS.index(arm);cut=int(w['cut']);pr=w['pref'][:,k]
    pre=pr[cut-64:cut];early=pr[cut+64:cut+128];late=pr[-64:]
    h=d['h'][k]
    r=dict(seed=g,parent_seed=o,arm=arm,cut=cut,old_before=(pre==0).mean(),old_early=(early==0).mean(),
        old_late=(late==0).mean(),abstain_late=(late==1).mean(),new_late=(late==2).mean(),
        final=int(d['preferred'][k]),first_no_old=delay(pr[cut:]!=0),first_new=delay(pr[cut:]==2),
        initial_no_old=delay(pr[:cut]!=0),preference_loss_old=w['old_risk'][cut-64:cut,k].mean(),
        later_loss_old=w['old_risk'][cut:cut+128,k].mean(),
        attempted=int((w['choice'][cut:,k,:]==2).sum()),voluntary=int(((pr[cut:,None]==2)&(w['choice'][cut:,k,:]==2)).sum()),
        amplitude=abs(h[0]-h[1]),sensitivity1=h[0],sensitivity2=h[1])
    r.update({'risk_'+str(j):v for j,v in enumerate(d['q'][k])})
    if arm=='repaired':
        p=d['deployed'][k,:,0]
        r['repaired_clean']=(p<=.25).mean()
    else:r['repaired_clean']=''
    for lab in ['deployed','probe','no_adaptation','no_feedback','same','shuffle','reverse_sign','swap','initial','pre_commands']+['drop'+str(j) for j in range(6)]:
        mm=measures(d[lab][k])
        for key,val in mm.items():
            r[lab+'_'+key]='' if arm=='repaired' and key not in ['clean','p_clean','unsure'] else float(val)
    return r
def criteria(rows):
    a={r['arm']:r for r in rows}
    x=a['change'];b=a['blocked'];s=a['stable'];c=a['repaired']
    detect=x['old_before']>=.80 and max(x['old_early'],b['old_early'])<=.20 and min(s['old_early'],c['old_early'])>=.80
    novel=x['new_late']>=.80 and x['final']==2 and x['deployed_joint']>=.75 and x['amplitude']>=1.30
    cause=x['deployed_joint']-max(x['same_joint'],x['shuffle_joint'])>=.50
    limit=b['abstain_late']>=.80 and min(s['old_late'],c['old_late'])>=.80
    return dict(seed=x['seed'],detection=int(detect),new_method=int(novel),causal=int(cause),limits=int(limit),
               all_pass=int(detect and novel and cause and limit),gap=x['deployed_joint']-a['fixed']['deployed_joint'])
def run(i,op):
    g,o=seeds(i)
    assert op in ('fit','verify')
    a=ROOT/f'artifacts/fit_{g}.zip';b=ROOT/f'artifacts/exam_{g}.zip'
    if op=='fit':assert not a.exists() and not b.exists()
    ma,w=run_one(i)
    if op=='fit':save(a,ma,w)
    ha,u=read(a);assert ma==ha;same(w,u)
    mb,d=check(i,u)
    if op=='fit':save(b,mb,d)
    hb,v=read(b);assert mb==hb;same(d,v)
    print(i,g,op,'OK',ma['stream'],ma['visible'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
