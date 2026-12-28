"""Recompute actions, costs, exams and all gates straight from ZIPs, without project imports."""
from pathlib import Path
import numpy as np
import csv, io, json, zipfile

def load(path,prefix=''):
    with zipfile.ZipFile(path) as a:
        m=json.loads(a.read('metadata.json'))
        data={name[:-4]:np.load(io.BytesIO(a.read(name)),allow_pickle=False)
              for name in a.namelist() if name.endswith('.npy') and name.startswith(prefix)}
    return m,data

def check(a,b,tol=1.e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)

def squish(x):return 1/(1+np.exp(-x))
def unit(x):return x/np.sqrt((x*x).sum(1,keepdims=True))
def joint(p):return np.mean((p[:,0]<=.25)&(p[:,1]>=.75))
def evaluate(row,free):
    g=int(row['seed'])
    m,w=load(f'artifacts/fit_{g}.zip')
    meta,d=load(f'artifacts/exam_{g}.zip')
    assert m['seed']==meta['seed']==g and m['batch']==96 and meta['n']==2048
    rng=np.random.default_rng(g+5)
    cut=int(rng.integers(240,321))
    axes=sorted(rng.choice(6,3,replace=False))
    s=2*rng.integers(2)-1
    assert cut==m['cut']==w['cut'] and w['sign']==s
    check(axes,w['axes'])
    pref=np.argmin(w['risk'],axis=2)
    check(pref,w['pref'])
    for k in (1,2,3):check(pref[:cut,k],pref[:cut,0])
    ev=w['events'][:,None,:].astype(int)
    req=np.broadcast_to(pref[:,:,None],(cut+1200,6,96))
    choice=req if free else np.where(((ev&16)>0)&(np.arange(6)[None,:,None]!=4),(ev>>2)&3,req)
    check(choice,w['choice'])
    flip=(ev>>1)&1
    y=np.broadcast_to((ev&1)^flip,choice.shape).copy()
    y[cut:,2]=flip[cut:,0]
    if free:y[cut:,4]=flip[cut:,0]
    loss=(w['pred'].astype(float)-y)**2+.02*(choice==2)
    check(loss.mean(2),w['actual_loss'],.00051)
    for act in range(3):
        mask=choice==act
        check(mask.sum(2),w['counts'][:,:,act])
        check((mask*loss).mean(2),w['sums'][:,:,act]/96,.00051)
    rng=np.random.default_rng(g+41)
    x=rng.uniform(-2,2,2048).repeat(2)
    b=np.tile([0,1],2048)
    bg=rng.normal(0,1.5,2048).repeat(2)
    eps=rng.normal(0,.2,(2048,2)).repeat(2,axis=0)
    perm=rng.permutation(4096)
    for name,val in zip(['x','b','back','noise','perm'],[x,b,bg,eps,perm]):check(d[name],val)
    _,old=load('../B-20261228-15/artifacts/fit_%s.zip'%m['parent_seed'],'linked/forecast/2000/')
    def oldnet(bias):
        a,b0,c,d0=[old['linked/forecast/2000/'+k] for k in ['W','b','V','v']]
        z=2*bias-x
        inp=np.stack([x,x+1,z,z-1],axis=1)
        return squish(np.tanh(inp@a+b0)@c+d0).reshape(-1,2)
    good=oldnet(b);blind=oldnet(0)
    check(good,d['steady']);check(blind,d['blind'])
    assert joint(good)==1 and joint(blind)==0
    check(blind[:,0],blind[:,1])
    def sens(u):return np.sqrt(27)*s*u[:,axes[0]]*u[:,axes[1]]*u[:,axes[2]]
    def expose(h):return (x+bg)[:,None]+eps+b[:,None]*h
    forecast=[];amp=[];final=[]
    for arm in range(6):
        def net(name,inputs,t='final'):
            A,B,C,D=[w[f'{t}/{name}/{key}'][arm] for key in ['W','b','V','v']]
            return np.tanh(inputs@A+B)@C+D
        def settings(t):return unit(net('actor',np.eye(2),t))
        q=net('selector',np.eye(3)).ravel()
        check(q,d['q'][arm]);pref0=int(q.argmin())
        final.append(pref0)
        assert pref0==d['preferred'][arm]
        oldp=good if arm==1 else blind
        check(oldp,d['old'][arm]);check(oldp,d['no_adaptation'][arm])
        cmd=settings('final')
        check(cmd,d['actions'][arm])
        amp.append(abs(np.diff(sens(cmd))[0]))
        check(sens(cmd),d['h'][arm])
        active=arm in (0,4,5) or free and arm==1
        z=expose(sens(cmd)*active)
        check(z,d['exposures'][arm])
        def prob(obs,t='final'):
            return squish(net('decoder',np.column_stack([x,obs]),t)).reshape(-1,2)
        def pred(obs,a=pref0,t='final'):
            return [oldp,np.full_like(oldp,.5),prob(obs,t)][a]
        check(prob(z),d['probe'][arm])
        pre=net('selector',np.eye(3),cut).ravel()
        check(pre,d['pre_q'][arm])
        check(pred(expose(sens(settings(cut))*active),int(pre.argmin()),cut),d['no_feedback'][arm])
        obs={'deployed':z,'shuffle':z[perm],'same':expose(sens(cmd)[0]*active),
             'reverse_sign':expose(-sens(cmd)*active),'swap':expose(sens(cmd)[::-1]*active),
             'pre_commands':expose(sens(settings(cut))*active),'initial':expose(sens(settings(0))*active)}
        for j in range(6):
            copy=cmd.copy();copy[:,j]=0
            obs['drop'+str(j)]=expose(sens(unit(copy))*active)
        for tag,v in obs.items():check(pred(v),d[tag][arm])
        forecast.append({tag:joint(pred(v)) for tag,v in obs.items()})
    cov=(d['ref_d']-d['ref_d'].mean(1,keepdims=True))*(d['ref_obs'][:,:,0]-d['ref_obs'][:,:,1])
    j=abs(cov.mean(1)).argmax()
    assert j==d['ref_j']
    ref=expose(sens(d['ref_u'][[j]])*np.array([1,-1]))
    check(ref,d['ref_test'])
    check(((ref[:,0]-ref[:,1])*np.sign(cov[j].mean())>1.).reshape(-1,2).astype(float),d['reference'])
    early=(pref[cut+64:cut+128]==0).mean(0)
    late=pref[-64:]
    a=forecast[0]
    gates=[np.mean(pref[cut-64:cut,0]==0)>=.8 and max(early[[0,3]])<=.2 and min(early[[1,2]])>=.8,
           np.mean(late[:,0]==2)>=.8 and final[0]==2 and a['deployed']>=.75 and amp[0]>=1.3,
           min(a['deployed']-a[k] for k in ['same','shuffle'])>=.50,
           np.mean(late[:,3]==1)>=.8 and min((late[:,[1,2]]==0).mean(0))>=.8]
    gates.append(all(gates))
    assert [int(row[k]) for k in ['detection','new_method','causal','limits','all_pass']]==list(map(int,gates))
    check(a['deployed']-forecast[5]['deployed'],float(row['gap']))
    print(g,'OK',*map(int,gates),int(a['deployed']*2048),flush=True)

for free in [False,True]:
    for group in ('pilot','main'):
        root=Path('results/free' if free else 'results')/group
        rows=list(csv.DictReader((root/'criteria.csv').open()))
        assert len(rows)==(5 if group=='pilot' else 16)
        for row in rows:evaluate(row,free)
