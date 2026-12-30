"""Saved-data verification, no RNG, selection, producer imports or new sessions."""
import csv
import numpy as np
def get(name):
    with np.load('raw/'+name+'.npz') as f:return dict(f)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def equal(x,y):np.testing.assert_array_equal(x,y)
def near(x,y):
    if not np.allclose(x,y,rtol=0,atol=2e-12):raise AssertionError(np.max(np.abs(x-y)))
def check_plan(s,j):
    p=get(f'plans{s}_{j}');pool=get('pool'+str(j))
    with np.load(f'prior/net{s}.npz') as net:w=[net['final'+str(i)] for i in range(6)]
    n=p['n'];t=p['t']
    a=np.where(np.arange(16)<n[:,None],pool['k'],-1)
    equal(a,p['archive'])
    equal(np.isfinite(p['start']),np.arange(17)<=n[:,None])
    equal(p['start']>0,np.arange(17)<n[:,None])
    equal((n==0)|(n==17),t==0)
    equal(np.isfinite(p['pause']),np.arange(1,65)<=t[:,None])
    equal(p['pause']>0,np.arange(1,65)==t[:,None])
    for key in ('start','pause'):
        i,b=np.nonzero(np.isfinite(p[key]))
        for z in range(0,len(i),4096):
            row=i[z:z+4096];d=b[z:z+4096];x=np.zeros((len(row),35))
            obs=np.where(np.arange(16)<d[:,None],a[row],-1) if key=='start' else a[row]
            x[:,:32:2]=obs!=-1
            x[:,1:32:2]=np.maximum(obs,0)/4-x[:,:32:2]
            x[:,32]=0 if key=='start' else (d+1)/64
            x[:,33:]=[.25,.1/.24]
            for l in [0,2,4]:
                x=x@w[l]+w[l+1]
                if l<4:x=np.tanh(x)
            near(x[:,0],p[key][row,d])
            equal(x[:,0]>0,p[key][row,d]>0)
    sl=slice(0,384) if j==1 else slice(384,None)
    ix=inputs['index'][:,sl];nb=n[ix];tb=t[ix]
    assert np.all((tb>=1)&(tb<=40))
    equal(inputs['t'][:,sl],tb);equal(inputs['state'][:,sl],pool['state'][ix])
    near(inputs['x'][:,sl],np.dstack((tb/40.,nb/16.,p['start'][ix,nb],p['pause'][ix,tb-1])))
    total=np.maximum(a[ix],0).sum(2)
    # nb=16 overflows int8 at 128, compute count in a wide type
    log=total*np.log(1.4)+(nb.astype(int)*8-total)*np.log(.6)
    near(1/(1+np.exp(-log)),inputs['b'][:,sl])
def audit_policy(z,net,gain):
    # Reconstruct each next parameter vector from the recorded chosen reward.
    p=[z[f'step0_p{i}'].copy() for i in range(4 if net else 2)]
    for j in range(512):
        if j in (8,384):
            for i,v in enumerate(p):near(v,z[f'step{j}_p{i}'])
        if net:
            x=inputs['x'][:,j]
            h=np.tanh((x[:,None,:]@p[0])[:,0]+p[1])
            v=(h[:,None,:]@p[2])[:,0]+p[3]
        else:v=p[0]/p[1]
        near(v,z['pred'][:,j])
        a=np.argmax(np.column_stack((v,np.zeros(64))),1)
        if j<384:a=np.where(inputs['coin'][:,j]<.12,inputs['force'][:,j],a)
        equal(a,z['act'][:,j])
        pay=gain[np.arange(64),j,a]
        near(pay,z['pay'][:,j])
        if j>=384:continue
        row=np.where(a<2)[0];col=a[row]
        if net:
            err=pay[row]-v[row,col]
            delta=p[2][row,:,col]*err[:,None]*(1-h[row]**2)
            p[2][row,:,col]+=.025*err[:,None]*h[row]
            p[3][row,col]+=.025*err
            p[0][row]+=.025*delta[:,None]*x[row,:,None]
            p[1][row]+=.025*delta
        else:
            p[0][row,col]+=pay[row]
            p[1][row,col]+=1
def value(a):return np.take_along_axis(gain[:,384:],a[:,:,None],2)[:,:,0]
def lower(v):
    x=v.mean(1)
    return x.mean()-1.96*np.sqrt(((x-x.mean())**2).sum()/63)/8
extra=[]
for s in (277,293,307):
    inputs=get('inputs'+str(s))
    for j in (1,2):check_plan(s,j)
    u=np.vstack([get(f'u{s}_{j}')['u'] for j in (0,1)])
    t=inputs['t'];early=t[:,384:]<=24
    assert early.mean()>=.5
    ok=True
    for world in ('L','E','N','D13'):
        env=get(f'out{s}_{world}')
        net=get(f'net{s}_{world}');table=get(f'table{s}_{world}')
        z=get(f'comparison{s}_{world}')
        dates=np.dstack((t,t+24)).astype(float)
        if world=='D13':
            switches=inputs['change']<.5*(1-.96**np.dstack((t,np.full_like(t,24))))
            good=(inputs['state'][:,:,None]+switches.cumsum(2))%2
            ex=.1+.4*(inputs['state'][:,:,None]-.5)*.96**dates
            posterior=.1+.4*(inputs['b'][:,:,None]-.5)*.96**dates
        else:
            good=np.zeros_like(dates,dtype=bool)
            if world=='E':good[:,8:]=dates[:,8:]<=24
            if world=='L':good[:,8:]=dates[:,8:]>24
            ex=posterior=.4*good-.1
            common=get(f'net{s}_E')
            for k in ('pred','act','pay'):equal(common[k][:,:8],net[k][:,:8])
            for i in range(4):equal(common[f'step8_p{i}'],net[f'step8_p{i}'])
        equal(good,env['good'])
        k=(u<np.where(good,.7,.5)[:,:,:,None]).sum(3)
        equal(k,env['k'])
        gain=np.dstack((k/4.-1.-.1,np.zeros_like(t)));near(gain,env['gain'])
        near(env['expected'],np.dstack((ex,np.zeros_like(t))))
        equal(env['oracle'],np.dstack((posterior,np.zeros_like(t))).argmax(2))
        audit_policy(net,True,gain);audit_policy(table,False,gain)
        cross=get('net'+str(s)+'_'+('L' if world=='E' else 'E'))
        choices=dict(net=net['act'][:,384:],table=table['act'][:,384:],transfer=cross['act'][:,384:],
               original=np.zeros_like(t[:,384:]),later=np.ones_like(t[:,384:]),
               skip=np.full_like(t[:,384:],2),oracle=env['oracle'][:,384:])
        for name,a in choices.items():
            equal(z[name],a);near(value(a),z['pay_'+name])
            near(z['expected_'+name],np.take_along_axis(env['expected'][:,384:],a[:,:,None],2)[:,:,0])
            rec=next(r for r in rows('performance') if (r['seed'],r['world'],r['policy'])==(str(s),world,name))
            near(float(rec['mean']),value(a).mean())
            if name!='net':
                rec=next(r for r in rows('pairs') if (r['seed'],r['world'],r['relative_to'])==(str(s),world,name))
                near(float(rec['low']),lower(value(z['net'])-value(a)))
        old=value(z['original']);own=value(z['net']);diff=own-old
        neg=(net['pred'][:,384:,0][early]<0).mean()
        if world in ('L','N'):ok &= neg>=.75 and old.mean()<0 and lower(diff)>.04
        if world in ('L','E'):ok &= lower(own-value(z['transfer']))>.04
        if world=='L':ok &= (z['net'][early]==1).mean()>=.75
        if world=='E':ok &= neg<=.25 and (z['net'][early]==0).mean()>=.75
        if world=='N':ok &= (z['net']==2).mean()>=.75
        if world=='D13':transfer='NO_OBSERVED_LOSS' if old.mean()>=0 else ('CORRECTED' if lower(diff)>0 and own.mean()>0 else 'NOT_CORRECTED')
        for name,keep in [('all',np.ones_like(early)),('early',early),('late',~early)]:
            if not keep.any():continue
            extra.append(dict(seed=s,world=world,subset=name,count=int(keep.sum()),old=old[keep].mean(),
                         corrected=own[keep].mean(),pred_old_negative=(net['pred'][:,384:,0][keep]<0).mean(),
                         old_expected=z['expected_original'][keep].mean(),new_expected=z['expected_net'][keep].mean()))
        print(s,world,'all skipped lives',int((z['net']==2).all(1).sum()),'improved lives',int((diff.mean(1)>0).sum()),'positive lives',int((own.mean(1)>0).sum()))
    result=next(r for r in rows('verdict') if r['seed']==str(s))
    assert str(ok)==result['joint'] and result['D13']==transfer
with open('results/posthoc.csv','x') as f:
    writer=csv.DictWriter(f,fieldnames=extra[0]);writer.writeheader();writer.writerows(extra)
print('All checks completed')
