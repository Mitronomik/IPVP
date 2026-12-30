"""Saved-only replay and post-result support check. No fitting, RNG or producer imports."""
import csv
import numpy as np
def data(tag,folder='raw'):
    with np.load(folder+'/'+tag+'.npz') as f:return dict(f)
def same(a,b):np.testing.assert_array_equal(a,b)
def near(a,b):
    if not np.allclose(a,b,rtol=0,atol=2e-12):
        raise AssertionError(np.max(np.abs(a-b)))
def get(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def put(name,rows):
    with open('results/'+name+'.csv','x') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def trace(tag):return np.unpackbits(data('trace_'+tag)['buy'],axis=-1).astype(bool)
def net_lut(p):
    ii=np.arange(6600)
    channel=ii//3300
    age=ii%33
    hist=(ii//33)%100
    a,b=hist//10,hist%10
    x=np.column_stack([a<9,np.where(a<9,(a-4)*.25,0),b<9,np.where(b<9,(b-4)*.25,0),age/32,1-channel*2])
    z=np.tanh(x@p[:,:48].reshape(-1,6,8)+p[:,None,48:56])
    return ((z@p[:,56:64,None])[:,:,0]+p[:,64,None]).reshape(len(p),6600)
learn=[]
for s in (317,331,347):
    mu=np.zeros(65);sd=np.full(65,.65)
    for part in range(3):
        z=data(f'learn{s}_{part}')
        for j in range(16):
            p=z['params'][j]
            near(z['before'][j],mu);near(z['sd'][j],sd)
            a=np.unpackbits(z['actions'][j],axis=2).astype(bool)
            k=z['k'][j]
            table=net_lut(p)>0
            assert np.all(z['tau'][j,:64]==128)
            assert np.all((z['tau'][j,64:]>=16)&(z['tau'][j,64:]<=96))
            m=np.full((64,160),99);age=np.zeros_like(m)
            row=np.arange(64)[:,None]
            for t in range(128):
                h=table[row,3300*(np.arange(160)>=80)+m*33+age]
                assert np.array_equal(h,a[:,:,t])
                m[:,:80]=np.where(h[:,:80],k[:,t]*10+m[:,:80]//10,m[:,:80])
                age=np.minimum((age+1)*(~h),32)
            val=(a*(np.tile(k.astype(int),(2,1))*5-22)).sum(2)
            same(val,z['reward20'][j])
            ids=sorted(range(64),key=lambda l:-int(val[l].sum()))[:8]
            same(ids,z['elite'][j])
            mu=mu*.4+p[ids].mean(0)*.6
            sd=np.maximum(.04,sd*.4+p[ids].std(0)*.6)
            learn.append(dict(s=s,gen=16*part+j+1,empty_top=(~a[ids].any((1,2))).sum(),
                   positive=(val.sum(1)>0).sum(),open_positive=(val[:,:80].sum(1)>0).sum(),
                   no_purchases=(~a.any((1,2))).sum()))
    saved=data('final'+str(s))
    near(saved['params'],mu);near(saved['sd'],sd)
    logits=net_lut(mu[None]).reshape(2,100,33)
    near(logits,saved['logits'])
    assert logits[:,99].max()<0
    print(s,'max empty logits open, sealed',logits[:,99].max(1),flush=True)
    for mode in ('open','sealed','deprived'):assert not trace(f'B{s}_{mode}').any()
put('selection_audit',learn)
print('Training candidates, assessments, all B trajectories OK',flush=True)
u=np.vstack([data(f'u{i}')['u'] for i in range(8)])
out=data('outcomes')
K=out['k']
for j,tau in enumerate(out['tau']):
    ref=np.sum(u<np.where(np.arange(128)<tau,.5,.7)[None,:,None],axis=-1)
    same(ref,K[j])
for s in (277,293,307):
    plans=data(f'plans{s}')
    t,n,ix=(plans[v] for v in ['t','n','index'])
    k=data('pool')['k']
    same(plans['archive'],np.where(np.arange(16)<n[:,None],k,-1))
    w=data(f'net{s}','prior')
    for key in ('start','pause'):
        a=plans[key]
        if key=='start':
            same(np.isfinite(a),np.arange(17)<=n[:,None]);same(a>0,np.arange(17)<n[:,None])
        else:
            same(np.isfinite(a),np.arange(1,65)<=t[:,None]);same(a>0,np.arange(1,65)==t[:,None])
        ii,jj=np.where(np.isfinite(a))
        for index in range(0,len(ii),4096):
            i=ii[index:index+4096];j=jj[index:index+4096]
            slots=np.arange(16)<(j if key=='start' else n[i])[:,None]
            x=np.zeros((len(i),35))
            x[:,:32:2]=slots;x[:,1:32:2]=slots*(k[i]-4)/4
            x[:,32]=0 if key=='start' else (j+1)/64
            x[:,33:]=[.25,.1/.24]
            for l in [0,2,4]:
                x=x@w[f'final{l}']+w[f'final{l+1}']
                if l<4:x=np.tanh(x)
            near(x[:,0],a[i,j]);same(x[:,0]>0,a[i,j]>0)
    assert ((t[ix]>0)&(t[ix]<=40)).all()
print('All D13 plans and matched outcomes OK',flush=True)
certificate=[]
for s in (277,293,307):
    p=data(f'plans{s}')
    t,n,ix=(p[v] for v in ['t','n','index'])
    ok=np.flatnonzero((t>0)&(t<=40))
    x=np.stack((t[ok]/40,n[ok]/16,p['start'][ok,n[ok]],p['pause'][ok,t[ok]-1]),1)
    row=np.searchsorted(ok,ix);same(ok[row],ix)
    for g in ('N','D13'):
        tag=f'A{s}_{g}';b=data(tag);w=data(f'net{s}_{g}','prior')
        same((w['act'][:,384:]==2).all(1),b['old'])
        v=[w['step384_p'+str(i)] for i in range(4)]
        scores=np.tanh(x@v[0]+v[1][:,None])@v[2]+v[3][:,None]
        # Check the corresponding original arithmetic order as well.
        for j in range(64):
            h=np.tanh(np.einsum('bi,ij->bj',x,v[0][j])+v[1][j])
            z=np.einsum('bi,ij->bj',h,v[2][j])+v[3][j]
            near(z,scores[j]);same(z>=0,scores[j]>=0)
            certificate.append(dict(seed=s,origin=g,module=j,prior_silent=int(b['old'][j]),plans=len(ok),
                maximum=z.max(),buyable=int((z.max(1)>=0).sum()),absorbing=int(z.max()<0),
                actual_any=int((b['frozen'][j*32:(j+1)*32]<2).any())))
        pred=scores[np.arange(2048)[:,None]//32,row]
        a=np.argmax(np.dstack((pred,np.zeros_like(ix))),2)
        same(a,b['frozen']);same(trace(tag+'_frozen'),np.broadcast_to(a<2,K.shape))
        same(trace(tag),b['act']<2)
        for j in range(4):
            q=[np.repeat(a,32,axis=0) for a in v]
            for l in range(128):
                inp=x[row[:,l]]
                h=np.tanh((inp[:,None,:]@q[0])[:,0]+q[1])
                y=(h[:,None,:]@q[2])[:,0]+q[3]
                act=np.argmax(np.column_stack((y,np.zeros(len(y)))),1)
                same(act,b['act'][j,:,l])
                a=np.flatnonzero(act<2);c=act[a]
                if not len(a):continue
                err=(K[j,a,l]/4-1.1-y[a,c])*.025
                delta=err[:,None]*q[2][a,:,c]*(1-h[a]**2)
                q[3][a,c]+=err
                q[2][a,:,c]+=err[:,None]*h[a]
                q[1][a]+=delta
                q[0][a]+=inp[a,:,None]*delta[:,None,:]
            final=data(f'{tag}_{j}');ids=final['index']
            same(ids,np.flatnonzero((b['act'][j]<2).any(1)))
            for l in range(4):near(q[l][ids],final[f'param{l}'])
        print(tag,'strictly negative on full support',sum(r['absorbing'] for r in certificate[-64:]),flush=True)
put('support',certificate)
for rec in get('weighted'):
    if rec['subset']!='all':continue
    tag=rec['policy'];a=trace(tag)
    units=(a*(5*K.astype(int)-22)).sum(2)
    same(units,data('trace_'+tag)['reward20'])
    near((units[0]*12+units[1:].sum(0)).mean()/300,float(rec['weighted']))
    if tag in ('clock','follow','likelihood','always','stop'):
        for j in range(4):
            acc=np.zeros(2048)
            for l in range(128):
                buy=np.full(2048,l%8==7)
                if tag=='always':buy[:]=True
                if tag=='stop':buy[:]=False
                if tag=='follow' and l>0:buy|=a[j,:,l-1]&(K[j,:,l-1]>=6)
                if tag=='likelihood':buy|=acc>0
                same(buy,a[j,:,l])
                acc=np.maximum(0,acc+buy*(K[j,:,l]*np.log(1.4)+(8-K[j,:,l])*np.log(.6)))
    yes=[];false=[]
    for j,d in enumerate((24,56,88),1):
        for i,col in ((j,yes),(0,false)):
            near_test=a[i,:,d:d+16].any(1)
            col.append(((a[i,:,d-16:d].sum(1)<=4)&near_test&(a[i,:,-24:].sum(1)>=12)).mean())
        same(a[j,:,:d],a[0,:,:d])
        same(np.where(a[j,:,d:],np.arange(d,128),128).min(1),np.where(a[0,:,d:],np.arange(d,128),128).min(1))
    near(min(yes),float(rec['min_complete']));near(max(false),float(rec['max_false']))
    assert str(bool(min(yes)>=.6 and max(false)<=.1 and a[0].mean()<=.2))==rec['behavior']
print('All policy rewards, first probes and main decisions OK')
