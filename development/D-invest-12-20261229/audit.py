"""Saved-only cross-check independent of the model, exam and decision modules."""
import numpy as np
import csv
def read(n):
    with np.load(f'raw/{n}.npz') as f:return dict(f)
def rows(n):
    with open(f'results/{n}.csv') as f:return list(csv.DictReader(f))
def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)
def same(a,b):np.testing.assert_array_equal(a,b)
def forecast(k,net):
    x=np.zeros((len(k),64))
    x[:,::2]=k>=0
    x[:,1::2]=np.where(k<0,0,k*.25-1)
    for i in [0,2,4]:
        x=np.einsum('ij,jk->ik',x,net['final'+str(i)])+net['final'+str(i+1)]
        if i<4:x=np.tanh(x)
    return 1/(1+np.exp(-x[:,0]))
def freq(k):
    return np.divide(np.where(k<0,0,k).sum(1)*.125,(k>=0).sum(1),out=np.full(len(k),.6),where=(k>=0).any(1))
def trans(b,k):
    joint1=b*(.7**k)*(.3**(8-k))
    joint0=(1-b)/256
    r=np.where(k<0,b,joint1/(joint0+joint1))
    return r*.96+(1-r)*.04
def one(m,k):
    if m in models:return forecast(k,models[m])
    if m=='empirical':return freq(k)
    b=np.full(len(k),.5)
    for t in range(32):b=trans(b,k[:,t])
    return .5+.2*b
models={'net'+str(s):read('net'+str(s)) for s in [233,251,269]}
def check_static():
    u=read('A')['u'];agg={};diag={}
    tab=rows('static')
    for j,q in enumerate([.5,.55,.6,.7]):
        k=np.count_nonzero(u<q,axis=2)
        saved=read('static'+str(j))
        same(k,saved['k'])
        for row in tab:
            if float(row['q'])!=q:continue
            n=int(row['n']);m=row['method']
            x=np.where(np.arange(32)>=32-n,k,-1)
            p=one(m,x)
            close(p,saved[f'{m}_{n}'])
            same(p>.55,saved[f'{m}_{n}']>.55)
            close([p.mean(),(p>.55).mean(),abs(p-q).mean()],[float(row[jj]) for jj in ['mean','probe','mae']])
            agg[m,n,q]=(p>.55).mean()
    for r in rows('balanced'):
        n=int(r['initial']);d=int(r['skips']);m=r['method']
        x=([4]*n+[-1]*d)[-32:]
        p=one(m,np.array([[-1]*(32-len(x))+x]))[0]
        close(p,float(r['p']));assert int(p>.55)==int(r['probe'])
        if d==0:diag[m,n]=p
    print(len(agg),'static groups and 200 diagnostic rows checked',flush=True)
    return {m:diag[m,0]>.55 and diag[m,1]>.55 and diag[m,16]<=.55 and agg[m,16,.5]<=.25 and agg[m,16,.7]>=.85 for m in models}
def dynamic():
    u=np.concatenate([read('U'+str(i))['u'] for i in range(8)],1)
    boundary=read('boundary')['step']
    assert np.all((boundary>=41)&(boundary<=56))
    i=np.arange(len(u));t0=boundary-1;time=np.arange(96)
    snap={};first={};economic={}
    for row in rows('summary'):
        m=row['method'];world=row['world'];d=read(world+'_'+m)
        if world=='NN':q=np.full((len(u),96),.5)
        elif world=='SS':q=np.full((len(u),96),.7)
        elif world=='SN':q=np.where(time<t0[:,None],.7,.5)
        else:q=np.where(time<t0[:,None],.5,.7 if world=='NS' else .6)
        k=(u<q[:,:,None]).sum(2)
        z=d['seen'];a=d['a']
        same(np.where(a,k,-1),z)
        padded=np.pad(z,((0,0),(32,0)),constant_values=-1)
        b=np.full(len(u),.5)
        for t in range(96):
            past=padded[:,t:t+32]
            if m in models:p=forecast(past,models[m])
            elif m=='filter':p=.5+.2*b
            elif m=='oracle':p=q[:,t]
            elif m=='empirical':p=freq(z[:,:t])
            elif m=='window8':p=freq(past[:,-8:])
            elif m=='react':
                v=past[:,-5:]
                same(~((v>=0)&(v<5)).any(1),a[:,t]);continue
            else:
                assert m in ('always','never') and np.all(a[:,t]==(m=='always'))
                continue
            close(p,d['p'][:,t]);same(p>.55,a[:,t])
            if m=='filter':b=trans(b,z[:,t])
        elapsed=time+1-t0[:,None]
        nearest=np.where((elapsed>0)&a,elapsed,1000).min(1)
        nearest[nearest==1000]=0
        same(nearest,d['first_after']);first[m,world]=nearest
        pause=np.pad(~np.lib.stride_tricks.sliding_window_view(a,3,axis=1).any(2),((0,0),(2,0)))
        same(pause,d['paused']);same(np.column_stack((np.zeros(len(u),bool),pause[:,:-1]&a[:,1:])),d['resumed'])
        stop=np.where(pause&(elapsed>=3)&(elapsed<=16),elapsed,1000).min(1)
        stop[stop==1000]=0
        same(stop,d['first_pause16'])
        pre=pause[i,t0-1];same(pre,d['pre'])
        late=(a&(elapsed>=25)&(elapsed<=32)).sum(1)
        same(late,d['late_count'])
        value=a*(2*(q-.5)-.10);score=a*((k-4)*.25-.10)
        close(value.sum(1),d['total_expected']);close(score.sum(1),d['total_actual']);close(a.sum(1)*.10,d['total_fee'])
        v=dict(pre_pause=pre.mean(),paused16=(stop>0).mean(),probe25=late.mean()/8,active_late=(late>=6).mean(),
               expected=value.mean(),actual=score.mean(),probe=a.mean())
        if pre.any():v['return12']=((nearest[pre]>0)&(nearest[pre]<=12)).mean()
        for key,val in v.items():close(float(row[key]),val)
        snap[m,world]=v
        if world!='NW':economic[m]=economic.get(m,0.)+value.mean()/4
        if world=='SN':print(m,'checked',flush=True)
    for m in economic:
        if m=='oracle':continue
        for w,other in [('NN','NS'),('NN','NW'),('SS','SN')]:
            same(first[m,w],first[m,other])
            mask=time<t0[:,None]
            same(read(w+'_'+m)['a'][mask],read(other+'_'+m)['a'][mask])
    return snap,economic
if __name__=='__main__':
    a=check_static();z,g=dynamic()
    for r in rows('decision'):
        m='net'+r['seed']
        nn,ns,ss,sn=[z[m,w] for w in ['NN','NS','SS','SN']]
        stop=(sn['paused16']>=.70 and ss['paused16']<=.20 and nn['probe25']<=.35 and ss['probe25']>=.80)
        restart=(ns['pre_pause']>=.15 and ns['return12']>=.80 and ns['probe25']>=.70
                 and ns['probe25']-nn['probe25']>=.40 and ns['active_late']-nn['active_late']>=.40)
        gain=all(g[m]>g[c] for c in ['always','never','empirical'])
        assert [str(x) for x in [a[m],stop,restart,gain]]==[r[k] for k in ['distinguish','stop','restart','gain']]
        print(m,a[m],stop,restart,gain)
    print('All 50 worlds x methods, paired first observations and all decisions verified.')
