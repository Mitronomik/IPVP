"""Audit matched histories and estimate post-probe outcomes."""
from run41 import ROOT,read,COHORT,N,T,np
import pandas as pd

def audit(d):
    a,b,c=d['abc'].T
    f,p,r,s=d['first'],d['prefix'],d['r'],d['s']
    keep=f>=0
    j=np.arange(T)
    ix=np.arange(N)
    q=np.where(keep,f,r+7)
    assert np.all((p>=0)==(j<=q[:,None]))
    probe=(p%16==a[:,None])&(p>=0)&(j>=r[:,None])
    assert np.array_equal(probe.sum(1),keep.astype(int))
    assert np.all(probe[keep].argmax(1)==f[keep])
    assert np.all((f[keep]>=r[keep])&(f[keep]<r[keep]+8))
    place=np.where(j<s[:,None],a[:,None],np.where(j<r[:,None],b[:,None],-1))
    u=d['tape'][ix[:,None],j,np.maximum(0,p)%16]
    check=(p>=0)&(j!=f[:,None])
    assert np.array_equal(p[check]//16,((u==2)|((place==p%16)&(u==1)))[check])
    log=d['log']
    assert np.all(log[:,:,:,~keep]==-1)
    assert np.all(log[:,:,:,keep]>=0)
    assert np.array_equal(log[0,:,:,:,0]%16,log[1,:,:,:,0]%16)
    for k,target in enumerate((a,c)):
        stream=log[k][:,:,keep,:]
        z=d['tape'][ix[keep,None],f[keep,None]+np.arange(1,19),stream%16]
        assert np.array_equal(stream//16,(z==2)|((z==1)&(stream%16==target[keep,None])))

def score(row):
    seed=row['seed']
    meta,d=read(ROOT/f'artifacts/matched_{seed}.zip')
    assert meta['row']==row
    audit(d)
    ids=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=seed)
    take=d['first']>=0
    a,b,c=d['abc'][take].T
    rows=[]
    for cut in (0,1):
        choices=d['log'][:,:,cut][:,:,take,:]%16
        old=choices==a[:,None]
        correct=choices==np.stack([a,c])[:,None,:,None]
        late=correct[:,:,:,12:].sum(-1)>=5
        timely=(old[1,1,:,:4].sum(-1)<=1).mean()
        retained=(old[0,0,:,:4].sum(-1)>=3).mean()
        pairs=(late[0,0]&late[1,1]).sum()
        trials=dict(**ids,cut=cut,reached=int(take.sum()),coverage=take.mean(),
                    timely=timely,retained=retained,late_n=pairs,late=pairs/N)
        for count in range(5):
            trials['c1_count'+str(count)]=int((old[1,1,:,:4].sum(-1)==count).sum())
        trials['a0_retained_n']=int((old[0,0,:,:4].sum(-1)>=3).sum())
        for k,name in enumerate(['a','c']):
            for bit in (0,1):
                prefix=name+str(bit)
                trials[prefix+'_old6']=old[k,bit,:,:6].sum(1).mean()
                trials[prefix+'_late']=late[k,bit].mean()
                trials[prefix+'_first']=old[k,bit,:,0].mean()
                trials[prefix+'_hits6']=correct[k,bit,:,:6].mean()
        rows.append(trials)
    x,y=rows
    loss=x['c1_old6']-y['c1_old6']
    return rows,dict(**ids,reach=int(x['coverage']>=.80),
            early=int(x['coverage']>=.80 and x['timely']>=.60 and x['retained']>=.60),
            recovery=int(x['coverage']>=.80 and x['late']>=.60),
            extra=loss,archive=int(loss>=1),help=x['a0_old6']-y['a0_old6'])

if __name__=='__main__':
    rows,decisions=zip(*(score(row) for row in COHORT))
    df=pd.DataFrame(sum(rows,[]))
    df.to_csv(ROOT/'results/matched.csv',index=False,float_format='%.10f')
    verdict=pd.DataFrame(decisions)
    verdict.to_csv(ROOT/'results/criteriaA.csv',index=False,float_format='%.10f')
    print(df[df.group=='16'].drop(columns=['group','seed']).groupby('cut').mean().T.round(5))
    print(df.groupby(['group','cut'])[['reached','late_n']].sum())
    print(verdict.groupby('group')[['reach','early','recovery','archive']].sum())
    print(verdict.groupby('group')[['extra','help']].mean())
