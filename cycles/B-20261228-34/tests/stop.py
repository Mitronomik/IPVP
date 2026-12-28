"""Audit prefix-only features, stopping choices and cost accounting without importing the experiment."""
from check import np,root,sha,read,eq,close,table

def features(a):
    s=a['uniform_stat'].reshape(24,4,61,7)
    coeff=a['uniform_params'].reshape(24,4,2,43)[:,:,0]
    x=np.zeros((24,4,8))
    for j,k in enumerate([1,4,16,32]):
        st=s[:,j]
        gram=st[:,:7]
        solve=gram+.02*gram.trace(axis1=1,axis2=2)[:,None,None]*np.eye(7)
        w=np.linalg.solve(solve,st[:,7:34].swapaxes(1,2))
        for index,(start,end) in enumerate([(0,6),(14,35)]):
            q=w[:,:,:6] if index==0 else w[:,:,6:]
            f=4*index
            values=np.linalg.eigvalsh(q@q.swapaxes(1,2))
            x[:,j,f]=np.sqrt(values[:,-1]*6144*k/7)
            x[:,j,f+1]=values[:,-1]/np.sum(values,axis=1)
            if j:
                for m,ix in enumerate([slice(end,end+7),slice(start,end)]):
                    x[:,j,f+2+m]=abs((coeff[:,j,ix]*coeff[:,j-1,ix]).sum(1))
    return x

def verify():
    meta,d=read(root/'artifacts/stop.zip')
    rows=table('stop_systems.csv')
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    assert meta['pilot']==168
    eq(np.sort(d['perm']),np.arange(168))
    eq([r['group'] for r in rows],['pilot']*7+['main']*17)
    sizes=np.array([6144,24576,98304,196608])
    costs=.003*(sizes-sizes[0])/190464
    close(meta['cost'],costs)
    for i,r in enumerate(rows):
        seed=int(r['seed'])
        src=root/'artifacts'/f'scale_{seed}.zip'
        assert meta['sources'][i]==sha(src)
        _,a=read(src)
        ids=np.arange(24*i,24*i+24)
        x=features(a)
        close(x,d['evidence'][ids])
        eq(a['uniform_expected'].reshape(24,4,4),d['expected'][ids])
        eq(np.unpackbits(a['uniform_feedback'],axis=2).mean(2).reshape(24,4,4),d['pay'][ids])
        for method,name in enumerate(meta['methods']):
            stage,act=d['decisions'][method][:,ids]
            for t in range(24):
                # Stop at first non-continuation, without seeing any part of the future.
                for j in (range(4) if method<3 else [method-3]):
                    prefix=('sham' if method==1 else 'net')+str(j)+'_'
                    data=np.roll(x[t,j],4) if method==2 else x[t,j]
                    z=(data-d[prefix+'mean'])/d[prefix+'sd']
                    v=np.tanh(z@d[prefix+'w']+d[prefix+'b'])@d[prefix+'v']+d[prefix+'c']
                    k=np.argmax(np.r_[0.,v if method<3 else v[:2]])
                    if k<3: break
                assert (stage[t],act[t])==(j,[0,2,3][k])
            exact=d['expected'][ids,stage,act]
            use=act>0
            net=exact-.5-.02*use-costs[stage]
            close(net.mean(),float(r[name+'_net']))
            close(sizes[stage].mean(),float(r[name+'_active']))
            close(use[::3].mean(),float(r[name+'_X_accepted']))
            for t,mode in enumerate(('weakL','weakP')):
                close(((exact[t+1::3]-.5)>.02).mean(),float(r[name+'_'+mode+'_success']))
        good=min(float(r['learned_'+k+'_success']) for k in ('weakL','weakP'))>=.5
        keep=float(r['learned_X_accepted'])<=.125 and float(r['learned_active'])<.9*sizes[-1]
        eq(int(good and keep and float(r['over_shuffled'])>=.002),int(r['pass']))
        print(seed,int(r['pass']),'OK')

if __name__=='__main__': verify()
