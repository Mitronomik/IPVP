"""Audit B33C continued learning and compare deployment on the identical test draws."""
from check import np,root,sha,read,eq,close,predict,table

def audit(r):
    seed=int(r['seed'])
    p=root/'artifacts'/f'trust_{seed}.zip'
    _,d=read(p)
    m,a=read(root/'artifacts'/f'adapt_{seed}.zip')
    assert sha(p)==m['sha256']
    eq(np.sort(a['train_perm']),np.arange(4096))
    assert np.all((.47<=a['train_background'])&(a['train_background']<=.53))
    for k in ('varied','constant','shuffled'):
        for field in ('mean','sd'): eq(d['new_'+field],a[k+'_'+field])
        assert not np.array_equal(d['new_w'],a[k+'_w'])
    rng=np.random.default_rng([seed,336])
    gain=d['exam_gain'][[0,2]]
    for j,k in enumerate([42,46,50,54,58]):
        p0=np.full((2,512,3,2),k/100)
        p0[...,1]+=gain[:,:,None]
        eq(rng.binomial(np.array([256,1536,1536])[:,None],p0),a['test_counts'][j])
    x=(a['test_counts']/np.array([256,1536,1536])[:,None]).reshape(5,2,512,6)
    results={}
    for i,method in enumerate(m['methods']):
        if method=='relative': b=(x[...,3]+x[...,5]-x[...,2]-x[...,4])>.04
        elif method=='before': b=predict(d,'new',x)
        else: b=predict(a,method,x)
        eq(b,a['test_score'][i]>=.5)
        score=(~b[:,0]).mean(1)*.5+b[:,1].mean(1)*.5
        for level,s in zip(m['levels'],score):
            close(s,float(r[f'{method}_{level}_balanced']))
        results[method]=score[[1,3]].mean()
        close(results[method],float(r[method+'_transfer']))
    passed=(results['varied']>=.85 and float(r['varied_50_balanced'])>=.85 and
            results['varied']-max(results['constant'],results['shuffled'])>=.2)
    eq(int(passed),int(r['pass']))
    print(seed,int(passed),'OK')

if __name__=='__main__':
    rows=table('adapt_systems.csv')
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    for r in rows: audit(r)
