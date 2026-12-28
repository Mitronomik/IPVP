"""Reconstruct B33A outcomes from seeds, class coefficients and held-out comparisons."""
from check import np,root,sha,read,eq,close,predict,table

def unit(v):
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.where(n>1.e-14,v/np.maximum(n,1.e-14),np.eye(7)[0])

def audit(r):
    seed=int(r['seed'])
    p=root/'artifacts'/f'trust_{seed}.zip'
    _,d=read(p)
    m,a=read(root/'artifacts'/f'weak_{seed}.zip')
    assert sha(p)==m['sha256']
    _,gate=read(root.parent/'B-20261228-32/artifacts'/('design_'+r['parent']+'.zip'),'gate_')
    eq(predict({'g_'+k:v for k,v in gate.items()},'g',a['evidence']),a['request']>=.5)
    eq(a['initial'].mean(1),a['evidence'][:,0])
    eq(a['side'].sum(1),256)
    eq(a['repeats'].sum(2),1536)
    for j in range(40):
        key=m['modes'][j//8]
        s=.048 if key.startswith('weak') else .4
        rng=np.random.default_rng([seed,j%8,333])
        coin=rng.random(9216)
        other=rng.random(6144)
        w=a['w'][j]
        close(w[0],0.)
        close(w@w,float(key!='X'))
        eq(coin[:1536]<.5,a['initial'][j])
        h=a['h'][j]
        if a['request'][j]>=.5:
            eq(a['probe'][j],a['route'][j,-1])
            eq(coin[4608:6144]<.5+s*h[4608:6144]*(a['probe'][j]@w),a['probe_bit'][j])
        cmds=unit(a['table'][j,:,1:])
        g=a['groups'][j]
        side=a['side'][j]
        eq(coin[7680:8192]<.5+s*h[7680:8192]*(cmds[g[1536:2048]]@w)*side,a['first'][j])
        repeat=a['repeats'][j].ravel()
        eq(other<.5+s*a['extra_h'][j]*(cmds[a['extra_groups'][j]]@w)*repeat,a['more'][j].ravel())
        rates=np.array([[bits[arms==k].mean() for k in (0,1)] for bits,arms in
               zip([a['first'][j],*a['more'][j]],[side,*a['repeats'][j]])])
        eq(rates,a['observations'][j])
        prob=.5+s*h[8192:]*(cmds[g[2048:]]@w)
        close(prob.mean(),a['forced'][j])
        for name,x in [('old',rates[0]),('new',rates.ravel())]:
            b=predict(d,name,x)
            eq(b,a[name][j]>=.5)
            eq(coin[8192:]<(prob if b else .5),a[name+'_bit'][j])
    for j,k in enumerate(m['modes']):
        ix=slice(j*8,(j+1)*8)
        gain=a['forced'][ix]-.5
        close(float(r[k+'_useful']),(gain>.02).mean())
        close(float(r[k+'_forced']),.5+gain.mean())
        for method in ('old','new'):
            b=a[method][ix]>=.5
            close(float(r[k+'_'+method]),b.mean())
            close(float(r[k+'_'+method+'_expected']),.5+(b*gain).mean())
    print(seed,40,'OK')

if __name__=='__main__':
    rows=table('weak_systems.csv')
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    for r in rows: audit(r)
