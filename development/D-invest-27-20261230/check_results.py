"""Reconstruct scores and discoveries from masks, tape indices and allocated actions."""
from play import *
def verify():
    bykey={(int(r['block']),int(r['seed']),int(r['contract']),int(r['side']),int(r['rep']),int(r['T']),r['method']):r for r in rows('episodes')}
    sweeps=rows('sweep_profiles');nr=0
    for b in BLOCK:
        raw=read(f'play{b}');swept=read(f'sweep{b}')
        choices=np.unpackbits(swept['pick'],axis=-1).astype(bool)
        o=read(f'out{b}')['potential']
        for i,s in enumerate(SEEDS):
            r0=read(f'lock{b}')['prior'][i]
            for u in range(12):
                c=u//6;side=u%6//3;rep=u%3
                p=r0[c,side::2]
                y=o[i,c,side::2,4*rep:4*rep+4].T
                good=o[i,c,side::2,-4:].sum(1)>0
                for T in (2,4):
                    for name in METHODS:
                        d=bykey[b,s,[41,14][c],side,rep,T,name]
                        h=raw[f'{s}_{T}_{name}_pick'][u]
                        assert abs(float(d['net'])-sum(y[t,j] for t,j in zip(*np.where(h)))/(8*T))<1e-14
                        for prefix,unseen in [('',~h[0]),('strict_',~h[0]&(p<=0))]:
                            assert int(d[prefix+'opportunities'])==(good&unseen).sum()
                            assert int(d[prefix+'found'])==(good&unseen&h.any(0)).sum()
                sel=choices[54*i:54*i+54,u]
                assert (sel.sum(-1)==8).all()
                actual=np.broadcast_to(y,sel.shape)[sel].reshape(54,4,8)
                assert np.array_equal(actual,swept['paid'][54*i:54*i+54,u])
                for t in (1,2):
                    assert np.array_equal((sel[:,t]&~sel[:,:t].any(1)).sum(1),np.tile(np.arange(9),6))
        for d,pay in zip(sweeps[nr:nr+270],swept['paid']):
            assert int(d['block'])==b and abs(float(d['net'])-pay.mean())<1e-14
        nr+=270
    assert len(sweeps)==nr==3240 and len(bykey)==15840
    table=rows('summary')
    for row in table:
        group0=[d for d in bykey.values() if d['method']==row['method'] and d['T']==row['T']]
        assert len(group0)==720
        for key in ('net','early','found','strict_found','opportunities','strict_opportunities','revisited'):
            assert abs(float(row[key])-sum(float(v[key]) for v in group0)/720)<1e-12
    print('OK 15,840 primary episodes, 22 summary rows, 38,880 exploratory episodes. Counts, quotas and receipts matched.')
if __name__=='__main__':verify()
