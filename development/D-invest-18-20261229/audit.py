"""Recompute assignments, payoffs, selection and policy values from archives."""
from search import *
import json,gzip
from fractions import Fraction as Q
def check_round(k,acts,pay,rank):
    bits=np.unpackbits(acts,axis=-1).reshape(len(acts),2,len(k),H)
    reward=(bits*(5*k.astype(np.int16)-22)).sum(-1)
    assert np.array_equal(reward.reshape(len(acts),-1),pay)
    order=sorted(range(len(acts)),key=lambda i:(-int(pay[i].sum()),i))
    assert np.array_equal(order,rank)
    return bits.sum((2,3))
def check_learning():
    for s in SEEDS:
        w=read('world'+str(s))
        u={a:read(a+str(s)) for a in METHODS}
        for v in [w['tau'],w['vt'][None]]:
            cut=v.shape[1]*4//5
            assert np.all(v[:,:cut]==128) and np.all((v[:,cut:]>=16)&(v[:,cut:]<=96))
        for a,b in ['CR','BU']:
            for k in ('params','reward','actions','gaps','rank'):assert np.array_equal(u[a][k][0],u[b][k][0])
        assert np.array_equal(u['B']['genes'][:,56:],u['U']['genes'][:,56:])
        for a,z in u.items():
            mu=np.zeros(65);sd=np.full(65,.65)
            for i,k in enumerate(w['k']):
                counts=check_round(k,z['actions'][i],z['reward'][i],z['rank'][i])
                rank=z['rank'][i].tolist()
                elite=rank[:8]
                if a=='C':
                    elite=rank[:4]
                    bins=[tuple(sum(m>b*80 for b in (0,1,4,8,16,32,64)) for m in r) for r in counts]
                    for ix in rank[4:]:
                        if len(elite)<8 and all(bins[ix]!=bins[j] for j in elite):elite.append(ix)
                    elite=(elite+[j for j in rank if j not in elite])[:8]
                assert np.array_equal(z['elite'][i],elite)
                assert np.array_equal(z['params'][i,rank[0]],z['cup_params'][i+1])
                assert np.array_equal(z['gaps'][i,rank[0]],z['cup_gaps'][i+1])
                if a in 'CR':
                    assert np.array_equal(z['before'][i],mu) and np.array_equal(z['sd'][i],sd)
                    assert np.max(abs((z['params'][i]-mu)/sd-u['R']['params'][i]/.65))<1e-12
                    if a=='C':
                        p=z['params'][i,elite]
                        mu=.4*mu+.6*p.mean(0);sd=np.maximum(.04,.4*sd+.6*p.std(0))
                elif a=='B' and i:
                    g=z['genes'][i];parents=z['genes'][i-1,z['elite'][i-1]]
                    assert np.array_equal(g[:8],parents)
                    assert ((g[8:40,None,:]!=parents).sum(-1).min(-1)<=1).all()
                    for child in g[40:56]:
                        eq=child==parents
                        assert (eq[:,None,:]|eq[None,:,:]).all(-1).any()
            check_round(w['valid'],z['cup_actions'],z['cup_reward'],z['cup_rank'])
            assert (z['cup_params'][0]==0).all() and (z['cup_actions'][0]==0).all()
            assert z['selected']==z['cup_rank'][0] and np.array_equal(z['final'],z['cup_params'][int(z['selected'])])
    print('48 independent selections verified on 12 shared sets of worlds. All ranks, payoffs, and matched starts OK.')
def evaluation():
    with gzip.open('raw/exact.json.gz','rt') as f:z=json.load(f)
    values={}
    for key,v in z.items():
        def q(r):return Q(*map(int,r))
        j=q(v['cup'][v['selected']][0])
        by=v['by_date']
        calc=lambda x:sum(q(vv) for vv in by[str(x)])/2
        assert j==(324*calc(128)+sum(calc(i) for i in range(16,97)))/405
        d=read('values'+key)['values']
        idx=slice(8,56) if key[0] in 'BU' else slice(None)
        rate=lambda l:float((d[l:l+5,idx,0]>0).mean())
        values[key]=(j,rate(1),rate(10))
    for r in rows('criteria'):
        a,b=r['pair'];wins=ties=grows=0
        for s in SEEDS:
            x,e,l=values[a+str(s)];y,f,m=values[b+str(s)]
            wins+=x>y;ties+=x==y
            n=240 if a=='B' else 320
            grows+=l>e and round(n*(l-e))>round(n*(m-f))
        assert (wins,ties,grows)==tuple(int(r[k]) for k in ('win','tie','growth'))
    d=read('episodes');scores={}
    for t in (128,28,52,84):
        k=np.column_stack([d['noise'][:,:t],d['restored'][:,t:]]).astype(int)
        pay=read('gain'+str(t))
        for key,p in read('actions'+str(t)).items():
            acts=np.unpackbits(p,axis=-1)
            y=(acts*(5*k-22)).sum(1)
            assert np.array_equal(pay[key],y)
            scores[key]=scores.get(key,0)+(12 if t==128 else 1)*int(y.sum())
    for r in rows('summary'):assert abs(float(r['weighted'])-scores[r['policy']]/(15*2048*20))<1e-11
    print('Exact tournament objectives, paired counts and evaluation returns OK.')
if __name__=='__main__':check_learning();evaluation()
