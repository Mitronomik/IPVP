"""Saved-run analysis. Exact monetary comparisons, counterfactuals never enter selection."""
from search import *
from values17 import objective, events, ratio, UNIT, Q, ALL
from itertools import product
from statistics import median
import gzip,json
from functools import lru_cache
NAMES=('first','closed','one','r','b','lo','hi')
def key(x):return tuple(map(int,x))
def enc(x):return ' '.join(map(str,x))
@lru_cache(None)
def rule(x):
    first,closed,one,r,b,lo,hi=x
    def gap(i,j):
        v=first if i==9 else one if j==9 else hi if r*i+(4-r)*j>=b else lo
        return 129 if v==34 else v
    return (tuple(gap(i,j) for i in range(10) for j in range(10)),(129 if closed==34 else closed,)*100)
def signature(g):
    op,cl=g
    return (cl[99],op[99])+(() if op[99]==129 else (op[9],)+
           (() if op[9]==129 else tuple(op[10*i+j] for i in range(9) for j in range(9))))
def restore(x,k,y):
    return x[:k]+(y[k],)+x[k+1:]
def dominates(v,w):return v[0]>w[0] and v[1]>w[1]
def cols(prefix,v):
    return {prefix+'_J':float(v[0]),prefix+'_open':float(v[1])}
def cross(z,s,values,seen,record,rows,changes,squares):
    g=z['genes'];rank=z['rank'];parent=z['parent'];root=key(g[4,rank[4,0]])
    def origin(t,i,k):
        while t>=5:
            j=parent[t,i]
            assert 0<=j<64
            if g[t,i,k]!=g[t-1,j,k]:
                assert z['place'][t,i]==k
                return t,i,j
            t,i=t-1,j
        raise AssertionError('not derived')
    for t in range(15):
        for i in range(64):
            x=key(g[t,i]);v=values(x);sig=signature(rule(x))
            if t>=5 and i>=48:
                ids=[int(parent[t,i]),int(z['other'][t,i])]
                ps=[key(g[t-1,j]) for j in ids]
                pv=list(map(values,ps));mask=z['mask'][t,i]
                simple=v[0]>max(Q(0),pv[0][0],pv[1][0])
                strong=simple and all(dominates(v,w) for w in [*pv,values(root)])
                good=[[],[]]
                for k,bit in enumerate(mask):
                    u=0 if bit else 1
                    if x[k] in (root[k],ps[1-u][k]):continue
                    n,r,j=origin(t-1,ids[u],k)
                    pre=key(g[n-1,j]);post=key(g[n,r])
                    donor=restore(ps[u],k,root);back=restore(x,k,root);swap=restore(x,k,ps[1-u])
                    a,b,c,d,e=map(values,(pre,post,donor,back,swap))
                    flags=[dominates(b,a),dominates(pv[u],c),dominates(v,d),dominates(v,e)]
                    if all(flags):good[u].append(k)
                    changes.append(dict(seed=s,gen=t+1,row=i,side=u,locus=NAMES[k],origin_gen=n+1,source_row=r,
                          before_row=j,pre=enc(pre),post=enc(post),parent_reset=enc(donor),child_reset=enc(back),
                          child_swap=enc(swap),**cols('pre',a),**cols('post',b),**cols('parent_reset',c),
                          **cols('child_reset',d),**cols('child_swap',e),at_origin=flags[0],in_parent=flags[1],
                          in_child=flags[2],vs_other=flags[3],useful=all(flags)))
                witness=bool(strong and good[0] and good[1])
                champ=i==rank[t,0]
                final=bool(champ and int(z['selected'])==t+1)
                rows.append(dict(seed=s,gen=t+1,row=i,left=ids[0],right=ids[1],
                    mask=''.join('L' if bit else 'R' for bit in mask),ancestor=enc(root),P=enc(ps[0]),Q=enc(ps[1]),child=enc(x),
                    **cols('ancestor',values(root)),**cols('P',pv[0]),**cols('Q',pv[1]),**cols('child',v),
                    gain_best=float(v[0]-max(w[0] for w in pv)),prior_record=float(record),record=v[0]>record,
                    novel=sig not in seen,simple=simple,strong=strong,left_useful=' '.join(NAMES[k] for k in good[0]),
                    right_useful=' '.join(NAMES[k] for k in good[1]),witness=witness,champion=champ,final=final))
                if witness:
                    for k,l in product(*good):
                        w01=restore(x,k,root);w10=restore(x,l,root);w00=restore(w01,l,root)
                        d01,d10,d00=map(values,(w01,w10,w00))
                        interaction=[v[h]-d10[h]-d01[h]+d00[h] for h in (0,1)]
                        squares.append(dict(seed=s,gen=t+1,row=i,left=NAMES[k],right=NAMES[l],
                          g11=enc(x),g10=enc(w10),g01=enc(w01),g00=enc(w00),
                          **cols('both',v),**cols('left_only',d10),**cols('right_only',d01),
                          **cols('neither',d00),**cols('interaction',interaction),positive_J=interaction[0]>0))
            seen.add(sig)
        current=max(values(key(y))[0] for y in g[t])
        record=max(current,record) if record is not None else current
def main():
    crosses=[];edits=[];squares=[];finals=[];dates=[];gens=[];wflow=[];pairs=[];stats={}
    for s in SEEDS:
        cache={};measured=set();dateproof={}
        def val(x):
            if x not in cache:cache[x]=objective(np.array(rule(x)))
            return cache[x]
        for a in METHODS:
            name=a+str(s);z=read(name)
            for t,block in enumerate(z['genes']):
                vs=[]
                for x,obs in zip(block,z['gaps'][t],strict=True):
                    x=key(x);measured.add(x)
                    assert np.array_equal(obs,rule(x))
                    vs.append(val(x))
                ix=int(z['rank'][t,0])
                gens.append(dict(key=name,gen=t+1,winner=ix,**cols('winner',vs[ix]),
                           sample=z['reward'][t,ix].sum()/3200,validation=z['cup_reward'][t+1].sum()/12800,
                           positive=sum(v[0]>0 for v in vs),max_J=float(max(v[0] for v in vs)),
                           avg_J=float(sum(v[0] for v in vs)/64)))
            sel=int(z['selected']);i=int(z['rank'][sel-1,0]) if sel else -1
            g=z['cup_gaps'][sel];v=objective(g);stats[a,s]=v[0]
            if sel:assert v==val(key(z['genes'][sel-1,i]))
            else:assert v==(0,0,0)
            finals.append(dict(key=name,gen=sel,row=i,**cols('final',v),closed=float(v[2]),
                   validation=z['cup_reward'][sel].sum()/12800,positive=v[0]>0,
                   hybrid=a=='X' and sel>=6 and i>=48,genes=enc(z['genes'][sel-1,i]) if sel else 'stop'))
            pay=[];dateproof[a]={}
            for tau in [128,*ALL]:
                m,w=events(g[0].tolist(),tau)
                h=int(g[1,99]);closed=Q(sum(3 if j>=tau else -1 for j in range(h-1,H,h)),10)
                op=Q(w,10*UNIT)
                pay.append((op,closed));dateproof[a][tau]=[ratio(op),ratio(closed)]
                dates.append(dict(key=name,tau=tau,open=float(op),sealed=float(closed),before=sum(m[:tau])/UNIT,after=sum(m[tau:])/UNIT))
            assert tuple((324*c[0]+sum(c[1:]))/405 for c in zip(*pay))==v[1:]
        cross(z,s,val,set(),None,crosses,edits,squares)
        cf=sorted(set(cache)-measured)
        for start in range(0,len(cf),64):
            chunk=np.array(cf[start:start+64])
            logits=lut(np.stack([compile_net(x) for x in chunk]))
            check(logits,chunk)
        now=[r for r in crosses if r['seed']==s]
        good=[r for r in now if r['witness']]
        assert len(now)==160 and not any(r['simple'] for r in now[:16])
        wflow.append(dict(seed=s,all_crosses=len(now),simple=sum(r['simple'] for r in now),strong=sum(r['strong'] for r in now),
                     witness=len(good),new_witness=sum(r['novel'] for r in good),record=sum(r['record'] for r in good),
                     champion=sum(r['champion'] for r in good),final=sum(r['final'] for r in good)))
        with gzip.open(f'raw/values{s}.json.gz','xt') as f:
            json.dump(dict(genotypes={enc(x):[ratio(y) for y in v] for x,v in cache.items()},
                counterfactual_only=list(map(enc,cf)),dates=dateproof),f)
        print(s,len(cache),len(cf),'unique genotypes and diagnostic-only subset',flush=True)
    criteria=[]
    for a,b in ['XM','XS','MS']:
        ds=[]
        for s in SEEDS:
            v=stats[a,s];w=stats[b,s];d=v-w;ds.append(d)
            pairs.append(dict(pair=a+b,seed=s,first=float(v),second=float(w),delta=float(d),win=d>0,tie=d==0))
        n=sum(d>0 for d in ds);ties=ds.count(0)
        criteria.append(dict(pair=a+b,wins=n,ties=ties,losses=12-n-ties,mean=float(sum(ds)/12),median=float(median(ds)),
                             meets=n>=10 and sum(ds)>0 and sum(stats[a,s] for s in SEEDS)>0))
    assert len(crosses)==1920
    for name,r in [('crosses',crosses),('edits',edits),('squares',squares),('flow',wflow),('generations',gens),
                   ('finals',finals),('dates',dates),('paired',pairs),('criteria',criteria)]:
        if r:write(name,r)
        else:open('results/'+name+'.csv','x').close()
    print('Witnesses',sum(v['witness'] for v in wflow),'in',sum(v['witness']>0 for v in wflow),'seeds',criteria)
if __name__=='__main__':main()
