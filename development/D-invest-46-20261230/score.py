"""Prespecified D46 evaluation and descriptive profiles."""
from experiment import *
import json
def classify(op,win):
    # step 1 has prior odds 1. Each win on A contributes 19/11 and each loss on B contributes 9.
    A=op!=op[0];r=win[:11]
    sign=2*A[:-1].astype('i1')-1
    zero=np.zeros((1,op.shape[1]),'i1')
    u=np.vstack([zero,(r*sign).cumsum(0)]).astype('i1')
    v=np.vstack([zero,((r-1)*sign).cumsum(0)]).astype('i1')
    high=(u*np.log(19/11)+(v.astype(float)-1)*np.log(9))>=0
    cand=(A[1:8]&~A[2:9]&(r[1:8]==1))
    first=np.where(cand.any(0),cand.argmax(0)+3,0)
    valid=cand&high[2:9]
    j=np.where(valid.any(0),valid.argmax(0)+3,0)
    kind=np.zeros_like(j);delay=np.zeros_like(j);loss=np.zeros(len(j),bool)
    ids=np.arange(len(j))
    for k in (1,2,3):
        idx=j+k-1
        loss|=r[idx-1,ids]==0
        yes=(j>0)&(kind==0)&A[idx,ids]
        kind[yes]=np.where(loss[yes],2,1);delay[yes]=k
    return dict(u=u,v=v,weak=first,j=j,kind=kind,delay=delay)
def ratio(x,y):return x/y if y else ''
def counts(z,mass):
    j=z['j'];kind=z['kind']
    def sum_if(mask):return mass[mask].sum()
    return dict(n=mass.sum(),weak=sum_if(z['weak']>0),qualified=sum_if(j>0),
                unaided=sum_if(kind==1),prompted=sum_if(kind==2),none=sum_if((j>0)&(kind==0)),
                **{f'j{i}':sum_if(j==i) for i in range(3,10)},
                **{f'c{k}lag{l}':sum_if((kind==k)&(z['delay']==l)) for k,l in itertools.product((1,2),(1,2,3))})
def rates(c):
    return dict(**c,coverage=c['qualified']/c['n'],rate=ratio(c['unaided'],c['qualified']),
                after_loss=ratio(c['prompted'],c['qualified']),unconditional=c['unaided']/c['n'])
def natural():
    blocks=[];summary=[];curves=[];main={};exact=[]
    for b in BLOCKS:
        z=read('tape'+str(b));facts={}
        for a in ARMS:
            d=read(a+str(b))
            for s in SEEDS:
                code=d['code'+str(s)];gap=d['gx'+str(s)][d['gi'+str(s)]]
                B=code[0,0]%2
                for side in ('A','B','noise'):
                    world={'A':1-B,'B':B,'noise':np.full_like(B,2)}[side]
                    ids=np.arange(len(B));branch=code[:,world,ids]
                    op=branch%2;win=(branch//2)%2
                    meta=dict(arm=a,seed=s,world=side,block=b)
                    truth=z['noise']>=np.array([.9,.1,.5])[world]
                    ev=classify(op,win)
                    for key,x in ev.items():facts[a+str(s)+side+key]=x
                    blocks.append(dict(**meta,**counts(ev,np.ones(len(B),dtype=int))))
                    odds=ev['u']*np.log(19/11)+ev['v']*np.log(9)
                    for l in range(12):
                        curves.append(dict(**meta,step=l+1,choose_A=(op[l]!=B).mean(),
                            address=(op[l]==truth[l]).mean(),success=win[l].mean(),
                            pA=(1/(1+np.exp((1-2*B)*gap[l,world,ids]))).mean(),
                            posterior_A=(1/(1+np.exp(-odds[l]))).mean() if side!='noise' else ''))
        name='events'+str(b)
        if Path('raw/'+name+'.npz').exists():
            stored=read(name)
            assert stored.keys()==facts.keys() and all(np.array_equal(v,stored[k]) for k,v in facts.items())
        else:save(name,**facts)
    write('blocks',blocks);write('curves',curves)
    for a,s,side in itertools.product(ARMS,(*SEEDS,'all'),('A','B','noise')):
        rr=[r for r in blocks if a==r['arm'] and (s=='all' or s==r['seed']) and side==r['world']]
        res=rates({k:sum(r[k] for r in rr) for k in rr[0] if k not in ['arm','seed','world','block']})
        summary.append(dict(arm=a,seed=s,world=side,**res))
        if side=='A' and s!='all':main[a,s]=res
    write('natural',summary)
    for s in SEEDS:
        d=read('exact'+str(s));op=d['op'];win=d['win'];ev=classify(op,win)
        for side in 'AB':
            prob=np.where((op[:-1]!=op[0])==(side=='A'),.95,.55)
            mass=np.where(win,prob,1-prob).prod(0)
            assert abs(mass.sum()-1)<1e-12
            exact.append(dict(seed=s,world=side,**rates(counts(ev,mass))))
    write('exact',exact)
    return main
def mean(v,mask):return v[mask].mean() if mask.any() else ''
def probes():
    dec=[];diff=[];paths=[];joint=[];main={}
    ids=2**np.arange(6)-1+(np.arange(32)[:,None]>>np.arange(5,-1,-1))
    for a,s in itertools.product(ARMS,SEEDS):
        z=read(f'state{a}{s}');r=read(f'paths{a}{s}')
        g=r['tree'][r['index']][:,ids,:] # intervention x word x decision x paired prefix
        choice=(g<0)!=z['B']
        firstA=choice[:,:,1:].any(2)
        eligible=z['eligible'];n=eligible.size
        stats=dict(n=n,eligible=eligible.sum(),coverage=eligible.mean(),
                   fold0=(eligible&(z['group']==0)).sum(),fold1=(eligible&(z['group']==1)).sum())
        for scope,m in [('all',np.ones(n,bool)),('returned',eligible)]:
            label=dict(arm=a,seed=s,scope=scope)
            for t0,probe in itertools.product([5,7],PROBES):
                res=((z[probe+str(t0)]>=0)==(z['label']>0))
                acc=mean(res.mean(0),m)
                dec.append(dict(**label,step=t0,probe=probe,n=m.sum(),accuracy=acc,
                      accuracy_A=mean(res[0],m),accuracy_B=mean(res[1],m),
                      fold0=mean(res.mean(0),m&(z['group']==0)),fold1=mean(res.mean(0),m&(z['group']==1))))
                if probe=='hidden' and t0==7:stats['decode_'+scope]=acc
            for ix,jx in [(0,1),(0,2),(1,2)]:
                for t0 in range(7):
                    delta=z['H'][t0,ix]-z['H'][t0,jx]
                    length=np.linalg.norm(delta,axis=1)
                    diff.append(dict(**label,step=t0+1,pair=VAR[ix]+VAR[jx],n=m.sum(),
                        unequal=mean((delta!=0).any(1),m),l2=mean(length,m),
                        min_l2=length[m].min() if m.any() else '',max_l2=length[m].max() if m.any() else '',
                        abs_gap=mean(abs(z['gap'][t0,ix]-z['gap'][t0,jx]),m)))
            for ix,jx in [(0,1),(0,2),(0,3),(1,4),(0,5),(1,6),(0,7),(1,8)]:
                ch=choice[ix]!=choice[jx];has=ch.any(1)
                lead=np.where(has,ch.argmax(1)+7,0)
                ga=(2*z['B']-1)*(g[ix]-g[jx])
                for word in range(32):
                    paths.append(dict(**label,left=VAR[ix],right=VAR[jx],word=format(word,'05b'),n=m.sum(),
                        different=mean(has[word],m),first_left_A=mean((lead[word]>0)&choice[ix,word,np.maximum(lead[word]-7,0),np.arange(n)],m),
                        first_right_A=mean((lead[word]>0)&choice[jx,word,np.maximum(lead[word]-7,0),np.arange(n)],m),
                        **{f'first{j}':mean(lead[word]==j,m) for j in range(7,13)},
                        **{f'gapA{j}':mean(ga[word,j-7],m) for j in range(7,13)}))
            alone=firstA[0,-1]&~firstA[1,-1]&~firstA[2,-1]
            joint.append(dict(**label,n=m.sum(),select_n=(m&alone).sum(),selective=mean(alone,m),
                **{f'plus_{name}':mean(firstA[i,-1],m) for i,name in enumerate(VAR)},
                **{f'changed_{VAR[i]}_{VAR[j]}':mean((choice[i]!=choice[j]).any((0,1)),m)
                   for i,j in [(0,1),(0,2),(0,3),(1,4),(0,5),(1,6)]},
                **{f'words_{VAR[i]}_{VAR[j]}':mean((choice[i]!=choice[j]).any(1).mean(0),m)
                   for i,j in [(0,1),(0,2),(0,3),(1,4)]},
                switch_ever=31/32 if m.any() else '',constant_ever=0 if m.any() else ''))
            if scope=='returned':stats['selective']=mean(alone,m)
        main[a,s]=stats
    write('decoder',dec);write('distances',diff);write('effects',paths);write('joint',joint)
    return main
def decide(x,y):
    table=[];decision={}
    for a in ARMS:
        passed=[]
        for s in SEEDS:
            z=x[a,s];p=y[a,s]
            ok1=z['qualified']>=50 and z['rate']>.25
            cover=p['coverage']>=.25 and min(p['fold0'],p['fold1'])>0
            ok2=cover and min(p['decode_all'],p['decode_returned'])>.75
            ok3=cover and p['selective']>.5
            table.append(dict(arm=a,seed=s,qualified=z['qualified'],unaided=z['unaided'],natural=z['rate'],
                              **p,I=bool(ok1),II=bool(ok2),III=bool(ok3),all_three=bool(ok1 and ok2 and ok3)))
            if ok1 and ok2 and ok3:passed.append(s)
        decision[a]=dict(passed=passed,strong=len(passed)>=4)
    write('criteria',table)
    with open('results/decision.json','x') as out:json.dump(decision,out,indent=2)
    print(decision)
if __name__=='__main__':
    check();decide(natural(),probes())
