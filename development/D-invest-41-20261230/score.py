"""Prespecified D41 comparisons and all native curves."""
from trials import *
import json
def diagnostic():
    d=read('probes');bits=d['bits'];loss=(bits==0).sum(1)
    pairs=[(i,j) for i in np.flatnonzero(loss==1) for j in np.flatnonzero(loss==2)
           if (bits[i]!=bits[j]).sum()==1 and bits[i,5]==bits[j,5]]
    assert len(pairs)==25
    out=[];curve=[];table={}
    for a,s in itertools.product(ARMS,SEEDS):
        logits=d[a+str(s)]
        act=logits.argmax(-1)
        follow=act==(np.arange(2) if a=='Slot' else 0)
        pf=probs(logits)[...,0]
        if a=='Slot':pf[:,:,:,1]=probs(logits)[:,:,:,1,1]
        for inv in [0,1]:
            x=follow[inv];p=pf[inv]
            matched=np.stack([(x[:,i]==(not inv))&(x[:,j]==bool(inv)) for i,j in pairs])
            r=dict(arm=a,seed=s,forced_invert=inv,one=(x[:,loss==1]==(not inv)).mean(),
                   two=(x[:,loss==2]==bool(inv)).mean(),matched=matched.mean())
            if not inv:table[a,s]=r
            out.append(r)
            for k in range(7):
                for last in (-1,0,1):
                    mask=(loss==k)&((bits[:,-1]==last) if last!=-1 else True)
                    if not mask.any():continue
                    odds=3*((19/11)**(6-k)*(1/9)**k)**(1-2*inv)
                    curve.append(dict(arm=a,seed=s,invert=inv,losses=k,last=last,n=mask.sum()*128,
                                      follow=x[:,mask].mean(),p_follow=p[:,mask].mean(),posterior_H=odds/(1+odds)))
    write('probes',out);write('evidence',curve)
    return table
def native():
    curves=[];data={};blocks=[]
    for b in BLOCKS:
        z=read(f'base{b}');env=cases(z)
        def record(a,s,mode,n,code,prob):
            live,other,source=env[n]
            slot=code%2;chosen=code%8//2
            assert np.array_equal(chosen,np.where(slot,other,z['x']))
            assert np.array_equal(code<8,(chosen==source)|(z['coin']==1))
            same=slot==z['p']
            right=np.where(reliability(n)<.5,~same,same)
            labels=['address','source','success','follow','rule','p_follow']
            matrix=np.stack([slot==live,chosen==source,code<8,same,right,prob],axis=-1).mean(1)
            pre=dict(arm=a,seed=s,block=b,mode=mode,scenario=n)
            for t,y in enumerate(matrix):
                curves.append(dict(**pre,step=t,**dict(zip(labels,y))))
            r=dict(**pre,first=same[0].mean(),**dict(zip(labels,matrix[8:].mean(0))))
            data[a,s,b,mode,n]=r;blocks.append(r)
        for ref in REFS:
            for i,n in enumerate(SCEN):
                code=z[ref][:,i]
                record(ref,0,'own',n,code,code%2==z['p'])
        for a in ARMS:
            d=read(f'paths{a}{b}')
            for s in SEEDS:
                codes=d['code'+str(s)]
                probs0=d['values'+str(s)][d['idx'+str(s)]]
                for i,n in enumerate(list(SCEN)+['H','L']*2):
                    mode='own' if i<9 else MODES[(i-9)//2]
                    record(a,s,mode,n,codes[:,i],probs0[:,i])
    write('blocks',blocks)
    for k in (*ARMS,'references'):write('curves_'+k,[r for r in curves if (r['arm']==k if k in ARMS else r['arm'] in REFS)])
    summary=[]
    for a in (*ARMS,*REFS):
        for mode in (('own',*MODES) if a in ARMS else ('own',)):
            for n in (SCEN if mode=='own' else ('H','L')):
                values=[data[a,s,b,mode,n] for s in (SEEDS if a in ARMS else [0]) for b in BLOCKS]
                summary.append(dict(arm=a,mode=mode,scenario=n,**{v:np.mean([r[v] for r in values]) for v in ['first','address','source','success','follow','rule','p_follow']}))
    write('summary',summary)
    return data
def decide(data,diag):
    result={};criteria=[]
    for a in ARMS:
        def get(n,arm=a,mode='own',field='address'):
            return np.array([[data[arm,s,b,mode,n][field] for b in BLOCKS] for s in (SEEDS if arm in ARMS else [0])])
        def bal(arm=a,mode='own'):
            return (get('H',arm,mode)+get('L',arm,mode))/2
        core=[('initial',get('H',field='first'),.70),('H',get('H'),.75),('L',get('L'),.75),
              ('L_gain',get('L')-get('L','follow'),.50),('H_diff',get('H')-get('H','follow'),-.10)]
        for m in MODES:core.append((m+'_drop',bal()-bal(a,m),.20))
        strong=[(nm,np.array([diag[a,s][nm] for s in SEEDS]),th) for nm,th in [('one',.75),('two',.75),('matched',.60)]]
        strong.append(('switch_gain',bal()-bal('switch'),.03))
        passed=np.ones(5,bool);total=True;v={}
        for group,tests in [('recovery',core),('accumulation',strong)]:
            for label,x,limit in tests:
                scores=x if x.ndim==1 else x.mean(1)
                blocks='' if x.ndim==1 else int((x.mean(0)>limit).sum())
                ok=bool(scores.mean()>limit and (blocks=='' or blocks>=10))
                passed&=scores>limit;total &= ok
                criteria.append(dict(arm=a,group=group,test=label,threshold=limit,mean=scores.mean(),blocks=blocks,
                                     count=(scores>limit).sum(),mean_blocks=ok,**dict(zip(map(str,SEEDS),scores))))
            v[group]={'satisfied':bool(total and passed.sum()>=4),'intersection':np.array(SEEDS)[passed].tolist()}
        result[a]=v
    write('criteria',criteria)
    text=json.dumps(result,indent=2)
    with open('results/decision.json','x') as f:f.write(text+'\n')
    print(text)
if __name__=='__main__':
    check();decide(native(),diagnostic())
