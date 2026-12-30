"""Frozen D39 endpoints. No fit or model inference."""
from trials import *
import json
def table(label,data):
    fields=list(dict.fromkeys(k for row in data for k in row))
    write(label,[{k:r.get(k,'') for k in fields} for r in data])
def diagnostics():
    grid0=read('grid');k,q=grid0['k'],grid0['q'];conf=k!=q
    out=[];ctrl=[];rates=[]
    for a,s in networks():
        raw=read('probe'+name(a,s));weights=read('fit'+name(a,s))['path']
        for lex in LEX:
            base=dict(arm=a,seed=s,lex=lex);row=base.copy()
            z={n[len(lex):]:v for n,v in raw.items() if n.startswith(lex)}
            def choose(mode,n):return z[mode+n].argmax(1)
            def hits(mode,which):
                return np.stack([choose(mode,n)==(q if n.startswith(('B','Stay')) else k) for n in which])
            h=hits('own',MAIN);t=hits('own',STRONG)
            row.update({nm:hit[conf].mean() for nm,hit in zip(MAIN+STRONG,np.vstack([h,t]))})
            joint=h.all(0);strong=t.all(0)
            row.update(Joint=joint[conf].mean(),Strong=strong[conf].mean(),JointMatch=joint[~conf].mean(),
                       StrongMatch=strong[~conf].mean(),triples=joint.reshape(96,3,3).all(1).mean(),
                       returnAll=h[3].mean(),oldInB=(choose('own','B')[conf]==k[conf]).mean())
            for n in ('B','Stay'):
                p=probs(z['own'+n]).reshape(96,3,3,3).transpose(0,2,1,3)
                tv=.5*abs(p[...,None,:,:]-p[...,:,None,:]).sum(-1).max((-1,-2))
                row['tv'+n]=tv.mean();row['maxTV'+n]=tv.max()
            if a in LEARN:
                for mode in MODES:
                    ok=hits(mode,MAIN)
                    r=ok.all(0)[conf].mean()
                    same=np.stack([choose(mode,n)==choose('own',n) for n in MAIN])
                    ctrl.append(dict(**base,mode=mode,Joint=r,same=same.mean(),**{nm:h0[conf].mean() for nm,h0 in zip(MAIN,ok)}))
                    if mode!='own':row[mode]=r
                    if mode=='swap':row['consistent']=int(same.all())
                row['delete']=(choose('delete','Return')==k).mean()
                for j,v in enumerate(weights):
                    keys=tags(np.arange(48),lex)
                    W=v[-16:].reshape(4,4)
                    dot=np.einsum('nji,ik,njk->nj',keys,W,keys-keys[:,::-1])
                    alpha=1/(1+np.exp(-dot))
                    rates.append(dict(**base,step=j*20,mean=alpha.mean(),minimum=alpha.min(),maximum=alpha.max()))
                row['alpha']=alpha.mean();row['minimum']=alpha.min()
                assert np.allclose(z['weightownB'].mean(),alpha.mean(),atol=1e-14,rtol=0)
            out.append(row)
    table('diagnostic',out);table('interventions',ctrl);table('reading',rates)
    return {(r['arm'],r['lex'],r['seed']):r for r in out}
def natural():
    out=[];curves=[]
    for b in BLOCKS:
        d=read('native'+str(b));live=d['live'].reshape(12,6,7,64)
        for a,s,lex in [*((a,s,l) for a,s in networks() for l in LEX),*((r,0,'ref') for r in REFS)]:
            v=d[lex+name(a,s) if s else a]
            h=(v%4==live);u=v<4
            pre=dict(arm=a,lex=lex,seed=s,block=b)
            out.append(dict(**pre,AAA=h[9:,:,0].mean(),ABB=h[10:,:,1:4].mean(),ABA=h[9,:,4:].mean(),
                       ABBchange=h[10:,:,2:4].mean(),ABAchange=h[9,:,5:].mean(),ABAend=h[9:,:,4:].mean()))
            for t,branch in itertools.product(range(12),range(7)):
                curves.append(dict(**pre,t=t,route=['AAA','ABB0','ABB1','ABB2','ABA0','ABA1','ABA2'][branch],
                                   direct=h[t,:,branch].mean(),correct=u[t,:,branch].mean()))
    for l in (*LEX,'ref'):table('curves_'+l,[r for r in curves if r['lex']==l])
    table('natural',out)
    return {(r['arm'],r['lex'],r['seed'],r['block']):r for r in out}
def verdict(d,n):
    summary=[];checks=[];v={}
    for a in (*ARMS,*REFS):
        passed=np.ones(5,bool);allgood=True;lead=np.ones(5,bool);leadmean=True
        for lex in (LEX if a in ARMS else ('ref',)):
            pre=dict(arm=a,lex=lex)
            def byseed(metric,arm=a):return np.array([d[arm,lex,s][metric] for s in SEEDS])
            def nat(metric,arm=a):return np.array([[n[arm,lex,s,b][metric] for b in BLOCKS] for s in (SEEDS if arm in ARMS else [0])])
            row={**pre,**{z:nat(z).mean() for z in ('AAA','ABB','ABA','ABBchange','ABAchange','ABAend')}}
            if a in ARMS:
                for z in d[a,lex,11]:
                    if z not in ('arm','seed','lex'):row[z]=byseed(z).mean()
            summary.append(row)
            if a not in LEARN:continue
            def gate(test,x,limit,extra=False):
                nonlocal passed,allgood,lead,leadmean
                val=x if x.ndim==1 else x.mean(1)
                ok=val>limit
                count='' if x.ndim==1 else int((x.mean(0)>limit).sum())
                meanok=bool(val.mean()>limit and (count=='' or count>=10))
                checks.append(dict(**pre,test=test,strict_limit=limit,mean=val.mean(),nseeds=ok.sum(),nblocks=count,
                                   mean_blocks=meanok,**dict(zip(map(str,SEEDS),val))))
                if extra:lead&=ok;leadmean &= meanok
                else:passed&=ok;allgood &= meanok
            for z in ['Joint','Strong','alpha']:gate(z,byseed(z),.80)
            gate('swap_equivalence',byseed('consistent'),.5)
            allgood &= bool(byseed('consistent').all())
            for mode in ['false','mix']:gate('drop_'+mode,byseed('Joint')-byseed(mode),.30)
            gate('drop_delete',byseed('returnAll')-byseed('delete'),.20)
            for metric in ('AAA','ABB','ABA'):
                x=nat(metric);gate(metric,x,.60);gate(metric+'-Key',x-nat(metric,'Key'),-.05)
            if a.endswith('Cut'):
                base=a[:-3]
                gate('paired_Joint',byseed('Joint')-byseed('Joint',base),.20,True)
                gate('paired_ABBchange',nat('ABBchange')-nat('ABBchange',base),.20,True)
        if a in LEARN:
            v[a]=dict(both_lexicons_pass=bool(allgood and passed.sum()>=4),intersection=np.array(SEEDS)[passed].tolist())
            if a.endswith('Cut'):v[a].update(advantage=bool(allgood and leadmean and (lead&passed).sum()>=4),
                         intersection_with_advantage=np.array(SEEDS)[lead&passed].tolist())
    paired=[]
    for base,lex,s in itertools.product(('Free','Read'),LEX,SEEDS):
        cut=base+'Cut'
        r=dict(mode=base,lex=lex,seed=s)
        for label in ('Joint','Strong','alpha','G','B','Stay','Return','oldInB','tvB','tvStay'):
            r[label]=d[cut,lex,s][label]-d[base,lex,s][label]
        for label in ('AAA','ABB','ABA','ABBchange','ABAchange','ABAend'):
            r[label]=np.mean([n[cut,lex,s,b][label]-n[base,lex,s,b][label] for b in BLOCKS])
        paired.append(r)
    table('paired',paired);table('summary',summary);table('criteria',checks)
    text=json.dumps(v,indent=2)
    with open('results/decision.json','x') as f:f.write(text+'\n')
    print(text)
if __name__=='__main__':
    check();verdict(diagnostics(),natural())
