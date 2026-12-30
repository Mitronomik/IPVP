"""No optimisation or sampling. Apply the registered comparisons."""
from trials import *
MAIN=['G','B','Stay','Return']
def diag():
    grid0=read('grid');out=[];profiles=[]
    for a,m,s in networks():
        d=read('probe'+key(a,m,s))
        for sub,subset in [('other',~grid0['seen']),('abcabc',grid0['seen'])]:
            def split(x):return x.reshape(90,8,3,3,*x.shape[1:])[subset]
            k,q=[split(grid0[v]) for v in ('k','q')]
            pr={n:probs(split(z[grid0['index']])) for n,z in d.items()}
            hit={n:p.argmax(-1)==(q if n.startswith(('B','Stay','errB')) else k) for n,p in pr.items()}
            hit['Joint']=np.logical_and.reduce([hit[n] for n in MAIN])
            for i in ('1','5'):hit['pair'+i]=hit['Return'+i]&hit['Stay'+i]
            hit['pair3']=hit['Return']&hit['Stay']
            for i in ('1','2'):hit['errPair'+i]=hit['errB'+i]&hit['errReturn'+i]
            prefix=dict(arm=a,mode=m,seed=s,order=sub)
            row={**prefix,'triplets':k.size//3}
            for n,h in hit.items():
                row[n]=h.all(-1).mean()
                row['single_'+n]=h.mean()
                row['conflict_'+n]=h[q!=k].mean()
            for n in ('B','Stay'):
                p=pr[n]
                tv=.5*abs(p[...,None,:,:]-p[...,:,None,:]).sum(-1).max((-1,-2))
                row['tv_'+n]=tv.mean();row['maxTV_'+n]=tv.max()
                for j,idx in enumerate(np.flatnonzero(subset)):
                    profiles.append(dict(**prefix,orderID=idx,branch=n,tv=tv[j].mean(),hit=hit[n][j].all(-1).mean(),joint=hit['Joint'][j].all(-1).mean()))
            row['drop']=row['single_Return']-row['single_reset']
            out.append(row)
    write('diagnostic',[{k:r.get(k,'') for k in out[-1]} for r in out]);write('orders',profiles)
    return {(r['arm'],r['mode'],r['seed']):r for r in out if r['order']=='other'}
def native():
    curves=[];out=[];nat={}
    for b in BLOCKS:
        d=read('native'+str(b));live=d['live'].reshape(12,6,7,64)
        for a,m,s in [*networks(),*[(r,'ref',0) for r in REFS]]:
            v=d[a if s==0 else key(a,m,s)]
            h=(v%4==live);u=v<4
            pre=dict(arm=a,mode=m,seed=s,block=b)
            r=dict(**pre,AAA=h[9:,:,0].mean(),ABB=h[10:,:,1:4].mean(),ABA=h[9,:,4:].mean(),
                   ABBchange=h[10:,:,2:4].mean(),ABAchange=h[9,:,5:].mean(),ABAend=h[9:,:,4:].mean())
            out.append(r);nat[a,m,s,b]=r
            for t,branch in itertools.product(range(12),range(7)):
                curves.append(dict(**pre,t=t,route=['AAA','ABB0','ABB1','ABB2','ABA0','ABA1','ABA2'][branch],
                                   direct=h[t,:,branch].mean(),correct=u[t,:,branch].mean()))
    write('natural',out);write('curves',curves)
    return nat
def verdict(d,n):
    import json
    summary=[];checks=[];v={};seeds=[]
    for a,m in itertools.product(ARMS,CONDITIONS):
        passed=np.ones(5,bool);allgood=True
        def byseed(key0):return np.array([d[a,m,s][key0] for s in SEEDS])
        def natural(metric,mode=m):return np.array([[n[a,mode,s,b][metric] for b in BLOCKS] for s in SEEDS])
        def gate(name,x,limit):
            nonlocal passed,allgood
            val=x if x.ndim==1 else x.mean(1)
            ok=val>limit
            bcount='' if x.ndim==1 else int((x.mean(0)>limit).sum())
            enough=bool(ok.sum()>=4 and val.mean()>limit and (bcount=='' or bcount>=10))
            checks.append(dict(arm=a,mode=m,test=name,threshold=limit,mean=val.mean(),nseeds=ok.sum(),nblocks=bcount,passed=enough,**dict(zip(map(str,SEEDS),val))))
            passed&=ok;allgood &= enough
        for metric in MAIN+['Joint']:gate(metric,byseed(metric),.5 if metric=='Joint' else 2/3)
        if a=='S':gate('drop',byseed('drop'),.20)
        for metric in ('AAA','ABB','ABA'):
            x=natural(metric);gate(metric,x,.60);gate(metric+'-Free',x-natural(metric,'Free'),-.05)
        wipe=np.array([n['bayesWipe','ref',0,b]['ABA'] for b in BLOCKS])
        gate('ABA-wipe',natural('ABA')-wipe,.15)
        result=dict(complete=bool(allgood and passed.sum()>=4),intersection=np.array(SEEDS)[passed].tolist())
        if m=='Conflict':
            gain=np.array([[d[a,m,s]['Joint']-d[a,c,s]['Joint'] for s in SEEDS] for c in ('Free','Order')])
            result.update(gain_vs_free_order=gain.tolist(),benefit=bool((gain.mean(1)>.10).all() and (gain>.10).all(0).sum()>=4))
        v[a+'-'+m]=result
        for j,s in enumerate(SEEDS):
            seeds.append(dict(arm=a,mode=m,seed=s,all_individual=passed[j]))
        met=MAIN+['Joint','single_Return','single_reset','drop','tv_B','tv_Stay','pair1','pair3','pair5','errPair1','errPair2']
        if a=='MS':met+=['single_erase','single_late','erase','late']
        summary.append(dict(arm=a,mode=m,**{z:byseed(z).mean() for z in met},
                            **{z:natural(z).mean() for z in ('AAA','ABB','ABA','ABBchange','ABAchange','ABAend')}))
    for name in REFS:
        summary.append(dict(arm=name,mode='ref',**{z:np.mean([n[name,'ref',0,b][z] for b in BLOCKS]) for z in ('AAA','ABB','ABA','ABBchange','ABAchange','ABAend')}))
    write('summary',[{k:r.get(k,'') for k in summary[-6]} for r in summary])
    write('criteria',checks);write('intersection',seeds)
    text=json.dumps(v,indent=2)
    with open('results/decision.json','x') as f:f.write(text+'\n')
    print(text)
if __name__=='__main__':
    check();verdict(diag(),native())
