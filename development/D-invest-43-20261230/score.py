"""Count all eligible histories before measuring their paired continuations."""
from trials import *
import json
def collect():
    profiles=[];forks=[];curves=[];lookup={}
    for b in BLOCKS:
        z=read(f'base{b}');p,live=worlds(z)
        def record(m,a,s,code,pr):
            meta=dict(mode=m,arm=a,seed=s,block=b)
            act=code%2;f=act==p;hit=act==live;win=code<8
            eq=np.testing.assert_array_equal
            eq(code%8//2,np.where(act,z['y'][:,None,:],z['x'][:,None,:]))
            eq(win,hit|(z['coin'][:,None,:]==1))
            matrix=np.stack([hit,f,win,pr],-1).mean(2)
            stat={}
            for i,n in enumerate(NAMES):
                for t in range(12):
                    curves.append(dict(**meta,case=n,step=t,address=matrix[t,i,0],follow=matrix[t,i,1],
                                       success=matrix[t,i,2],p_follow=matrix[t,i,3]))
                triplet=''
                if n in ['HLH','LHL']:
                    triplet=(f[[3,7,11],i]==(R[[3,7,11],i,None]>.5)).all(0).mean()
                profiles.append(dict(**meta,case=n,address=hit[10:,i].mean(),follow=f[10:,i].mean(),
                                     success=win[10:,i].mean(),all_steps=hit[:,i].mean(),triplet=triplet))
                stat[n]=hit[10:,i].mean()
            for j,(d,k) in enumerate(SINGLE):
                i=3+j;i0=NAMES.index(d[0])
                # Privileged policies know the new mode, outside the common-prefix comparison.
                if a in ('type','oracle'):continue
                eq(f[:k+1,i],f[:k+1,i0])
                target=d=='LH'
                risk=f[k,i]!=target
                new=f[-1,i]==target;old=f[-1,i0]==target
                anyfalse=(f[k+1:,i0]==target).any(0)
                c=np.array([len(risk),risk.sum(),(risk&new).sum(),(risk&old).sum(),(risk&anyfalse).sum()])
                forks.append(dict(**meta,change=d,k=k,total=c[0],risk=c[1],revised=c[2],false=c[3],
                                  any_false=c[4],only_changed=(risk&new&~old).sum(),
                                  only_stable=(risk&~new&old).sum(),both=(risk&new&old).sum()))
                stat[d+str(k)+'_fork']=c
            lookup[m,a,s,b]=stat
        for a in REFS:record('Ref',a,0,z[a],z[a]%2==p)
        for m,a in itertools.product(MODES,ARMS):
            arr=read(f'{m}{a}{b}')
            for s in SEEDS:
                code=arr[f'code{s}'];pr=arr[f'v{s}'][arr[f'i{s}']]
                for j,(d,k) in enumerate(SINGLE):
                    ix=NAMES.index(d[0])
                    np.testing.assert_array_equal(code[:,13+j]%2,code[:,ix]%2)
                    np.testing.assert_array_equal(pr[:,13+j],pr[:,ix])
                    np.testing.assert_array_equal(code[:,13+j]<8,(code[:,13+j]%2==live[:,3+j])|(z['coin']==1))
                record(m,a,s,code[:,:13],pr[:,:13])
    write('profiles',profiles);write('forks',forks)
    for m in ['Ref',*MODES]:
        for a in (['all'] if m=='Ref' else ARMS):
            write('curves_'+m+a,[r for r in curves if r['mode']==m and (a=='all' or r['arm']==a)])
    return lookup

def metrics(tab,m,a,seeds,blocks):
    sample=[tab[m,a,s,b] for s,b in itertools.product(seeds,blocks)]
    out={n:np.mean([r[n] for r in sample]) for n in NAMES}
    for d in ['HL','LH']:
        out[d]=np.mean([out[d+str(k)] for k in TIMES])
        if a in ['type','oracle']:continue
        n,r,y,x,u=np.sum([p[d+str(k)+'_fork'] for p in sample for k in TIMES],axis=0)
        out[d+'_risk']=r/n
        for nm,v in [('revised',y),('false',x),('effect',y-x),('any_false',u)]:
            out[d+'_'+nm]=v/r if r else None
    return out
def decide(tab):
    summary=[];byseed=[];byblock=[];criteria=[];verdict={}
    for a in (*ARMS,*REFS):
        ref=a in REFS
        for m in (['Ref'] if ref else MODES):
            seeds=[0] if ref else SEEDS
            def snap(ss,bb):
                out=metrics(tab,m,a,ss,bb)
                return dict(mode=m,arm=a,**out)
            summary.append(snap(seeds,BLOCKS))
            for s in seeds:byseed.append(dict(seed=s,**snap([s],BLOCKS)))
            for b in BLOCKS:byblock.append(dict(block=b,**snap(seeds,[b])))
            if m!='Prior50':continue
            def scores(ss,bb):
                x,y=[metrics(tab,mode,a,ss,bb) for mode in MODES]
                val={n:y[n] for n in ('H','L','LH','HL')}
                for n in 'HL':val[n+'_diff']=y[n]-x[n]
                val['gain']=(y['LH']+y['HL']-x['LH']-x['HL'])/2
                for d in ('LH','HL'):
                    for k in ('risk','revised','false','effect'):val[d+'_'+k]=y[d+'_'+k]
                return val
            full=scores(seeds,BLOCKS)
            vs={s:scores([s],BLOCKS) for s in seeds}
            vb=[scores(seeds,[b]) for b in BLOCKS]
            keep=set(seeds);ok=True
            for key,v in full.items():
                nm=key.split('_')[-1]
                op,t={'H':('>',.75),'L':('>',.75),'HL':('>',.65),'LH':('>',.65),
                      'diff':('>=',-.1),'gain':('>',.05),'risk':('>',.5),'revised':('>',.65),
                      'false':('<',.25),'effect':('>',.40)}[nm]
                def passes(u):return u is not None and bool({'>':u>t,'>=':u>=t,'<':u<t}[op])
                good=[s for s in seeds if passes(vs[s][key])]
                count=sum(passes(u[key]) for u in vb)
                keep.intersection_update(good);ok &= passes(v) and count>=10
                criteria.append(dict(arm=a,test=key,op=op,threshold=t,pooled=v,pass_pooled=passes(v),
                                     blocks=count,seeds=len(good),**{str(s):vs[s][key] for s in seeds}))
            verdict[a]=dict(intersection=sorted(keep),pooled_and_blocks=ok,satisfied=ok and len(keep)>=4)
    for k,data in [('summary',summary),('byseed',byseed),('byblock',byblock),('criteria',criteria)]:
        keys=list(dict.fromkeys(k for r in data for k in r))
        write(k,[{field:r.get(field) for field in keys} for r in data])
    text=json.dumps(verdict,indent=2)
    with open('results/decision.json','x') as out:out.write(text+'\n')
    print(text)
if __name__=='__main__':check();decide(collect())
