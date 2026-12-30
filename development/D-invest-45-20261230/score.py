"""Fixed decision and profiles. First array index of step data is zero-based."""
from experiment import *
import json
def playstats():
    outcomes=[];curves={};primary={}
    for b in BLOCKS:
        z=read(f'world{b}')
        for a in ARMS:
            d=read(f'free{a}{b}')
            for s in SEEDS:
                code=d[f'code{s}'];pf=d[f'v{s}'][d[f'i{s}']]
                B=code[0,0]%2
                ref=np.where(B,z['ref1'],z['ref0'])
                for pol,c,pr in [('native',code,pf)]+[(r,ref[:,i],1-ref[:,i]%2) for i,r in enumerate(REFS)]:
                    meta=dict(arm=a,seed=s,block=b,policy=pol)
                    op=c%2;win=(c//2)%2
                    hit=op==(z['noise'][:,None,:]>=accuracy[:,:,None])
                    rec=curves.setdefault((a,s),[])
                    for j in range(9):
                        for l in range(12):
                            rec.append(dict(**meta,world=j,step=l+1,p_follow=pr[l,j].mean(),
                                choose_B=(op[l,j]==B).mean(),success=win[l,j].mean(),address=hit[l,j].mean(),
                                optimal=(op[l,j]==types[l,j]).mean() if j!=8 else ''))
                    for side in 'AB':
                        T=B^(side=='A')
                        ids=np.arange(len(T))
                        for i,k in enumerate(CUTS,1):
                            start=op[k,T*4,ids]==T
                            assert np.array_equal(start,op[k,T*4+i,ids]==T)
                            stay=op[k+3,T*4,ids]==T
                            flip=op[k+3,T*4+i,ids]!=T
                            outcomes.append(dict(**meta,T=side,k=k,n=len(T),before=start.sum(),stay=stay.sum(),
                                flip=flip.sum(),both=(stay&flip).sum(),before_stay=(start&stay).sum(),
                                before_flip=(start&flip).sum(),before_both=(start&stay&flip).sum()))
                            if pol=='native':
                                primary[a,s,b,k,side,'stay']=stay.mean()
                                primary[a,s,b,k,side,'flip']=flip.mean()
    write('pairs',outcomes)
    for (a,s),v in curves.items():write(f'curves{a}{s}',v)
    sums=[]
    for a,s,pol,side,k in itertools.product(ARMS,('all',*SEEDS),('native',*REFS),'AB',('all',*CUTS)):
        data=[r for r in outcomes if r['arm']==a and (s=='all' or s==r['seed']) and pol==r['policy'] and r['T']==side and (k=='all' or k==r['k'])]
        counts={key:sum(r[key] for r in data) for key in ['n','before','stay','flip','both','before_stay','before_flip','before_both']}
        rates={key+'_rate':counts[key]/counts['n'] for key in ('before','stay','flip','both')}
        for key in ('stay','flip','both'):
            rates[key+'_given_before']=counts['before_'+key]/counts['before'] if counts['before'] else ''
        sums.append(dict(arm=a,seed=s,policy=pol,T=side,k=k,**counts,**rates))
    write('free_summary',sums)
    return primary
def diagnostic():
    rows=[];paired=[];placement=[];refs=[];primary={}
    r=9*19/11;od=(4*r*r+1)/(r*r+4)
    for a,s in itertools.product(ARMS,SEEDS):
        d=read(f'diag{a}{s}');loc={}
        for k in (4,6,8):
            p,B,T,y,skip,acts,win=[d[n+str(k)] for n in ('p','B','T','y','skip','ops','win')]
            choice=y.argmax(-1)^(p[:,None] if a=='Slot' else 0)
            paused=skip.argmax(-1)^(p[k+2] if a=='Slot' else 0)
            prob=probs(y)
            pf=np.where(p[:,None],prob[...,1],prob[...,0]) if a=='Slot' else prob[...,0]
            for i,(side,order,branch) in enumerate(grid(k)):
                goal=T[i]
                mark=dict(arm=a,seed=s,T=side,order=order,k=k)
                isT=choice[:,i]==goal
                for lag in range(0,len(y)-k,2):
                    if lag==0 and branch!='N':continue
                    kind=branch if lag else 'before'
                    desired=goal^(kind=='C')
                    odds=r*r if not lag else od*{'N':1,'C':1/r,'E':r}[kind]
                    j=k+lag
                    ok=choice[j,i]==desired
                    primary[a,s,side,order,k,lag,kind]=ok.mean()
                    rows.append(dict(**mark,lag=lag,branch=kind,step=j+1,n=len(B),
                        choose_T=isT[j].mean(),right=ok.mean(),
                        pT=np.where(goal,1-pf[j,i],pf[j,i]).mean(),benchmark_T=odds/(1+odds)))
                    if branch=='N':loc[side,order,j,k]=isT[j]
                    if lag:
                        last=acts[j-1,i]^(1-win[j-1,i])
                        for name,ans in [('B',B),('hold',goal),('switch',last),('static',goal),('hazard',goal^(odds<1))]:
                            refs.append(dict(**mark,lag=lag,branch=kind,policy=name,right=(ans==desired).mean()))
                if branch!='N':continue
                for lag in range(2,len(y)-k,2):
                    j=k+lag
                    pre=isT[k];keep=isT[j];change=choice[j,i+1]!=goal
                    paired.append(dict(**mark,lag=lag,n=len(B),pre=pre.sum(),keep=keep.sum(),change=change.sum(),
                        both=(keep&change).sum(),pre_keep=(pre&keep).sum(),pre_change=(pre&change).sum(),
                        joint=(pre&keep&change).sum(),respond=(choice[j,i]!=choice[j,i+1]).sum(),
                        paused_T=(paused[i]==goal).sum() if lag==2 else '',
                        proc_vs_pause=(paused[i]!=choice[j,i]).sum() if lag==2 else ''))
        for side,order,j in itertools.product('AB',[0,1],[8,10]):
            for ka,kb in itertools.combinations([k for k in (4,6,8) if (side,order,j,k) in loc],2):
                v=loc[side,order,j,ka];w=loc[side,order,j,kb]
                placement.append(dict(arm=a,seed=s,T=side,order=order,decision=j+1,earlier=ka,later=kb,
                    old=v.mean(),fresh=w.mean(),changed=(v!=w).mean(),advantage_fresh=w.mean()-v.mean()))
    write('diagnostic',rows);write('paired_diag',paired);write('placement',placement);write('diag_controls',refs)
    return primary
def decide(x,y):
    gates=[];results={}
    for a in ARMS:
        passed={'free':set(SEEDS),'diag':set(SEEDS)}
        valid={'free':True,'diag':True}
        def test(name,label,scores,cut,count=''):
            good=np.array(SEEDS)[scores>cut].tolist()
            passed[name].intersection_update(good)
            valid[name]&=bool(scores.mean()>cut and (count=='' or count>=10))
            gates.append(dict(arm=a,test=name,cell=label,threshold=cut,blocks=count,mean=scores.mean(),
                **dict(zip(map(str,SEEDS),scores))))
        for side,mode in itertools.product('AB',['stay','flip']):
            arr=np.array([[[x[a,s,b,k,side,mode] for k in CUTS] for b in BLOCKS] for s in SEEDS])
            test('free',side+'_'+mode,arr.mean((1,2)),.65,int((arr.mean((0,2))>.65).sum()))
        for _,_,*key in [i for i in y if i[:2]==(a,SEEDS[0])]:
            test('diag','_'.join(map(str,key)),np.array([y[a,s,*key] for s in SEEDS]),.75)
        common=passed['free']&passed['diag']
        results[a]=dict(free_seeds=sorted(passed['free']),diag_seeds=sorted(passed['diag']),common=sorted(common),
            free=valid['free'] and len(passed['free'])>=4,diag=valid['diag'] and len(passed['diag'])>=4,
            strong=all(valid.values()) and len(common)>=4)
    write('criteria',gates)
    with open('results/decision.json','x') as out:json.dump(results,out,indent=2)
    print(results)
if __name__=='__main__':
    check();decide(playstats(),diagnostic())
