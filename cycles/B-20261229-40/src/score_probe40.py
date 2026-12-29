from probe40 import ROOT,COHORT,N,read,np,SCENES,MODES,POINTS,T2
import pandas as pd

def audit(d):
    s,r=d['s'],d['r']
    a,b,c=d['abc'].T
    assert np.all((s>=11)&(s<=16)&(r-s>=45)&(r-s<=60))
    j=np.arange(T2)
    for k,name in enumerate(SCENES[:3]):
        log=d['log_'+name.lower()]
        assert ((log==d['log_aba'])|(j>=r[:,None])).all()
        assert ((log%16==d['log_aba']%16)|(j>r[:,None])).all()
        goal=np.where(j<s[:,None],a[:,None],np.where(j<r[:,None],b[:,None],[a,b,c][k][:,None]))
        z=d['tape'][np.arange(N)[:,None],j,log%16]
        assert np.array_equal(log//16,(z==2)|((z==1)&(log%16==goal)))
        for i,col in enumerate((s+6,r+3,r+9)):
            assert np.array_equal(log[np.arange(N),col]%16,d['probe_'+name.lower()][:,i,0])

def main():
    rows,decisions=[],[]
    for row in COHORT:
        seed=row['seed']
        h,d=read(ROOT/f'artifacts/probe_{seed}.zip')
        assert h['row']==row and h['modes']==MODES and h['points']==POINTS
        audit(d)
        key=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=seed)
        probs=[]
        for name in SCENES[:3]:
            a=d['probe_'+name.lower()]
            p=(a==d['abc'][:,0,None,None]).mean(0)
            q=d['gate_'+name.lower()].mean(0)
            probs.append(p)
            for i,point in enumerate(POINTS):
                rows.append(dict(**key,scene=name,point=point,**dict(zip(MODES,p[i])),
                                 gate=q[i,0],ref=q[i,1]))
        x,y,z=probs
        restraint=x[0,2]-x[0,0]
        effects=np.array([v[1,0]-v[1,1] for v in probs])
        late=x[2,0]-x[2,1]
        answer=x[1,0]-x[1,4]
        freeze=x[1,0]-x[1,3]
        p1=restraint>=.2
        p2=effects[0]>=.3 and effects[2]>=.3 and abs(effects[1])<=.05 and abs(late)<=.1
        p3=answer>=.2
        ok=p1 and p2 and p3
        decisions.append(dict(**key,restraint=restraint,aba=effects[0],abb=effects[1],abc=effects[2],
                              late=late,answer=answer,freeze=freeze,p1=int(p1),p2=int(p2),p3=int(p3),
                              gate_test=int(freeze>=.1),basic=int(ok),strong=int(ok and freeze>=.1)))
    df=pd.DataFrame(rows)
    scores=pd.DataFrame(decisions)
    df.to_csv(ROOT/'results/probes.csv',index=False,float_format='%.10f')
    scores.to_csv(ROOT/'results/linesA.csv',index=False,float_format='%.10f')
    print(df[df.group=='16'].drop(columns=['group','seed']).groupby(['point','scene']).mean().round(5).to_string())
    print(scores.drop(columns='seed').groupby('group').mean().round(5).T)
    print(scores.groupby('group')[['p1','p2','p3','gate_test','basic','strong']].sum())

if __name__=='__main__':
    main()
