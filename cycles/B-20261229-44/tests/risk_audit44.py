"""Exploratory one-input policy intervention and independent aggregate checks."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run44 import ROOT,read,restore,np,N,COHORT,agent,KINDS

def preference(net,x,history,b,prior,risk):
    # Rebuild the public vector without calling select. Change only the risk coordinate.
    common=np.column_stack([x,4*(b-.75),5*(prior-b),2.*(prior>=b)-1,np.full(len(b),-.74),30*risk])
    features=np.column_stack([np.repeat(common,2,axis=0),3*(history.reshape(-1,4)/16-.25)])
    scores=agent.forward(net,features)[0].reshape(-1,2)/10
    return np.where(scores.max(1)>0,scores.argmax(1)+1,0),scores

def main():
    outcomes=pd.read_csv(ROOT/'results/outcomes.csv')
    controls=pd.read_csv(ROOT/'results/controls.csv')
    pairs=pd.read_csv(ROOT/'results/chain.csv')
    rows=[]
    for row in COHORT:
        seed=int(row['seed'])
        ids=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=seed)
        _,d=read(ROOT/f'artifacts/dependence_{seed}.zip')
        est,value=restore(d)
        g=d['matched_groups']
        b=d['matched_reserve']
        log=d['matched_cheap']
        orig=agent.context(g,np.ones(len(g),bool))
        prior,risk,_=agent.estimate(est,agent.input_row(orig))
        pre,r0,_=agent.estimate(est,agent.input_row(agent.context(g,np.zeros(len(g),bool))))
        swapped=risk.reshape(3,N)[[1,0,0]].ravel()
        true=d['matched_p']
        actual=d['matched_final']/64
        triple=np.ones(N,bool)
        for mode,rv in [('seen',risk),('previous',r0),('exchanged',swapped)]:
            choice,scores=preference(value,orig,d['hist'],b,prior,rv)
            if mode=='seen':
                assert np.array_equal(choice,log[:,4])
                assert np.allclose(scores,log[:,2:4],rtol=1.e-6,atol=1.e-8)
            for i,world in enumerate(KINDS):
                sl=slice(i*N,(i+1)*N)
                paid=choice[sl]>0
                independent=choice[sl]==1+d['slot'][sl]
                rows.append(dict(**ids,world=world,mode=mode,ask=paid.mean(),
                             fresh=independent.mean(),changed=(choice[sl]!=log[sl,4]).mean(),
                             best=scores[sl].max(1).mean()))
                if mode!='seen':
                    continue
                out=outcomes[(outcomes.seed==seed)&(outcomes.panel=='matched')&(outcomes.world==world)].iloc[0]
                ctrl=controls[(controls.seed==seed)&(controls.panel=='matched')&
                              (controls.world==world)&(controls.variant=='B44')].iloc[0]
                assert abs(out.fresh-independent.mean())<1.e-8
                for target,expected in [(true,ctrl.expected),(actual,ctrl.observed)]:
                    pay=np.where(log[sl,7],target[sl],.75)-.008*paid
                    assert abs(pay.mean()-expected)<1.e-8
                triple &= d['matched_dear'][sl,4]==0
                if i==0:
                    triple &= ~paid
                else:
                    hist=d['hist'][sl][np.arange(N),d['slot'][sl]]
                    check=lambda k:agent.estimate(est,agent.input_row(orig[sl],hist,np.full(N,k)))[0]>=.75
                    triple &= independent & (risk[sl]>r0[sl]) & ~check(12) & check(23)
        assert pairs.loc[pairs.seed==seed,'n'].item()==triple.sum()
    result=pd.DataFrame(rows)
    result.to_csv(ROOT/'results/risk_audit.csv',index=False,float_format='%.10f')
    print('All 24 matched cohorts verified')
    print(result[result.group=='16'].groupby(['world','mode'])[['ask','fresh','changed','best']].mean().round(6))

if __name__=='__main__':
    main()
