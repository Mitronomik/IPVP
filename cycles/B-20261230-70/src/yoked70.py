"""Exploratory paired control. Feed each agent the entire probe tape of its neighbour."""
import pandas as pd
from train70 import np,ROOT,STORE,HOLD,RUNS,LAWS,T,SIZE,FEE,read,sub
from decide70 import M
OUT = ROOT/'results'


def main():
    _,raw = read(STORE/'outcomes.zip')
    rows = []
    for line in HOLD:
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            truth = sub(raw,f'{line}_{law}')
            for k in RUNS:
                d = sub(out,str(k))
                idx = d['future']-1024
                for tok,world in enumerate(('slow','fast')):
                    active = np.where(out['state'][tok,:,:,None],truth['active'][idx],truth['coin'])
                    hit = d['a'][d['future']]==active
                    a = sub(out,f'{k}_{world}_agent')
                    # Identical policy within a block. Moving the whole observation
                    # trajectory moves all its decisions, including their costs.
                    score = (4*hit.sum(2)-3*SIZE)
                    cost = FEE*a['used'].sum()
                    def value(shift):
                        return ((np.roll(a['give'],shift,axis=0)*score).sum()-cost)/hit.size
                    other = np.mean([value(j) for j in range(1,M)])
                    rows.append(dict(line=line,run=k,law=law,world=world,own=value(0),
                                     unrelated=other,gain=value(0)-other))
    t = pd.DataFrame(rows)
    t.to_csv(OUT/'yoked.csv',index=False)
    print(t.groupby('run')[['own','unrelated','gain']].mean())
    print(t[t.run.isin((661,663,664))][['own','unrelated','gain']].mean())


if __name__=='__main__':
    main()
