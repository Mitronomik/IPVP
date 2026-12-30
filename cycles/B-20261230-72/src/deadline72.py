"""Post hoc. Only still-eligible decisions in stalled models under no change."""
import pandas as pd
from train72 import STORE,HOLD,LAWS,T,read,sub,np
from decide72 import CASES,SCENES
from score72 import STALLED,OUT


def audit():
    rows = []
    for line in HOLD:
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            for k in STALLED:
                d = sub(out,str(k))
                r = CASES.index(('none','agent'))
                when = d['when'][r]
                assert (d['seen'][r]==-1).all() and not d['give'][r].any()
                values = d['values'][list(SCENES).index('none')].astype(float)
                for t in range(T):
                    valid = (when<0)|(when>=t)
                    now,wait,_ = values[:,:,t][valid].T
                    buy = when[valid]==t
                    assert (np.abs(now-np.maximum(wait,0))>0).all()
                    np.testing.assert_array_equal(buy,now>np.maximum(wait,0))
                    rows.append(dict(run=k,round=t+1,eligible=valid.sum(),bought=buy.sum(),
                        now=now.sum(),wait=wait.sum(),advantage=(now-wait).sum(),
                        bought_pred=now[buy].sum(),bought_actual=-.5*buy.sum()))
    d = pd.DataFrame(rows)
    for name,keys in [('deadline',['round']),('deadline_runs',['run','round'])]:
        if name=='deadline':
            frame = d.drop(columns='run')
        else:
            frame = d
        p = frame.groupby(keys,as_index=False).sum()
        for key in ('now','wait','advantage','bought'):
            p['avg_'+key] = p[key]/p.eligible.replace(0,np.nan)
        p['avg_predicted_when_bought'] = p.bought_pred/p.bought.replace(0,np.nan)
        p.to_csv(OUT/(name+'.csv'),index=False)
        if name=='deadline':
            print(p.round(4).to_string(index=False))


if __name__=='__main__':
    audit()
