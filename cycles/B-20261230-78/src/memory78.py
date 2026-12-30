"""Exploratory comparison to erasing all early history, not a new pass criterion."""
from train78 import np,OUT,PANELS,STORE,read,L
import pandas as pd

def compare():
    rows = []
    for j,panel in enumerate(PANELS):
        ix = np.random.default_rng([7805,j]).integers(L,size=(10000,L))
        for sc in ('source','price'):
            meta,r = read(STORE/f'{panel}_{sc}.zip')
            best = r['a'][-1]
            def values(name):
                ids = [meta['names'].index(name+'_'+str(k)) for k in range(8)]
                a = r['a'][ids]
                keep,other = a//2==best//2,a%2==best%2
                if sc=='price':
                    keep,other = other,keep
                return dict(kept=keep,other=other,both=a==best,loss=r['loss'][ids].sum(-1))
            net = values('net')
            for control in ['reset','swap_s','swap_p']:
                ref = values(control)
                for label,start,stop in [('first',36,44),('next',44,52),('end',56,64),('post',36,64)]:
                    for metric,v in net.items():
                        diff = v[:,start:stop].astype(float)-ref[metric][:,start:stop]
                        lines = diff.mean((0,1)).reshape(L,4).mean(1)
                        lo,hi = np.quantile(lines[ix].mean(1),[.025,.975])
                        rows.append(dict(panel=panel,scene=sc,control=control,window=label,
                            metric=metric,net_minus_control=lines.mean(),low=lo,high=hi))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'memory.csv',index=False)
    print(df.query("window in ('first','end') and control=='reset' and metric!='loss'").round(5).to_string(index=False))


if __name__=='__main__':
    compare()
