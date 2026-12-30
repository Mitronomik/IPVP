"""Direct effects with the same observations. Never feed an alternative back."""
from train80 import np,OUT,PANELS,STORE,read,inputs,evidence
import pandas as pd
rows = []
for panel in PANELS:
    for scene in ('source37','price37','source45','price45'):
        j = int(scene.startswith('price'))
        start = int(scene[-2:])-1
        d = read(STORE/f'{panel}_{scene}.zip')[1]
        for k in range(8):
            a = d['a'][k]
            x,u,v = inputs(evidence(a,d['loss'][k],d['diff'][k]))
            always = (.6*u[:,j]+.4*v[:,j]>1.e-12).reshape(64,-1)
            recent = (v[:,j]>1.e-12).reshape(64,-1)
            on = d['on'][k,:,:,j]
            net = ((a>>(1-j))&1).astype(bool)
            best = ((d['a'][-1]>>(1-j))&1).astype(bool)
            np.testing.assert_array_equal(net,np.where(on,always,recent))
            eligible = (on[12:16].sum(0)>=3)&(on[start-4:start].sum(0)<=1)
            for label,l,r in [('initial',12,16),('before',start-4,start),
                              ('first',start,start+4),('target',start+4,start+8),
                              ('later',start+8,start+12)]:
                def accuracy(p):
                    return (p[l:r]==best[l:r]).mean()
                rows.append(dict(panel=panel,scene=scene,run=k,window=label,
                    open=on[l:r].mean(),forced_open=accuracy(always),
                    forced_close=accuracy(recent),net=accuracy(net),
                    net_vs_open=accuracy(net)-accuracy(always),
                    net_vs_close=accuracy(net)-accuracy(recent),
                    flip_if_open=(net[l:r]!=always[l:r]).mean(),
                    flip_if_close=(net[l:r]!=recent[l:r]).mean(),
                    complete_off=(~on[l:r].any(0)).mean(),
                    eligible=eligible.sum()))
df = pd.DataFrame(rows)
df.to_csv(OUT/'readout.csv',index=False)
print(df.groupby(['panel','scene','window']).mean()[['open','net_vs_open','net_vs_close',
      'flip_if_open','flip_if_close']].round(5).to_string())
