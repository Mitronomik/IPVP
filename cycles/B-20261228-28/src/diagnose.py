"""Post-hoc sensitivity at U, integrating measurement noise analytically."""
import csv,math,sys
from pathlib import Path
import numpy as np
from parents import ROWS,ROOT,path
from stream import snapshot,suppression,output,SAFE,read
from metrics import write

def chance(net,n):
    # At U, the two candidate procedures share identical measurements.
    # Since the new method costs extra, acceptance always means the old one.
    def mass(k,p):
        return math.comb(n,k)*p**k*(1-p)**(n-k)
    x=np.arange(n+1)
    pairs=np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1).reshape(-1,2)
    accept=output(net,2*pairs/n-1.)>SAFE
    chance=[]
    for p in (.1,.9):
        prob=np.array([mass(a,p)*mass(b,1-p) for a,b in pairs])
        assert abs(prob.sum()-1)<1.e-10
        chance.append(float(prob@accept))
    return np.mean(chance)

def main(dest):
    weights=[]
    analysis=[]
    for i,info in enumerate(ROWS):
        _,d=read(path(i))
        params={k[5:]:v for k,v in d.items() if k.startswith('live_')}
        net,w=snapshot(params,-1)
        for t in (0,int(d['change'][0]),144):
            v=snapshot(params,t)[1][d['order']]
            p=suppression(np.arange(4),v,d['profile'])
            for j in (1,2):
                vec=v[j]
                alignment=abs(float(d['profile'][j-1]@vec))
                weights.append(dict(info,batches=t,context='SABU'[j],
                    alignment=alignment,suppression=p[j],
                    **{f'tick_{a+1}':x for a,x in enumerate(vec)},
                    **{f'plant_{a+1}':x for a,x in enumerate(d['profile'][j-1])}))
        limit=output(net,np.array([[-.8,.8],[.8,-.8]]))
        analysis.append(dict(info,p7=chance(net,7),p21=chance(net,21),
                         limit_low_high=limit[0],limit_high_low=limit[1],
                         accept_at_limit=np.mean(limit>SAFE)))
    write(dest/'signals.csv',weights)
    write(dest/'sensitivity.csv',analysis)
    for row in analysis[7:20]:
        print(row['seed'],*[round(row[k],6) for k in ('p7','p21','limit_low_high','limit_high_low','accept_at_limit')])
if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
