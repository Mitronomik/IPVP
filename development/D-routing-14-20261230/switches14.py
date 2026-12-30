"""Additional descriptive decomposition. Never used to fit or select an operating point."""
import argparse
import json
from pathlib import Path
import numpy as np
from route14 import read,EPS


def describe(folder):
    z=read(folder)
    pair=z['kind']==1
    v,c = z['base'][pair],z['candidate'][pair]
    t,f,k,h,n,_ = np.moveaxis(z['decision'][pair],1,0)
    assert np.all(t==np.where(z['score'][pair]>.5,c[:,None],v[:,None]))
    ix = np.arange(len(v))
    mse=z['mse'][pair]
    price=.003*z['cost'][pair]/1.e6
    benefit=mse[ix,v]-mse[ix,c]
    cheaper=price[ix,v]-price[ix,c]
    net=benefit+cheaper
    offered=v!=c
    act=t!=v[:,None]
    switched=(~act[:,0])&act[:,1]
    can=offered&(net>EPS)&(net<.001-EPS)
    bad=offered&(net< -EPS)
    move=abs(benefit)>EPS
    y=can&move
    out=dict(eligible=int(can.sum()),changed=int(y.sum()),reopened=int((can&switched).sum()),
             reopened_changed=int((y&switched).sum()),reopened_equal=int((can&switched&~move).sum()),
             reversed=int(((act[:,0])&~act[:,1]).sum()),total_reopened=int(switched.sum()),
             reopened_unprofitable=int((switched&bad).sum()),
             unseen_pair_opportunities=int((can&~z['repeated'][pair]).sum()))
    ctrl={}
    for name,q in [('K',k),('F',f),('N',n)]:
        differs=t!=q
        both=(q[:,0]==v)&(q[:,1]!=v)
        soft=switched!=both
        gain=(q!=v[:,None]).astype(int)
        # Gross advantage of T before the different fixed controller costs.
        net_adv=(act-gain)*(net[:,None]-np.array([.001,0.]))
        ctrl[name]=dict(different=int(differs.sum()),different_mse=int((differs&move[:,None]).sum()),
                        different_switches=int(soft.sum()),unique_successes_T=int((soft&switched&can).sum()),
                        unique_successes_control=int((soft&both&can).sum()),
                        correct_refusals_control=int((bad&(q==v[:,None]).all(1)).sum()),
                        gross=float(net_adv.mean()))
    out['comparisons']=ctrl
    return json.dumps(out,indent=2,allow_nan=False)+'\n'


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    body=describe(args.folder)
    p=args.folder.parent/'switches.json'
    if args.write:
        with p.open('x') as out:
            out.write(body)
    assert body==p.read_text()
    print('Switching ledger matched.')
