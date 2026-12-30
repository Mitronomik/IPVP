"""Descriptive post-registration strata. Never used to train or select policies."""
import argparse,json
from pathlib import Path
import numpy as np
from route4 import read,changed,MODES,EXPENSE


def auc(x,y):
    # Mann-Whitney probability with half credit at ties.
    positive=x[y]
    negative=np.sort(x[~y])
    if not len(positive) or not len(negative):
        return None
    low=np.searchsorted(negative,positive,'left')
    high=np.searchsorted(negative,positive,'right')
    return float((low+high).mean()/2/len(negative))


def measure(folder):
    z=read(folder)
    pair=z['kind']==1
    val=z['mse'][pair]
    delta=val[:,0,None]-val[:,1:]
    plus,minus=delta>1e-10,delta< -1e-10
    other=changed(z['ids'][pair])
    opts=z['decision'][pair][:,1]
    direct=z['heads'][pair]
    cases={}
    for subset,group in [('all',np.ones_like(plus)),('different',other),
        ('better',plus),('worse',minus),('near_equal',~(plus|minus))]:
        if not group.any():
            continue
        row=dict(n=int(group.sum()))
        for j,(name,actual) in enumerate([('help',plus),('harm',minus)]):
            y=actual[group]
            target=np.where(y,np.abs(delta[group]),0.)
            scores={}
            for key,head in [('D','heads'),('prior','prior'),('shuffled','placebo')]:
                prob=z[head][pair][...,2+j][group]
                mag=z[head][pair][...,j][group]
                scores[key]=dict(mean_probability=float(prob.mean()),auc=auc(prob,y),
                                 brier=float(np.mean((prob-y)**2)),
                                 magnitude_mse=float(np.mean((mag-target)**2)))
            row[name]=dict(frequency=float(y.mean()),scores=scores)
        cases[subset]=row
    different=plus|minus
    p=direct[...,2:][different]
    sign=p[:,0]-p[:,1]
    sign_y=plus[different]
    cases['conditional_sign']=dict(n=len(p),auc=auc(sign,sign_y),
        sensitivity_help=float(((sign[sign_y]>0)+.5*(sign[sign_y]==0)).mean()),
        sensitivity_harm=float(((sign[~sign_y]<0)+.5*(sign[~sign_y]==0)).mean()))
    outcomes={}
    idx=np.arange(len(val))[:,None]
    raw=val[idx,opts]
    charge=.003*(z['cost'][pair][idx,opts]+EXPENSE)/1.e6
    benefit=val[:,0,None]-raw
    for name,q in [('could_help',plus.any(1)),('harm_only',~plus.any(1)&minus.any(1)),
                   ('equivalent',~different.any(1)),('all',np.ones(len(val),bool))]:
        if not q.any():
            continue
        out={'n':int(q.sum()),'policies':{}}
        for j,policy in enumerate(MODES):
            x=benefit[q,j]
            out['policies'][policy]=dict(improved=int((x>1e-10).sum()),hurt=int((x< -1e-10).sum()),
                mse_gain_sum=float(x.sum()),net_loss=float((raw[q,j]+charge[q,j]).mean()))
        outcomes[name]=out
    comparison=dict(different_route=int((opts[:,0]!=opts[:,1]).sum()),
        different_quality=int((abs(raw[:,0]-raw[:,1])>1e-10).sum()),
        mse_gain_vs_V=float((raw[:,1]-raw[:,0]).mean()),
        cost_saving_vs_V=float((charge[:,1]-charge[:,0]).mean()))
    return dict(cases=cases,outcomes=outcomes,comparison=comparison)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    text=json.dumps(measure(a.folder),indent=2,allow_nan=False)+'\n'
    path=a.folder.parent/'diagnostics.json'
    if a.write:
        with path.open('x') as out:
            out.write(text)
    if path.read_text()!=text:
        raise ValueError('Diagnostic summary mismatch')
    print('Descriptive summary verified')
