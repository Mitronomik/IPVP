"""Evaluate paired policies by parent, never treating repeated scenes as separate systems."""
from pathlib import Path
import numpy as np
import sys
from family34 import ROWS,ROOT,PREV,path,source,read,digest,MODES,summarize,write
from compare34 import NAMES
from scale34 import LEVELS,KINDS
from method34 import PRICE

def evaluate(row,d,labels,rep,details,tag='',n=6144):
    b=d['choice']
    e=d['expected']
    v=d['values']
    picked=b[:,0]
    accepted=picked>0
    useful=(v-.5)>PRICE
    changed=picked>=2
    available=(e[:,2:].max(1)-.5)>PRICE
    success=changed&useful[:,0]
    true_pick=np.argmax(e-np.array([0.,PRICE,PRICE,PRICE]),axis=1)
    np.testing.assert_array_equal(true_pick,b[:,6])
    net=v-.5-(b>0)*PRICE
    actual=np.unpackbits(d['feedback'],axis=1).mean(1)
    observed=actual[np.arange(len(b)),picked]
    metrics=dict(accepted=accepted,changed=changed,available=available,success=success,
                 useful=useful[:,0],waste=accepted&~useful[:,0],observed=observed,
                 picked_old=picked==1,picked_linear=picked==2,picked_square=picked==3,
                 switch_old=(picked!=1)&(b[:,5]==1),from_new=changed&(b[:,5]==1),
                 best_alt=e[:,2:].max(1),selected=v[:,0],net=net[:,0],
                 over_scramble=v[:,0]-v[:,4],over_swap=net[:,0]-net[:,2],
                 over_direct=net[:,0]-net[:,3],over_sham=net[:,0]-net[:,1],
                 gain_fixed=net[:,0]-net[:,10])
    for j,key in enumerate(NAMES):
        metrics[key+'_rate']=v[:,j]
        metrics[key+'_hit']=(b[:,j]>=2)&useful[:,j]
        metrics[key+'_take']=b[:,j]>0
    if not tag:
        prev=d['previous']>=.5
        prior_net=prev*(d['old_value']-.5-PRICE)
        metrics.update(prev_accept=prev,prev_net=prior_net,over_previous=net[:,0]-prior_net)
    for j,k in enumerate(labels):
        details.append(dict(**row,stream=tag or 'archive',active=n,mode=k,rep=rep[j],
                    **{a:int(b[j,l]) for l,a in enumerate(NAMES)},
                    **{key:float(q[j]) for key,q in metrics.items()}))
    r=dict(row)
    for mode in list(dict.fromkeys(labels))+['weak']:
        ids=np.char.startswith(labels,'weak') if mode=='weak' else labels==mode
        for key in ('accepted','changed','available','success','useful','waste','observed',
                    'picked_old','picked_linear','picked_square','selected','net','old_rate',
                    'linear_rate','square_rate','best_alt','direct_hit','sham_hit','swap_hit',
                    'scramble_hit','always_hit','switch_old','from_new','over_scramble',
                    'over_swap','over_direct','over_sham','gain_fixed','prev_accept','prev_net','over_previous'):
            if key in metrics:
                r[mode+'_'+key]=metrics[key][ids].mean()
    ok=min(r['weakL_success'],r['weakP_success'])>=.5
    contrast=r['weak_success']-max(r['weak_sham_hit'],r['weak_swap_hit'])>=.25
    noise=r['X_accepted']<=.125
    r.update(discovery_pass=int(ok),contrast_pass=int(contrast),noise_pass=int(noise))
    if not tag:
        r.update(strong_pass=int(min(r['strongL_useful'],r['strongP_useful'])>=.875),
                 intervention_pass=int(r['weak_switch_old']>=.75 and r['weak_from_new']>=.375),
                 benefit_pass=int(r['weak_over_previous']>=.003 and r['weak_over_scramble']>=.005))
    r['pass']=int(all(v for k,v in r.items() if k.endswith('_pass')))
    return r

def main(dest):
    detail=[]
    rows=[]
    for i,r in enumerate(ROWS):
        m,d=read(path(r))
        assert m['sha256']==digest(source(PREV[i],'weak')) and m['methods']==list(NAMES)
        rows.append(evaluate(r,d,np.repeat(MODES,8),np.tile(np.arange(8),5),detail))
    summarize(rows,dest)
    write(dest/'episodes.csv',detail)
    for r in rows:
        print(r['seed'],*[v for k,v in r.items() if k.endswith('pass')],
              *[int(r[k]*8) for k in ('weakL_success','weakP_success','X_accepted')])

def scale(dest):
    groups={(tag,k):[] for tag in ('common','uniform') for k in LEVELS}
    detail=[]
    for r in ROWS:
        m,d=read(path(r,'scale'))
        assert m['sha256']==digest(path(r)) and m['levels']==list(LEVELS)
        for tag,k in groups:
            key=tag+'_'
            arrays={label[len(key):]:v[:,LEVELS.index(k)::len(LEVELS)].reshape(-1,*v.shape[2:])
                    for label,v in d.items() if label.startswith(key)}
            item=evaluate(r,arrays,np.tile(KINDS,8),np.repeat(np.arange(8),3),detail,tag,k*6144)
            groups[tag,k].append(item)
    # Keep one wide row per parent and one set of paired intervals at every level.
    small=('success','available','accepted','changed','useful','waste','observed','old_rate',
           'linear_rate','square_rate','best_alt','selected','picked_old','picked_linear',
           'picked_square','net','sham_hit','swap_hit','direct_hit','always_hit','scramble_hit',
           'over_scramble','switch_old','from_new')
    rows=[]
    for i,row in enumerate(ROWS):
        r=dict(row)
        for (tag,k),items in groups.items():
            for name,value in items[i].items():
                if name.endswith('pass') or (name.startswith('weak_') and name[5:] in small) or (
                        name.startswith(('X_','weakL_','weakP_')) and name.split('_',1)[1] in
                        ('success','available','accepted','selected','old_rate','best_alt')):
                    r[f'{tag}{k}_{name}']=value
        for tag in ('common','uniform'):
            r[tag+'_gain']=r[tag+'32_weak_selected']-r[tag+'1_weak_selected']
        rows.append(r)
    summarize(rows,dest,'scale_')
    write(dest/'scale_episodes.csv',detail)
    for r in rows: print(r['seed'],*[r[f'{tag}{k}_pass'] for tag,k in groups])

if __name__=='__main__':
    dest=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results'
    {'main':main,'scale':scale}[sys.argv[1]](dest)
