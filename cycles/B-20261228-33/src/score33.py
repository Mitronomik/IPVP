"""One vote per parent. Raw draws and network scores remain in the archives."""
import numpy as np
from pathlib import Path
import sys
from family33 import ROWS,ROOT,PREV,path,source,digest,read,write,summarize
from run33 import MODES,METHODS,COST

def score(i,cases,detail):
    row=ROWS[i]
    meta,d=read(path(row))
    assert meta['parent_sha256']==digest(source(PREV[i])) and meta['methods']==list(METHODS)
    r=dict(row)
    decisions=dict(zip(METHODS,d['exam_score']>=.5))
    pay=d['exam_counts'][:,:,3]
    future=(pay[:,:,1]-pay[:,:,0])/1024-COST
    for m,key in enumerate(MODES):
        r[key+'_effect']=d['exam_gain'][m].mean()
        for kind,name in enumerate('LP'):
            idx=d['exam_kind']==kind
            r[key+'_'+name]=decisions['new'][m,idx].mean()
    for name,b in decisions.items():
        n,t,w,h,near,strong=b
        for m,key in enumerate(MODES):
            r[name+'_'+key]=b[m].mean()
            detail.append(dict(**row,method=name,mode=key,accepted=int(b[m].sum()),total=len(n),
                effect=d['exam_gain'][m].mean(),utility=(b[m]*(d['exam_gain'][m]-COST)).mean(),
                realised=(b[m]*future[m]).mean()))
        r[name+'_pair']=(w&~t).mean()
        r[name+'_balanced']=(w.mean()+1-t.mean())/2
        r[name+'_conflict']=h.mean()-t.mean()
        r[name+'_utility']=(b[:4]*(d['exam_gain'][:4]-COST)).mean()
        r[name+'_realised']=(b[:4]*future[:4]).mean()
        r[name+'_false']=int(b[:2].sum())
        r[name+'_total']=int(b[:4].sum())
    for name in METHODS[1:]:
        r['over_'+name]=r['new_utility']-r[name+'_utility']
    fp=decisions['old'][:2]
    r['revoked']=int((fp&~decisions['new'][:2]).sum())
    r['revoked_fraction']=r['revoked']/fp.sum() if fp.any() else 0.
    r['over_shuffle_balanced']=r['new_balanced']-r['shuffle_balanced']
    past=d['past_old'].astype(bool)
    fresh=d['past_score']>=.5
    for rep,b in enumerate(past):
        cases.append(dict(**row,rep=rep,previous=int(b),updated=int(fresh[0,rep]),
                          probability=d['past_score'][0,rep],other_accepted=int(fresh[1:,rep].sum())))
    r.update(past_errors=int(past.sum()),past_retained=int((past&fresh[0]).sum()),
             past_added=int((~past&fresh[0]).sum()),past_again=int((past&fresh[1:]).sum()))
    r['reject_pass']=int(max(r['new_N'],r['new_T'])<=.1 and fp.any() and r['revoked_fraction']>=.8)
    r['detect_pass']=int(min(r['new_W'],r['new_H'])>=.75 and min(r['W_L'],r['W_P'])>=.65 and r['new_S']>=.95)
    r['pair_pass']=int(r['new_pair']>=.65 and r['over_shuffle_balanced']>=.15)
    r['reverse_pass']=int(r['new_conflict']>=.5 and r['early_conflict']<=-.15)
    r['benefit_pass']=int(r['over_old']>=.004)
    r['pass']=int(all(v for k,v in r.items() if k.endswith('_pass')))
    return r

def main(dest):
    cases,detail=[],[]
    rows=[score(i,cases,detail) for i in range(len(ROWS))]
    summarize(rows,dest)
    write(dest/'past.csv',cases)
    write(dest/'methods.csv',detail)
    fdr=[]
    for group in ('16','16F','pilot'):
        subset=[r for r in rows if (r['origin'] if r['group']=='main' else 'pilot')==group]
        for k in METHODS:
            fp,total=(sum(r[k+'_'+suffix] for r in subset) for suffix in ('false','total'))
            fdr.append(dict(group=group,method=k,false=fp,accepted=total,fraction=fp/total if total else ''))
    write(dest/'false.csv',fdr)
    for r in rows:
        print(r['seed'],*[v for k,v in r.items() if k.endswith('pass')],r['past_errors'],r['past_retained'],r['past_added'])

if __name__=='__main__': main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
