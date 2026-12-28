"""Matched fresh exams. No training or changes to the frozen checkpoints."""
import sys
import numpy as np
from pathlib import Path
from parents import ROWS,ROOT,path,digest
from stream import controllers,snapshot
from run28 import ARMS,save,same,read,run_arm,panel28
from score28 import score,summarize

def filename(i):
    return ROOT/f"artifacts/long_{ROWS[i]['seed']}.zip"

def logs(d,prefix):
    return {k[len(prefix):]:v for k,v in d.items() if k.startswith(prefix)}

def run(i,op):
    meta,parent=read(path(i))
    seed=meta['seed']+50000
    conf={k:parent[k] for k in ('profile','change','order')}
    c=controllers(i)
    live=logs(parent,'live_')
    snap={'final':snapshot(live,-1),'before':snapshot(live,int(conf['change'][0])),
          'initial':snapshot(live,0),'shuffle':snapshot(logs(parent,'null_'),-1)}
    base=panel28(seed,c)
    rng=np.random.default_rng(seed+161)
    n=len(base['fault'])
    short=base.copy()
    copied=base.copy()
    long=base.copy()
    for key,extra in [('coin',rng.random((n,14))),('wflip',rng.random((n,2,14))<.1)]:
        copied[key]=np.concatenate([base[key]]*3,axis=-1)
        long[key]=np.concatenate([base[key],extra],axis=-1)
    for arm in ARMS:
        for d in (short,copied,long):
            run_arm(d,c,conf,snap,arm)
    keys=set(short)-set(base)
    # Retain short outputs, store copied controls by exact equivalence to short.
    for key in sorted(keys):
        scale=3 if key.endswith('_counts') else 1
        assert np.array_equal(copied[key],short[key]*scale),key
        long['short_'+key]=short[key]
    info=dict(seed=seed,parent=meta['seed'],origin=meta['origin'],group=meta['group'],
              parent_sha=digest(path(i)),schema=2,duplicate_arrays=len(keys))
    target=filename(i)
    if op=='fit':
        save(target,info,long)
    stored,data=read(target)
    assert stored==info
    same(long,data)
    print(seed,op,'OK',info['duplicate_arrays'],digest(target),flush=True)

def main(dest):
    series=[]
    for i,info in enumerate(ROWS):
        _,base=read(path(i))
        m,d=read(filename(i))
        assert m['parent_sha']==digest(path(i))
        merged={**base,**d}
        long=score(merged)
        short=score({**merged,**logs(d,'short_')})
        out=dict(info,**long)
        for key in short:
            out['short_'+key]=short[key]
        for key in ('active_AB_strict','active_AB_pair','active_AB_W_edit','active_U_W_edit',
                    'active_U_wait','active_S_old','active_S_strict'):
            out['diff_'+key]=long[key]-short[key]
        out['exam_seed']=m['seed']
        series.append(out)
        print(info['seed'],short['pass'],long['pass'],*[f"{r[k]:.6f}" for k in
            ('active_U_W_edit','active_AB_strict','active_S_old') for r in (short,long)])
    summarize(series,dest,'long_')
    core=[r for r in series if r['group']=='main' and r['origin']=='16']
    delta=[np.mean([r['diff_'+key] for r in core]) for key in ('active_U_W_edit','active_AB_strict')]
    print('Gate noise',int(delta[0]<=-.05 and delta[1]>=-.02),'change U, AB',*delta)
    print('Gate series',int(sum(r['pass'] for r in core)>=10))

if __name__=='__main__':
    if sys.argv[1]=='score':
        main(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        assert sys.argv[1] in ('fit','verify')
        run(int(sys.argv[2]),sys.argv[1])
