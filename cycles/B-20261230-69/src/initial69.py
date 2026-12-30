"""Exploratory cross-over on original training tapes only, never reselect a test policy."""
import pandas as pd
from train69 import sys,ROOT,STORE,RUNS,read,seal,filehash,fit,sub,record,decode,np
from decide69 import Plan


def run(mode):
    rows = []
    out = {}
    meta = {}
    for k in RUNS:
        path = STORE/f'fit_{k}.zip'
        _,d = read(path)
        meta[str(k)] = filehash(path)
        for seed in (690,691):
            if k+30==seed:
                w = sub(d,'net')
            else:
                w = fit(seed,d['token'],d['times'],d['code']>0)
                record(out,f'tape{k}_seed{seed}',w)
            _,params,e = decode(w)
            plans = [Plan(w,i) for i in range(2)]
            first = [bool(p.ask(np.array([p.init]),0,np.array([8]))[0]) for p in plans]
            rows.append(dict(tape=k,init=seed,nll=w['loss'][-1],e0=e[0],e1=e[1],
                 slow=params[0,2]-params[0,1],fast=params[1,2]-params[1,1],
                 buy_slow=first[0],buy_fast=first[1]))
    seal('diagnostic',out,meta,mode)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT/'results'/'initial.csv',index=False)
    print(df.round(5).to_string(index=False))


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    run(mode)
