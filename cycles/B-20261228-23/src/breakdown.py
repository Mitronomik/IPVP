"""Exploratory counts and breakdown by initial lamp, without any further optimization."""
from pathlib import Path
import sys
import numpy as np
from cohort import ROOT,POOL
from metrics import read,write,inspect,responses

def generate(dest):
    rows=[]
    for info in POOL:
        seed=info['seed']
        v=read(ROOT/f'results/value_{seed}.zip')[1]
        d=read(ROOT/f'artifacts/trial_{seed}.zip')[1]
        dup=(v['board'][:,:,:,None]==v['board'][:,:,None,:]).all(4).sum(3)>1
        data=info.copy()
        for tag,flag in [('blocked',dup),('available',~dup)]:
            for k in (0,1):
                mask=flag&(v['y']==k)
                assert mask.sum()==256
                data[f'{tag}_buy_y{k}']=int(v['buy'][mask].sum())
        table=responses(d['board'])
        q=inspect(table,d['active'])
        for key in ('identified','refuse','wrong','ambiguous','guess','unnecessary','lucky'):
            data['total_'+key]=int(q[key].sum())
        data['fork_identified']=int(q['identified'][:128].sum())
        data['fork_all_four']=int(q['identified'][:128].all(1).sum())
        data['alias_refuse']=int(q['refuse'][256:][table[256:].sum(2)==0].sum())
        data['corrupt_count']=int(d['fault'].sum()*4)
        data['corrupt_wrong']=int(inspect(table,d['noise'])['wrong'][d['fault']].sum())
        rows.append(data)
    write(dest/'counts.csv',rows)
if __name__=='__main__':
    generate(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
