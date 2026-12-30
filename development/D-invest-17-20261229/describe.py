"""Descriptive decoding of frozen tables and final parent compatibility. No search."""
from learn import *
import json,gzip
with gzip.open('raw/rational.json.gz','rt') as f:proof=json.load(f)
wait=[];lineage=[]
for key,z in proof.items():
    for ch,values in enumerate(z['params']['gaps']):
        for code,val in enumerate(values):
            recent,older=divmod(code,10)
            if recent==9 and older!=9:continue
            wait.append(dict(net=key,channel='sealed' if ch else 'open',recent='none' if recent==9 else recent,
                      older='none' if older==9 else older,interval=val if val<=33 else 'never'))
    if key[0]!='B':continue
    part=read('learn'+key+'_3')
    i=part['rank'][3,0]
    child=part['genes'][3,i]
    assert np.array_equal(child,read('final'+key)['genes'])
    for j in part['elite'][2]:
        par=part['genes'][2,j]
        mismatch=np.count_nonzero(par!=child)
        lineage.append(dict(net=key,winner_row=i,operator='mutation' if i<40 else 'crossover',
                     child=' '.join(map(str,child)),parent_row=j,parent=' '.join(map(str,par)),mismatches=mismatch,
                     compatible_single_mutation=i<40 and mismatch<=1))
assert [int(r['parent_row']) for r in lineage if r['net']=='B389' and r['compatible_single_mutation']]==[61]
write('intervals',wait);write('parents',lineage)
