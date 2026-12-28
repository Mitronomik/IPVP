"""Publish the visible sequence of the learned decisions; exclude unrequested future draws."""
from pathlib import Path
import numpy as np
import sys
from family34 import ROWS,ROOT,read,write
from stop34 import KINDS,FILE,evaluate,ACTIVE

def main(dest):
    meta,d=read(FILE)
    models=[{k:d[f'net{j}_{k}'] for k in ('mean','sd','w','v','b','c')} for j in range(4)]
    stage,action=d['decisions'][0]
    rows=[]
    for i,r in enumerate(ROWS):
        for t in range(24):
            index=24*i+t
            for j in range(stage[index]+1):
                x=d['evidence'][index,j]
                scores=evaluate(models[j],x[None])[0]
                picked=int(np.argmax(scores))
                if j==stage[index]: assert picked<3 and [0,2,3][picked]==action[index]
                else: assert picked==3
                rows.append(dict(**r,mode=KINDS[t%3],rep=t//3,active=ACTIVE[j],
                     linear_size=x[0],linear_share=x[1],linear_action=x[2],linear_context=x[3],
                     square_size=x[4],square_share=x[5],square_action=x[6],square_context=x[7],
                     keep=scores[0],linear=scores[1],square=scores[2],
                     collect=scores[3] if j<3 else '',decision=['keep','linear','square','collect'][picked]))
    write(dest/'trajectory.csv',rows)
if __name__=='__main__': main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
