"""Count discrepancies between the physical default and the frozen habitual action, once per scene."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run31 import ROWS,parent,simulate,E

for i,r in enumerate(ROWS):
    arm,world,*_=parent(i)
    n=0
    for rep in range(8):
        _,_,a,t,_,o,*_=simulate(r['seed']+20000000,rep,False,'L',arm,world)
        n+=np.sum((t-o['condition']*o['shift'])%3!=a)
    print(r['seed'],int(n),8*E)
