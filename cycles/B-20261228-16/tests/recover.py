"""One-off recovery audit, only creates the missing exam on an incomplete checkout."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from exam import *
for i in range(5):
    g=seeds(i)[0]
    a=ROOT/f'artifacts/fit_{g}.zip';b=ROOT/f'artifacts/exam_{g}.zip'
    ha,u=read(a);mb,d=check(i,u)
    if not b.exists():
        assert i==4
        save(b,mb,d)
    hb,v=read(b);assert mb==hb;same(d,v)
    print(i,g,'fit OK',ha['stream'],ha['visible'])
