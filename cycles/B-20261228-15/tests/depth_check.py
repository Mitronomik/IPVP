import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from depth import *
for L in (1,6):
    acts=np.array(list(itertools.product(range(-1,4),repeat=L)),dtype='int8')
    code=capsule(acts).astype('uint16')
    assert np.unique(code).size==5**L
    assert np.array_equal((code.astype(int)[:,None]//(5**np.arange(L)))%5-1,acts)
    print(L,len(code),'sequences encoded without collision')
