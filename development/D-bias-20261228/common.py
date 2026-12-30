"""Bindings to the fixed base agents, and series-local data helpers."""
import hashlib
from pathlib import Path
import numpy as np
import sys
RAW=Path('raw')
OLD=Path(__file__).resolve().parent.parent/'D-blindspot-20261228'
if not OLD.exists():OLD=OLD.parent/'blindspot'
BIND={'model.py':'681211d8ec3d62b2bad84d13ecc8bfa532247ddd141aa647387095434364474a',
      'world.py':'e22a426e87c393951d1288965ea384a138f844b64ae88fd8e7d34edd3f39ab12',
      'raw/net_11.npz':'4811d4fc2f8d2ca4d73d54b0015224bc3437b300d70721142e2b1b6d51a4722e',
      'raw/net_23.npz':'ce34738990de7d6bb98496a0eba60b766a9fda0b4697c7a9a4843a42ab791969',
      'raw/net_37.npz':'62596f4c9781eced76503d8da835126c413d3dfb692bfe8de258f8372a6e7148'}
for path,digest in BIND.items():
    if hashlib.sha256((OLD/path).read_bytes()).hexdigest()!=digest:raise ValueError(path)
sys.path.insert(0,str(OLD))
import model,world
assert Path(model.__file__).resolve()==OLD/'model.py'
assert Path(world.__file__).resolve()==OLD/'world.py'
SEEDS=model.SEEDS
def fixed(s):
    with np.load(OLD/f'raw/net_{s}.npz') as z:return [z[f'w{i}'] for i in range(6)]
def save(key,**kwargs):
    with (RAW/(key+'.npz')).open('xb') as f:np.savez_compressed(f,**kwargs)
def load(key):
    with np.load(RAW/(key+'.npz')) as z:return dict(z)
def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()
