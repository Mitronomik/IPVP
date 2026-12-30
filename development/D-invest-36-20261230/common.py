"""Imports are pinned to D35 and the old D34 environment. Run from this directory."""
from pathlib import Path
import hashlib,sys,itertools
import numpy as np
B35=Path('../D-invest-35-20261230')
if not B35.is_dir(): B35=Path('../invest35')
for line in Path('D35.sha256').read_text().splitlines():
    digest,name=line.split('  ')
    assert hashlib.sha256((B35/name).read_bytes()).hexdigest()==digest,name
sys.path.insert(0,str(B35.resolve()))
import test35 as prev
from link34 import base,rotated,old,PERM,SEEDS,T,save,read,rows,write,check,token
BLOCKS=range(2101,2113)
PANELS=prev.PANELS
STAGES=(360,480)
ARMS=('D36','D35')
MODES=('all','free','P','all_reset','all_masked','free_reset','free_masked')
def prior(seed):
    with np.load(B35/'raw'/f'fit{seed}.npz') as f:return dict(f)
