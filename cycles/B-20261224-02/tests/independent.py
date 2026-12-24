"""Rescore persisted networks without importing any associated training code."""
import io,json,zipfile,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'B-20261224'/'tests'))
import audit as old

def arr(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def weights(z,prefix=''):
    keys='W b U u F f V v R t'.split()
    return {k:arr(z,prefix+'weights/'+k).astype(float) for k in keys}
def check_r():
    errors=[]
    for f in sorted(Path('artifacts').glob('b*.zip')):
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None
            meta=json.loads(z.read('metadata.json'));p=weights(z)
            x=arr(z,'episodes')
            assert x.shape==(2400,256) and x.dtype==np.uint32
            s,g=old.box(p) if meta['task']=='b0' else old.b5(p,False)
            a=meta['metrics']
            errors.append(max(abs(s-a['accuracy']),abs(g-a['gain'])))
            print(f.stem,'abs error',errors[-1],flush=True)
    print('R models',len(errors),'max abs error',max(errors))
    assert len(errors)==32 and max(errors)<1e-5
