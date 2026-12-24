"""Reproduce the noise, training, weights and all controlled choices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from task import *
def verify(i):
    g=seed(i)
    def check(z,out):
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert (meta['index'],meta['seed'],meta['status'])==(i,g,'complete')
        assert sorted(z.namelist())==sorted(['metadata.json']+[k+'.npy' for k in out])
        for k,v in out.items():
            ref=get(z,k)
            assert v.dtype==ref.dtype and v.shape==ref.shape and v.tobytes()==ref.tobytes(),(i,k)
        return meta
    with zipfile.ZipFile(f'artifacts/learn_{g}.zip') as z,zipfile.ZipFile(f'artifacts/trial_{g}.zip') as t:
        out,digest=fit(i,get(z,'stimuli'))
        assert check(z,out)['noise_coins_sha256']==digest
        check(t,trial(i,z))
    print(i,g,'identical inputs, noise, exploration, weights, actions, terminal balances and states',flush=True)
if __name__=='__main__':verify(int(sys.argv[1]))
