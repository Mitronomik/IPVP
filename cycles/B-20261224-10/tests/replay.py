"""Reproduce all training and counterfactuals from recorded bytes and source weights."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from world import *
def verify(i):
    g=seed(i)
    def check(z,out):
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert (meta['index'],meta['seed'],meta['external_reward'],meta['status'])==(i,g,0,'complete')
        assert sorted(z.namelist())==sorted(['metadata.json']+[k+'.npy' for k in out])
        for k,v in out.items():
            ref=get(z,k)
            assert v.dtype==ref.dtype and v.shape==ref.shape and v.tobytes()==ref.tobytes(),(i,k)
        return meta
    path=Path(f'artifacts/learn_{g}.zip')
    with zipfile.ZipFile(path) as z:
        data=train(i,get(z,'records'))
        assert check(z,data)['sha256']==hashlib.sha256(source(i).read_bytes()).hexdigest()
    with zipfile.ZipFile(f'artifacts/test_{g}.zip') as z:
        check(z,simulate(i,*load_fit(path,i)))
    print(i,g,'identical training records, weights, states, forecasts and choices',flush=True)
if __name__=='__main__':verify(int(sys.argv[1]))
