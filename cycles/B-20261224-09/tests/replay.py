"""Re-fit from saved sensor bytes. Compare every array, including the trajectories."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pause import *
def verify(i):
    g=seed_for(i)
    def check(z,name,data):
        assert z.testzip() is None
        m=json.loads(z.read('metadata.json'))
        assert (m['index'],m['seed'],m['status'],m['external_reward'])==(i,g,'complete',0)
        assert sorted(z.namelist())==sorted(['metadata.json']+[k+'.npy' for k in data])
        for k,v in data.items():
            ref=get(z,k)
            assert v.shape==ref.shape and v.dtype==ref.dtype and v.tobytes()==ref.tobytes(),(i,name,k)
        return m
    path=Path(f'artifacts/learn_{g}.zip')
    with zipfile.ZipFile(path) as z:
        records={k:get(z,k) for k in ('stream','passive')}
        for rec in [records['stream'].transpose(1,0,2).reshape(16,-1),records['passive']]:
            cmd=(rec[4:6]-4)%16
            assert np.array_equal(cmd[0]//8,cmd[1]//8)
        out,digest=train(i,records)
        assert digest==check(z,'learn',out)['order_sha256']
    net,plan=restore(path,i)
    trial=Path(f'artifacts/trial_{g}.zip')
    with zipfile.ZipFile(trial) as z,zipfile.ZipFile(f'artifacts/pause_{g}.zip') as r:
        check(z,'trial',experiment(i,net,plan))
        assert check(r,'pause',resume(net,z))['source']==hashlib.sha256(trial.read_bytes()).hexdigest()
    print(i,g,'identical training, trajectories, controls, delays',flush=True)
if __name__=='__main__':verify(int(sys.argv[1]))
