"""Per-run digests of the individual weight arrays and one unselected trace."""
from pathlib import Path
import numpy as np
from hashlib import sha256
import zipfile,csv,io,json
from collections import Counter

def write(file,data):
    with open(file,'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        out.writeheader();out.writerows(data)
def scan():
    checks=[];trace=[];totals=Counter()
    for i in range(16):
        seed=7100000+101*i
        for path in [Path(f'artifacts/train_{seed}.zip'),Path(f'artifacts/life_{seed}.zip'),Path(f'followup/artifacts/paired_{seed}.zip')]:
            with zipfile.ZipFile(path) as z:
                assert z.testzip() is None
                meta=json.loads(z.read('metadata.json'))
                assert meta['index']==i and meta['seed']==seed and meta['status']=='complete'
                for k in sorted(z.namelist()):
                    if k.startswith(('mem/','head/')):
                        checks.append(dict(index=i,archive=str(path),weight=k,sha256=sha256(z.read(k)).hexdigest()))
                if not path.name.startswith('life_'):continue
                read=lambda k:np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
                log=read('active/log');noise=read('env/noise')
                seen=set()
                for j,(act,rec) in enumerate(log.transpose(0,2,1)):
                    totals['reads']+=int((act!=0).sum())
                    for b in np.flatnonzero(act):
                        key=(b,act[b]-1,int(rec[b])%2)
                        kind='noise' if noise[key[:2]] else ('repeat' if key in seen else 'first')
                        seen.add(key);totals[kind]+=1
                        if i==0 and b==0:trace.append(dict(step=j+1,source=int(act[b]),angle=int(rec[b])%4,
                                  reading=int(rec[b])//4,assessment_after_run=kind,external_reward=0))
                assert read('external_reward').sum()==0
    assert totals['reads']==totals['first']+totals['repeat']+totals['noise']
    assert len(checks)==16*3*10
    write('audit/weights.csv',checks);write('results/first-world.csv',trace)
    print(dict(totals))
if __name__=='__main__':scan()
