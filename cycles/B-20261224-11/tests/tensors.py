"""One digest per saved parameter, plus independent training-accounting checks."""
from pathlib import Path
import numpy as np
import csv,hashlib,io,json,zipfile
def read(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def collect():
    records=[]
    n=0
    for series,path in [('base',Path('.')),('method',Path('method')),('confirm',Path('confirm'))]:
        for f in sorted((path/'artifacts').glob('learn_*.zip')):
            with zipfile.ZipFile(f) as z:
                m=json.loads(z.read('metadata.json'))
                stimuli=read(z,'stimuli');act=read(z,'actions');pay=read(z,'terminal')
                assert stimuli.shape==(2400,192)
                truth=stimuli%2
                fee=np.take([1,4,8,12],stimuli//256)
                for k,arm in enumerate(m['arms']):
                    n+=1
                    primary=act[k]%4
                    response=act[k]//4
                    q=primary==2
                    assert (primary<=2).all() and (response<=1).all()
                    assert (q|(response==primary)).all()
                    assert arm!='P' or not q.any()
                    expected=20*(truth==response)-(fee*q if arm in ('C','E','V') else 0)
                    assert np.array_equal(pay[k],expected)
                    for step in (0,1200,2400):
                        for param in ('W','b','U','u','V','v'):
                            key=f'{arm}/{step}/{param}.npy'
                            raw=z.read(key)
                            if step==0:assert raw==z.read(f"{m['arms'][0]}/0/{param}.npy")
                            if arm=='P' and param in ('V','v'):
                                assert np.array_equal(read(z,key[:-4])[...,2],read(z,'P/0/'+param)[...,2])
                            records.append([series,m['seed'],arm,step,param,str(f),key,hashlib.sha256(raw).hexdigest()])
    assert n==127 and len(records)==n*18
    with open('audit/weights.csv','w',newline='') as file:
        w=csv.writer(file,lineterminator='\n')
        w.writerow(['series','seed','arm','step','tensor','archive','member','sha256_npy'])
        w.writerows(records)
    print(n,'trainings;',n*2400*192,'training episodes;',len(records),'tensors')
if __name__=='__main__':collect()
