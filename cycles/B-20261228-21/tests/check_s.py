"""Recompute the selected group, mechanism readout, shuffle and final accuracy."""
import hashlib,io,zipfile,csv
from pathlib import Path
import numpy as np

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def array(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)

with open('audit/cohort.csv') as f:
    seeds=[r['seed'] for r in csv.DictReader(f)]
with open('results/natural.csv') as f:
    rows={r['seed']:r for r in csv.DictReader(f)}
for tag in ['natural','natural_replay']:
    lines=Path('audit/'+tag+'.log').read_text().splitlines()
    assert sorted(int(x.split()[0]) for x in lines)==list(range(24))
    for line in lines:
        idx,s,op,status,prev,digest=line.split()
        assert seeds[int(idx)]==s and op==('fit' if tag=='natural' else 'verify') and status=='OK'
        assert prev==sha('artifacts/run_'+s+'.zip')
        assert digest==sha('artifacts/natural_'+s+'.zip')
for s in seeds:
    with zipfile.ZipFile('artifacts/natural_'+s+'.zip') as z:
        assert z.testzip() is None
        a={k[:-4]:array(z,k[:-4]) for k in z.namelist() if k.endswith('.npy')}
    with zipfile.ZipFile('artifacts/run_'+s+'.zip') as z:
        w,b,v,t=[array(z,'reader_'+key) for key in ['w','b','v','a']]
        q,h,g,u=[array(z,'choice_'+key) for key in ['w','b','v','a']]
    ix=np.arange(256)
    value=np.tanh((2*np.sort(a['p'],axis=2)-1)@q+h)@g+u
    act=np.where(value.max(1,keepdims=True)-value<=1.e-12,a['lottery'],-1.).argmax(1)
    assert np.array_equal(act,a['button'])
    selected=a['p'][ix,act]
    assert np.array_equal(np.argsort(selected,kind='stable')[:,-3:],a['triple'])
    vals=np.stack([a['readings'][:,ix,:32,a['triple'][:,j]].transpose(1,0,2) for j in range(3)],-1)
    shuffled=np.empty_like(vals)
    for k in range(3):
        shuffled[:,:,:,k]=np.take_along_axis(vals[:,:,:,k],a['mix'][None,:,:,k],axis=2)
    assert np.all(vals.sum(2)==shuffled.sum(2))
    emission=np.exp(a['model_emission'])
    emission/=emission.sum(1,keepdims=True)
    label=np.argmax(emission[:,0]+emission[:,7])
    for key,x in [('prob',vals),('scrambled',shuffled)]:
        code=x.astype(int)@np.array([1,2,4])
        freq=np.stack([(code==j).mean(2) for j in range(8)],-1)
        z=np.tanh((4*freq-.5)@a['model_w']+a['model_b'])@a['model_v']+a['model_a']
        predicted=1/(1+np.exp((1-2*label)*z))
        np.testing.assert_allclose(predicted,a[key],atol=1.e-12,rtol=0)
    weights=np.tanh((2*selected[...,None]-1)@w+b)@v+t
    vote=(weights[None,:,None,:]*(a['readings'][:,:,32:]*2.-1)).sum(-1)
    assert np.array_equal(a['answer'],np.where(vote==0,a['coin'][None,:,None],vote>0))
    good=a['answer']==a['y'][None,:,32:]
    correct=(a['prob']>.5)==np.array([True,False])[:,None]
    mixed=((a['scrambled']>.5)==np.array([True,False])[:,None]).mean()
    ok=((a['line']==act[:,None]).sum(1)==3).mean()
    combined=(good&correct[:,:,None]).mean()
    passed=correct.mean()>=.85 and correct.mean(1).min()>=.8 and correct.mean()-mixed>=.25 and ok>=.8 and good.mean()>=.8 and combined>=.75
    assert int(passed)==int(rows[s]['passed'])
    for k,num in dict(accuracy=correct.mean(),scrambled=mixed,joint=combined,state=good.mean(),button=ok).items():
        assert abs(num-float(rows[s][k]))<1.e-12
    print(s,'21S OK',flush=True)
