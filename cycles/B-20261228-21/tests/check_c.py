"""Reproduce the 21C fault assignments and rule calculation, without simulator imports."""
import numpy as np
from pathlib import Path
import hashlib,csv,io,zipfile

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def select(p,keys):
    with zipfile.ZipFile(p) as z:
        return [np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False) for k in keys]

with open('audit/cohort.csv') as f:
    seeds=[r['seed'] for r in csv.DictReader(f)]
with open('results/coupling.csv') as f:
    scores={r['seed']:r for r in csv.DictReader(f)}
for tag in ['coupling','coupling_replay']:
    lines=Path('audit/'+tag+'.log').read_text().splitlines()
    assert sorted(int(x.split()[0]) for x in lines)==list(range(24))
    for line in lines:
        idx,s,op,status,prev,digest=line.split()
        assert seeds[int(idx)]==s and op==('fit' if tag=='coupling' else 'verify') and status=='OK'
        assert prev==sha('artifacts/more_'+s+'.zip')
        assert digest==sha('artifacts/coupling_'+s+'.zip')
for s in seeds:
    src='artifacts/coupling_'+s+'.zip'
    chosen,triple,group,alarm,y,faults,noise,before,after,answer,coin=select(src,
        ['chosen','triple','actual','alarm','y','faults','noise','before','after','answer','coin'])
    line,lottery,p,port=select('artifacts/more_'+s+'.zip',
        ['common_line','common_sensor_lottery','common_p','common_ports'])
    w,b,v,intercept=select('artifacts/run_'+s+'.zip',['reader_w','reader_b','reader_v','reader_a'])
    ix=np.arange(256)
    assert np.array_equal(chosen,port[2,0])
    assert np.array_equal(alarm,((p[2]>.7).sum(2)>1).any(1))
    response=p[2,ix,chosen]
    weights=np.tanh((response[...,None]*2-1)@w+b)@v+intercept[0]
    assert np.all(group.sum(1)==3)
    assert np.all((line==line[ix,group.argmax(1)][:,None])==group)
    for k,label in enumerate(['common','joint_reset','single_reset']):
        linked=line==chosen[:,None]
        natural=faults.copy()
        if k==0:
            for i in ix:
                natural[i][:,group[i]]=faults[i,:,group[i].argmax()][:,None]
        if k==2:
            best=np.where(linked,lottery,-1).argmax(1)
            linked=linked&(np.arange(6)[None,:]==best[:,None])
        mask=np.broadcast_to((line>=0)[:,None,:],natural.shape)
        raw=y[:,:,None]^noise
        assert np.array_equal((raw^natural)[mask],before[k][mask])
        assert np.array_equal((raw^(natural&~linked[:,None,:]))[mask],after[k][mask])
        assert np.array_equal(before[k][~mask],after[k][~mask])
        val=(weights[:,None,:]*(after[k]*2.-1)).sum(2)
        assert np.array_equal(answer[k],np.where(val==0,coin[:,None],val>0))
        votes=np.stack([before[k,ix,:,triple[:,j]] for j in range(3)])
        agreement=((votes[0]==votes[1]).mean(1)+(votes[0]==votes[2]).mean(1)+(votes[1]==votes[2]).mean(1))/3
        assert np.isclose((agreement>.6).mean(),float(scores[s][label+'_rule']))
        assert np.isclose((answer[k]==y).mean(),float(scores[s][label+'_accuracy']))
    assert float(scores[s]['network_balanced'])==.5
    print(s,'21C OK',flush=True)
