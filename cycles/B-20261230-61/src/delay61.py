"""Descriptive intervention on the same recorded histories. No training."""
from run61 import STORE,HOLD,read,net,load_models,np
from score61 import OUT,pd,groupdata

reader = load_models()['reader']
raw = pd.read_csv(OUT/'episodes.csv.gz')
lines,details = [],[]
for seed in HOLD:
    d = groupdata(read(STORE/f'decisions_{seed}.zip')[1],'delay64')
    slots = d['slots'].repeat(2,0)
    cmd = d['commands']
    query = d['query'].repeat(2)
    sub = raw[(raw.seed==seed)&(raw.group=='delay64')].sort_values('episode')
    trials = sub[['a_code','b_code']].to_numpy()>0
    idx = np.arange(len(cmd))
    active = slots==query[:,None]
    n = active.sum(1)
    assert active[:,9:].sum()==0 and set(n)<={2,3,4}
    rng = np.random.default_rng([seed,619])
    sample = rng.random((len(cmd)//2,64)).argsort(1).repeat(2,0)
    saved = {}
    for kind,t in [('prefix',length) for length in (9,*range(12,65,4))]+[
                   ('last',12),('address',0),('random',0)]:
        logits = np.empty((len(cmd),2))
        states = np.empty((len(cmd),24))
        for size in (2,3,4):
            rows = idx[n==size]
            if not len(rows):
                continue
            if kind=='prefix':
                col = np.arange(t)
            elif kind=='last':
                col = np.arange(64-t,64)
            elif kind=='address':
                col = np.where(active[rows])[1].reshape(len(rows),size)
            else:
                col = np.sort(sample[rows,:size],axis=1)
            key = rows[:,None],col
            x = net.encode(slots[key],cmd[key],query[rows])
            logits[rows],states[rows],_ = net.forward(x,reader)
        a = logits.argmax(1)
        if t==64:
            np.testing.assert_array_equal(a,d['policy'])
        ok = trials[idx,a]
        dist = np.linalg.norm(states[::2]-states[1::2],axis=1)
        joint = ok[::2]&ok[1::2]
        flip = a[::2]!=a[1::2]
        lines.append(dict(seed=seed,kind=kind,length=t,accuracy=ok.mean(),correct=ok.sum(),
            joint=joint.mean(),both=joint.sum(),switch=flip.mean(),distance=dist.mean()))
        saved[kind+str(t)] = a
        details.append(pd.DataFrame(dict(seed=seed,kind=kind,length=t,context=np.arange(len(dist)),
                  distance=dist,decision0=a[::2],decision1=a[1::2],both=joint.astype(int))))
    assert np.array_equal(saved['last12'][::2],saved['last12'][1::2])
pd.concat(details,ignore_index=True).to_csv(OUT/'delay_pairs.csv.gz',index=False,
                                           compression=dict(method='gzip',mtime=0))
frame = pd.DataFrame(lines)
frame.to_csv(OUT/'delay_lines.csv',index=False)
means = frame.groupby(['kind','length'],sort=False).agg(lines=('seed','size'),hits=('correct','sum'),
    both=('both','sum'),accuracy=('accuracy','mean'),joint=('joint','mean'),
    switch=('switch','mean'),distance=('distance','mean')).reset_index()
means.to_csv(OUT/'delay.csv',index=False)
print(means.round(6).to_string(index=False))
