"""New nested calibration histories for the frozen decision networks."""
from run42 import ROOT,N,agent,read,save,same,COHORT,read_one,np,sys,hashlib
LENGTHS=[12,48,192,768]

def experiment(seed,belief,policy):
    rng=np.random.default_rng([seed,423])
    slot=rng.integers(2,size=N,dtype='int8')
    invert=rng.random(N)<.5
    truth=rng.random(N)<.60
    current=rng.random((N,2))
    # Counts of fresh, disjoint extensions. Each channel has its own past cases.
    steps=np.diff([0]+LENGTHS)
    past_true=rng.binomial(steps[:,None,None],.60,size=(4,N,2))
    data=dict(slot=slot,invert=invert,truth=truth,past_true=past_true)
    price=np.full(N,.04)
    for name in ['ind','absent']:
        good=(slot[:,None]==np.arange(2))&(name=='ind')
        yes=np.where(good,.86,.572)
        no=np.where(good,.14,.572)
        yes=np.where(invert[:,None],1-yes,yes)
        no=np.where(invert[:,None],1-no,no)
        signal=(current<np.where(truth[:,None],yes,no)).astype('int8')
        positive=rng.binomial(past_true,yes)
        negative=rng.binomial(steps[:,None,None]-past_true,no)
        count=np.stack([steps[:,None,None]-past_true-negative,negative,
                        past_true-positive,positive],axis=-1).cumsum(axis=0)
        exact=np.stack([.4*(1-no),.4*no,.6*(1-yes),.6*yes],axis=-1)
        p=count[1]/48
        t=p[:,:,2]+p[:,:,3]
        o=p[:,:,1]+p[:,:,3]
        product=np.stack([(1-t)*(1-o),(1-t)*o,t*(1-o),t*o],axis=-1)
        records=[]
        for cases in [*count,exact,product]:
            x=agent.past(cases)
            values=agent.valuation(policy,x,price)[0]
            action=values.argmax(1).astype('int8')
            bit=read_one(action,signal)
            records.append(dict(action=action,prior=agent.prior(belief,x),
                    after=agent.posterior(belief,x,action,bit),values=values))
        data[name+'_counts']=count.astype('int16')
        data[name+'_bits']=signal
        for key in records[0]:
            data[name+'_'+key]=np.stack([v[key] for v in records])
    return data

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('collect','replay')
    for row in COHORT:
        seed=int(row['seed'])
        parent=ROOT/f'artifacts/confirm_{seed}.zip'
        _,weights=read(parent)
        net=lambda tag:{k[len(tag):]:v for k,v in weights.items() if k.startswith(tag)}
        meta=dict(row=row,order=LENGTHS+['exact','product48'],
                  parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
        d=experiment(seed,net('belief_'),net('policy_'))
        path=ROOT/f'artifacts/history_{seed}.zip'
        if mode=='collect':
            save(path,meta,d)
        h,data=read(path)
        assert meta==h
        same(d,data)
        print(f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}',flush=True)
