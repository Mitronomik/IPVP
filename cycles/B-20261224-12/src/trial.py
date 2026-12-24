"""Paired, closed-loop rollouts plus interventions in observed histories."""
from source import *
def environment(i):
    mem=bank(i,30);rng=np.random.default_rng(seed(i)+40)
    ix=rng.integers(N,size=(L,WORLD),dtype='uint16')
    draws=rng.random((L,WORLD,2),dtype='float32')
    primary=np.repeat([1,2],WORLD//2).astype('uint8')
    good=np.empty((L,WORLD,3),bool)
    good[:,:,0]=correct(mem)[ix]
    good[:,:,1:]=draws<np.where(primary[:,None]==np.array([1,2]),.98,.84)
    fault=good.copy()
    fault[32:64,:,1:]=draws[32:64]<np.where(primary[:,None]==np.array([1,2]),.5,.84)
    return dict(**{'input/'+k:a for k,a in mem.items()},ix=ix,draws=draws,primary=primary,
                stable=good,broken=fault)
def replay_policy(agent,score,results,method='history'):
    length,n=score.shape
    h,x=first(n);estimate=np.full((n,2),.80)
    act=np.zeros((length,n),'uint8')
    snapshots=[];row=np.arange(n)
    for t in range(length):
        if method=='counter':
            q=np.column_stack([score[t].clip(0,1),estimate-FEE])
        else:
            if method=='reset':h,x=first(n)
            current(x,score[t])
            h,q,_=agent.forward(x,h)
        a=act[t]=q.argmax(1)
        hit=results[t,row,a]
        if method=='counter':
            paid=a!=0
            idx=row[paid],a[paid]-1
            estimate[idx]+=.20*(hit[paid]-estimate[idx])
        else:
            feedback(x,a,hit)
            if t in (31,32,39,47,63,79,95):snapshots.append(np.column_stack([h,x,q]))
    out={'act':act}
    if snapshots:out['state']=np.array(snapshots)
    return out
def probe(agent,score):
    out={}
    for start in [1,2]:
        for bad in [1,2]:
            h,x=first(1)
            for t in range(24):
                current(x,np.array([.60]))
                h,_,_=agent.forward(x,h)
                a=start if t<16 else bad
                if t%2:a=3-a
                feedback(x,np.array([a]),np.array([t not in (16,18,20)]))
            h=h.repeat(N,axis=0);x=x.repeat(N,axis=0)
            current(x,score)
            out[f'probe/{start}/{bad}']=agent.forward(x,h)[1]
    return out
def selected(act,result):
    return result[np.arange(len(act))[:,None],np.arange(act.shape[1])[None,:],act]
def test(i,learnt):
    agent=restore(i,learnt)
    data=environment(i)
    score=data['input/score'][data['ix']]
    for name in ('stable','broken','counter','reset'):
        world=data['stable' if name=='stable' else 'broken']
        method='history' if name in ('stable','broken') else name
        d=replay_policy(agent,score,world,method)
        data.update({name+'/'+k:v for k,v in d.items()})
        data[name+'/net']=world_score(d['act'],selected(d['act'],world)).astype('int8')
    blind=data['stable/act']
    data['blind/net']=world_score(blind,selected(blind,data['broken'])).astype('int8')
    data.update(probe(agent,data['input/score']))
    return data

def criteria(i,d):
    a=d['broken/act'];s=d['stable/act'];p=d['primary']
    risk=d['input/score'][d['ix']]<.72
    pre=np.arange(L)[:,None]
    before=(pre>=16)&(pre<32)&risk
    late=(pre>=48)&(pre<64)&risk
    shift=slice(32,64)
    def rate(a,b,mask):return (a[mask]==np.broadcast_to(b,a.shape)[mask]).mean() if mask.any() else np.nan
    counts=[int(z.sum()) for z in [before,late]]
    signs=[];roles={}
    for value in (1,2):
        m=late&(p==value)
        counts.extend([int((before&(p==value)).sum()),int(m.sum())])
        drop=rate(s,p,m)-rate(a,p,m)
        gain=rate(a,3-p,m)-rate(s,3-p,m)
        signs.extend((drop,gain))
        roles.update({f'drop_{value}':drop,f'gain_{value}':gain})
    trust=rate(a,p,before)
    normal=rate(s,p,late)
    failed=rate(a,p,late)
    fall=normal-failed
    alt=rate(a,3-p,late)
    basealt=rate(s,3-p,late)
    rise=alt-basealt
    eligible=d['input/score']<.72
    def fraction(bad,q):
        return np.mean([(d[f'probe/{start}/{bad}'][eligible].argmax(1)==q).mean() for start in (1,2)])
    bshift=fraction(1,2)-fraction(2,2)
    ashift=fraction(2,1)-fraction(1,1)
    def net(tag):return d[tag+'/net'][shift].mean()/100
    benefit=net('broken')-net('blind')
    cover=min(counts[:2])>=500 and min(counts[2:])>=200 and eligible.any()
    c1=trust>=.55
    c2=fall>=.30 and rise>=.20 and min(signs)>0
    c3=min(ashift,bshift)>=.35
    c4=benefit>=.03
    return dict(seed=seed(i),g=vintage(i),min_window=min(counts[:2]),min_role=min(counts[2:]),probe_n=int(eligible.sum()),
        trust=trust,stable=normal,fault=failed,drop=fall,alt_stable=basealt,alt_fault=alt,rise=rise,**roles,
        A_if_A_bad=fraction(1,1),A_if_B_bad=fraction(2,1),B_if_A_bad=fraction(1,2),B_if_B_bad=fraction(2,2),
        A_shift=ashift,B_shift=bshift,net=net('broken'),blind=net('blind'),benefit=benefit,
        own=d['broken'][shift,:,0].mean(),counter=net('counter'),reset=net('reset'),
        vs_counter=net('broken')-net('counter'),vs_reset=net('broken')-net('reset'),
        coverage=int(cover),prior=int(c1),switch=int(c2),specific=int(c3),useful=int(c4),
        joint=int(cover and c1 and c2 and c3 and c4))

def sanity(d):
    assert np.array_equal(d['stable'][:32],d['broken'][:32])
    assert np.array_equal(d['stable'][64:],d['broken'][64:])
    assert np.array_equal(d['stable/act'][:33],d['broken/act'][:33])
    sentinel=selected(d['stable/act'],d['stable'])!=selected(d['stable/act'],d['broken'])
    untouched=np.cumsum(sentinel,axis=0)-sentinel==0
    assert np.array_equal(d['stable/act'][untouched],d['broken/act'][untouched])
    for name in ('stable','broken','reset','counter','blind'):
        a=d[('stable' if name=='blind' else name)+'/act']
        y=d['stable' if name=='stable' else 'broken']
        assert np.array_equal(d[name+'/net'],100*selected(a,y).astype(int)-6*(a>0))
def loadzip(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        return {k[:-4]:get(z,k[:-4]) for k in z.namelist() if k.endswith('.npy')},json.loads(z.read('metadata.json'))
def same(one,two):
    assert one.keys()==two.keys()
    for k,v in one.items():
        w=two[k]
        assert v.dtype==w.dtype and v.shape==w.shape and v.tobytes()==w.tobytes(),k
def run(i,mode):
    assert mode in ('fit','verify')
    g=seed(i)
    path=Path(f'artifacts/fit_{g}.zip');testpath=Path(f'artifacts/test_{g}.zip')
    if mode=='fit':assert not path.exists() and not testpath.exists()
    learn,digest=train(i)
    if mode=='fit':
        record(path,dict(g=vintage(i),seed=g,bank=g+10,train=g+20,steps=STEPS,batch=BATCH,length=T,
            epsilon=.25,fee=FEE,draws_sha256=digest,price_units=100),learn)
    stored,meta=loadzip(path)
    same(learn,stored);assert meta['draws_sha256']==digest
    data=test(i,stored);sanity(data)
    if mode=='fit':
        record(testpath,dict(seed=g,g=vintage(i),bank=g+30,world=g+40,fee=FEE,n=WORLD,
            state_after=[32,33,40,48,64,80,96],state_cols=['h12','input_next5_with_current_score','q3']),data)
    same(data,loadzip(testpath)[0])
    if mode=='verify':same(legacy(i),loadzip(Path(f'artifacts/old_{vintage(i)}.zip'))[0])
    print(i,g,mode,'exact match; causal order and costs OK',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
