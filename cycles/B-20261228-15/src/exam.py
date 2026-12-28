"""Frozen examinations. Never call fit or update from an examination."""
from apparatus import *
CONDITIONS=[('repeat',6),('free',6),('short',3)]
def compare(p):
    assert p.shape==(N,2)
    a=p[:,0]<=.25;b=p[:,1]>=.75
    return dict(correct_clean=a.mean(),correct_bias=b.mean(),joint=(a&b).mean(),
       wrong_clean=(p[:,0]>=.75).mean(),wrong_bias=(p[:,1]<=.25).mean(),
       unsure=((p>.25)&(p<.75)).mean(),p_clean=p[:,0].mean(),p_bias=p[:,1].mean(),
       forced=((p>=.5)==np.arange(2)).mean(),brier=((p-np.arange(2))**2).mean())
def recovered_key(rng,key):
    # A non-neural calibration from single links. A reversal is observable via the mark.
    cue,cards,goal=panel(rng,256,1,key,'short')
    button=rng.integers(3,size=256);opened=rng.random(256)>=.2
    x=rng.uniform(-2,2,256);bias=rng.integers(2,size=256)
    raw=observe(x,bias,opened&(button==goal[:,0]),np.zeros(256,bool))
    turned=(raw[:,3]-raw[:,2])<0
    chosen=cards[np.arange(256),0,button]
    table=np.full(3,-1,'int8')
    for k in range(3):
        which=np.unique(chosen[(cue[:,0]==k)&turned])
        assert len(which)<=1
        if len(which):table[k]=which[0]
    return dict(cal_cue=cue,cal_cards=cards,cal_button=button,cal_readings=raw,cal_table=table)
def exam(g,w):
    key=key_for(g)
    assert np.array_equal(key,w['key'])
    cal=recovered_key(np.random.default_rng(g+45),key)
    out=dict(**cal)
    for num,(name,L) in enumerate(CONDITIONS):
        r=np.random.default_rng(g+31+num)
        cue,cards,goal=panel(r,N,L,key,name)
        x=r.uniform(-2,2,N);mock=r.random(N)<.5
        random=r.integers(3,size=(N,L),dtype='int8')
        simple=(cards==cal['cal_table'][cue][:,:,None]).argmax(2).astype('int8')
        base=dict(x=x,mock=mock,cue=cue,cards=cards,goal=goal,random=random,simple=simple)
        for k,v in base.items():out[name+'/'+k]=v
        def success(a):return (a==goal).all(1)
        for arm in ARMS:
            policy,predict=restore(g,w,arm)
            path=policy.actions(cue,cards,np.full(N,L))[0]
            spent=((path>=0)&(path<3)).sum(1)
            done=spent==L;hit=success(path)
            replay=np.roll(path,1,axis=0)
            changed=path.copy()
            changed[:,1]=np.where((path[:,1]>=0)&(path[:,1]<3),(path[:,1]+1)%3,path[:,1])
            wrong_key=(cards==(key[cue][:,:,None]+1)%3).argmax(2)
            tests={'active':hit,'sealed':np.zeros(N,bool),'replay':success(replay),
                   'random':success(random),'changed':success(changed),'rewired':(path==wrong_key).all(1)}
            assert not (tests['changed']&hit).any()
            # Same initial observations and command history in the two worlds.
            a=np.repeat(x,2);b=np.tile([0,1],N)
            record=dict(path=path,steps=spent,replay_path=replay,changed_path=changed,
                        codes=policy.table()[0],hid_policy=policy.table()[1][1])
            for cond,found in tests.items():
                dr=done if cond not in ['replay','random'] else (np.all((replay>=0)&(replay<3),1) if cond=='replay' else np.ones(N,bool))
                values=observe(a,b,np.repeat(found,2),np.repeat(dr&mock,2))
                record[cond+'_hit']=found
                record[cond+'_p']=predict.prob(values).reshape(N,2)
                if cond=='active':
                    record['measure']=values.reshape(N,2,4)
                    record['hid_sample']=predict.forward(values[:32])[1][1]
            for cond,values in {
                'passive':features(a,a,1.),
                'display':features(a,-a,1.),
                'mimic':features(a,-a,-1.),
                'upstream':observe(a,np.zeros_like(b),np.repeat(hit,2),np.repeat(done&mock,2)),
                'ideal':observe(a,b,np.ones(len(a),bool),np.zeros(len(a),bool)),
                'swapped':record['measure'][:,::-1,:].reshape(-1,4)}.items():
                record[cond+'_p']=predict.prob(values).reshape(N,2)
            for cond in ('passive','sealed','upstream','display','mimic'):
                y=record[cond+'_p']
                assert np.array_equal(y[:,0],y[:,1])
            assert np.array_equal(record['active_p'][:,::-1],record['swapped_p'])
            assert np.array_equal(record['active_p'][~hit],record['sealed_p'][~hit])
            for k,v in record.items():out[name+'/'+arm+'/'+k]=v
        raw=observe(np.repeat(x,2),np.tile([0,1],N),np.repeat(success(simple),2),np.repeat(mock,2))
        approx=(raw[:,0]+raw[:,2])/2
        out[name+'/simple_p']=np.where(raw[:,3]<raw[:,2],(approx>.5).astype(float),.5).reshape(N,2)
    return dict(seed=g,n=N,order=CONDITIONS,cal_seed=g+45),out
def row(g,d,mode,arm):
    prefix=mode+'/'+arm+'/'
    def v(k):return d[prefix+k]
    r=dict(seed=g,mode=mode,arm=arm,reach=v('active_hit').mean(),
           steps=v('steps').mean(),stop=(v('path')==3).any(1).mean(),
           unique=len(np.unique(v('path'),axis=0)),unique_hits=len(np.unique(v('path')[v('active_hit')],axis=0)),
           simple_reach=(d[mode+'/goal']==d[mode+'/simple']).all(1).mean())
    for name in ['active','sealed','replay','random','changed','rewired','passive','display','mimic','upstream','ideal','swapped','simple']:
        p=v(name+'_p') if name!='simple' else d[mode+'/simple_p']
        r.update({name+'_'+k:float(x) for k,x in compare(p).items()})
        if prefix+name+'_hit' in d:r[name+'_reach']=v(name+'_hit').mean()
    return r
def criteria(u,v):
    assert u['seed']==v['seed'] and u['mode']==v['mode']=='repeat'
    path=u['reach']>=.80 and u['reach']-max(u['random_reach'],u['replay_reach'])>=.50
    good=u['active_correct_clean']>=.80 and u['active_correct_bias']>=.80 and u['active_joint']>=.75
    abst=u['sealed_unsure']>=.80
    gap=u['active_joint']-v['active_joint']
    return dict(seed=u['seed'],route=int(path),diagnosis=int(good),abstention=int(abst),paired_gap=gap,
                beats_control=int(gap>=.50),passed=int(path and good and abst and gap>=.50))
def run(i,op):
    g=seed(i)
    assert op in ('fit','verify')
    a=ROOT/f'artifacts/fit_{g}.zip';b=ROOT/f'artifacts/exam_{g}.zip'
    if op=='fit':assert not a.exists() and not b.exists()
    ma,w=fit(g)
    if op=='fit':save(a,ma,w)
    ha,u=read(a);assert ma==ha;same(w,u)
    mb,d=exam(g,u)
    if op=='fit':save(b,mb,d)
    hb,v=read(b);assert json.loads(json.dumps(mb))==hb;same(d,v)
    for arm in ARMS:
        assert np.array_equal(encode(decode(u[arm+'/actions'])),u[arm+'/actions'])
    print(i,g,op,'OK',ma['stream'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
