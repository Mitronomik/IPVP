"""Fresh matched one-link vs six-link induction test. No label of correct actions."""
import apparatus as a
import exam as e
from report import ci,export
from apparatus import *
NAMES=['single','deep']
def start(i):
    assert i in range(21)
    return 15300000+101*i if i<5 else 15400000+101*(i-5)
def capsule(path):
    return sum((path[:,j].astype(int)+1)*5**j for j in range(path.shape[1]))
def train(g):
    key=key_for(g);rng=np.random.default_rng(g+11)
    team={name:agents(g) for name in NAMES}
    out=dict(key=key)
    for name,pair in team.items():
        out[name+'/actions']=np.empty((STEPS,B),'uint16')
        out[name+'/trace']=np.empty((STEPS,7))
        out[name+'/p']=np.empty((STEPS,B),'float32')
        for label,obj in zip(['policy','forecast'],pair):obj.snapshot(out,name+'/'+label+'/0')
    h=hashlib.sha256()
    out['events']=np.empty((STEPS,B),'uint8')
    for s in range(STEPS):
        cues,cards,goal=panel(rng,B,6,key,'short')
        x=rng.uniform(-2,2,B);bias=rng.integers(2,size=B)
        opened=rng.random(B)>=.2;mock=rng.random(B)<.5
        d=bias^(rng.random(B)<.1);coins=rng.random((B,6))
        digest(h,cues,cards,goal,x,bias,opened,mock,d,coins)
        out['events'][s]=bias+2*d+4*opened+8*mock
        for name,L in zip(NAMES,[1,6]):
            pol,fore=team[name]
            acts,keep=pol.actions(cues[:,:L],cards[:,:L],np.full(B,L),coins[:,:L])
            spent=((acts>=0)&(acts<3)).sum(1)
            done=spent==L;found=opened&(acts==goal[:,:L]).all(1)
            inputs=observe(x,bias,found,done&mock)
            p,ce,hidden=fore.gradient(inputs,d)
            reward=.25-(p-d)**2-COST*spent
            obj=pol.gradient(keep,reward)
            out[name+'/actions'][s]=capsule(acts)
            out[name+'/p'][s]=p
            out[name+'/trace'][s]=[found.mean(),done.mean(),spent.mean(),reward.mean(),ce,obj,((p-d)**2).mean()]
            if s+1 in (1,1000,STEPS):
                out[name+f'/hidden/{s+1}']=hidden
                out[name+f'/codes/{s+1}']=pol.table()[0]
            for label,model in zip(['policy','forecast'],[pol,fore]):
                model.update()
                if s+1 in (1000,STEPS):model.snapshot(out,name+'/'+label+'/'+str(s+1))
    return dict(seed=g,stream=h.hexdigest(),generator=g+11,steps=STEPS,batch=B,eps=EPS,cost=COST),out
def do(i,op):
    assert op in ('fit','verify')
    g=start(i);f=ROOT/f'artifacts/depth_{g}.zip'
    if op=='fit':assert not f.exists()
    meta,w=train(g)
    e.ARMS=NAMES;e.CONDITIONS=[('repeat',6)]
    exam_meta,results=e.exam(g,w)
    data={**w,**results};meta['exam']=exam_meta
    if op=='fit':save(f,meta,data)
    mm,rr=read(f);same(data,rr)
    assert mm==json.loads(json.dumps(meta))
    print(i,g,op,'OK',mm['stream'],flush=True)
def summarize(group,dest):
    wh=dest/group;wh.mkdir(exist_ok=True,parents=True)
    records=[];learning=[];weights=[];checks=[]
    for i in (range(5) if group=='pilot' else range(5,21)):
        g=start(i)
        meta,d=read(ROOT/f'artifacts/depth_{g}.zip')
        for k,r in d.items():
            if k.count('/')==3:weights.append(dict(seed=g,member=k,sha256=hashlib.sha256(r.tobytes()).hexdigest()))
        values={}
        for arm in NAMES:
            row=e.row(g,d,'repeat',arm)
            u=e.criteria(row,row)
            row['pass123']=int(u['route'] and u['diagnosis'] and u['abstention'])
            trace=d[arm+'/trace'].reshape(STEPS//100,100,7).mean(1)
            for k,v in enumerate(trace):
                learning.append(dict(seed=g,arm=arm,through_step=100*(k+1),
                 **dict(zip(('opened','completed','steps','gain','ce','objective','brier'),v))))
            row.update(early_reach=trace[0,0],late_reach=trace[-1,0],training_reversals=int(round(d[arm+'/trace'][:,0].sum()*B)))
            records.append(row);values[arm]=row
        checks.append(dict(seed=g,single=values['single']['pass123'],deep=values['deep']['pass123'],
                 gap=values['single']['active_joint']-values['deep']['active_joint']))
    summary=[]
    for arm in NAMES:
        for k in list(records[0])[3:]:
            summary.append(dict(arm=arm,metric=k,**ci([r[k] for r in records if r['arm']==arm])))
    for label,rows in [('criteria',checks),('conditions',records),('summary',summary),('learning',learning),('weights',weights)]:
        export(wh/(label+'.csv'),rows)
    decision=dict(n=len(checks),single=sum(r['single'] for r in checks),deep=sum(r['deep'] for r in checks),gap=ci([r['gap'] for r in checks]))
    (wh/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(group,decision)
    for r in summary:
        if r['metric'] in ['reach','stop','active_joint','training_reversals','ideal_joint','early_reach','late_reach']:
            print(r['arm'],r['metric'],round(r['mean'],7))
if __name__=='__main__':
    if sys.argv[2]=='summary':summarize(sys.argv[1],Path(sys.argv[3]) if len(sys.argv)>3 else ROOT/'results/depth')
    else:do(int(sys.argv[1]),sys.argv[2])
