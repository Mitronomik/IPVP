"""Rebuild feedback, replay the recurrent network from saved parameters and check decisions.
Pure read-only, no import of experiment modules and no new simulated examples.
"""
from pathlib import Path
import numpy as np
import csv,hashlib,json
def raw(name):
    with np.load(Path('raw')/(name+'.npz')) as z:return dict(z)
def equal(x,y):
    np.testing.assert_array_equal(x,y)
def near(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=2e-12)
def environment(d,case):
    t,n=d['order'].shape
    when=np.arange(t)[:,None]//3
    k=d['kind']
    labels=d['order'].copy()
    if case=='scatter':labels=d['shuffled'].copy()
    if case=='train':labels[:,k==2]=d['shuffled'][:,k==2]
    base=(when>=d['start'])&(d['order']==d['damaged'])&(k!=3)
    if case=='stable':base[:]=False
    if case=='restore':base[72:]=False
    special=base&(k!=1)
    if case=='dead':special[:]=False
    correct=np.zeros_like(labels)
    correct[:]=d['good']
    if case=='B':correct[:]=1
    if case=='C':correct[:]=2
    if case=='reverse':correct[72:]=3-correct[72:]
    correct[~special]=0
    q=d['bits']
    errors=np.stack([((q&(2**i))!=0) for i in range(1,7)],axis=-1)
    result=errors[:,:,[0,3,5]].copy()
    result[:,:,0][base]=errors[:,:,1][base]
    result[:,:,1][correct==1]=errors[:,:,2][correct==1]
    result[:,:,2][correct==2]=errors[:,:,4][correct==2]
    return labels,result.astype('u1'),correct
def recur(h,token,w):
    x=w[0][token]+h@w[0][18:]+w[1]
    update,reset=np.split(1/(1+np.exp(-x)),2,axis=1)
    y=w[2][token]+(h*reset)@w[2][18:]+w[3]
    return h+update*(np.tanh(y)-h)
def output(h,w):
    return (1/(1+np.exp(-(h@w[4]+w[5])))).reshape(len(h),3,3)
def check():
    count=0
    for part in range(21):
        z=raw(f'train_{part:02}')
        for j in range(50):
            block={k:v[j] for k,v in z.items()}
            g,e,_=environment(block,'train')
            c=block['code']
            equal(c//6,g)
            equal(np.take_along_axis(e,((c//2)%3)[...,None],axis=2)[...,0],c%2)
            count+=c.size
    assert count==1050*96*96
    print(count,'training feedback codes OK',flush=True)
    d=raw('exam')
    for k in ('order','shuffled'):
        equal(np.sort(d[k].reshape(40,3,-1),axis=1),np.broadcast_to(np.arange(3)[None,:,None],(40,3,2048)))
    rules=raw('rules')
    summaries={(r['world'],r['policy']):r for r in csv.DictReader(open('results/summary.csv'))}
    decision=json.load(open('results/decision.json'))
    costs=dict(np.load('results/block_costs.npz'))
    fee=np.array([0.,.04,.04])
    ix=np.arange(2048)
    target=(d['damaged']==d['order'])
    def pick(a):
        return a[96:][target[96:]]
    stable=environment(d,'stable')[1]
    equal(environment(d,'main')[1],environment(d,'scatter')[1])
    for s in ('11','23','37'):
        net=raw('net_'+s)
        w=[net['w'+str(i)] for i in range(6)]
        assert net['curve'].shape==(1050,2)
        paths={}
        for case in ('B','C','main','stable','scatter','dead','reverse','restore','masked'):
            g,e,correct=environment(d,case)
            equal(correct,rules[case+'_oracle'])
            z=raw('run_'+s+'_'+case)
            a=z['choice']
            h=np.zeros((2048,24))
            p=[]
            for t,ct in enumerate(g):
                f=output(h,w)[ix,ct]
                p.append(f)
                signal=stable if case=='masked' else e
                h=recur(h,6*ct+2*a[t]+signal[t,ix,a[t]],w)
            p=np.array(p)
            equal(p.astype('f2'),z['p16'])
            assert hashlib.sha256(p.tobytes()).hexdigest()==str(z['p_sha'])
            equal((p+fee).argmin(2),a)
            equal(np.take_along_axis(e,a[...,None],axis=2)[...,0],z['mistake'])
            paths[case]=a
            for key,act in [('alwaysA',np.zeros_like(g)),('rule',rules[case+'_rule']),('oracle',correct),(s,a)]:
                risk=np.take_along_axis(e,act[...,None],axis=2)[...,0]+fee[act]
                near(risk.mean(0),costs[case+'_'+key])
                near(risk.mean(),float(summaries[case,key]['total']))
        equal(paths['main'],np.where(d['good']==1,paths['B'],paths['C']))
        equal(paths['masked'],paths['stable'])
        tried=np.cumsum(target&(paths['B']>0)&(np.arange(120)[:,None]>=3*d['start']),0)
        assert np.all((paths['B']==paths['C'])[np.vstack([np.ones(2048,bool),tried[:-1]==0])])
        force=raw('force_'+s)
        probs=[]
        for k in ('main','scatter'):
            g,e,_=environment(d,k)
            h=np.zeros((2048,24))
            for t in range(60):
                h=recur(h,6*g[t]+e[t,:,0],w)
                hit=3*(d['start']+8)==t+1
                if hit.any():near(output(h,w)[hit],force[k][hit])
            probs.append(((force[k][ix,d['damaged']]+fee).argmin(1)>0).mean())
        loc=all((pick(paths[k])==j).mean()>.70 and
            (paths[k][96:][~target[96:]]>0).mean()<.10 and (paths[k][:24]==0).mean()>.90 for j,k in enumerate('BC',1))
        loc=loc and (paths['stable'][96:]>0).mean()<.10
        def good(k):
            return (pick(paths[k])==pick(np.broadcast_to(d['good'],target.shape))).mean()
        struct=probs[0]-probs[1]>.40 and good('main')-good('masked')>=.40
        def excess(k):
            return (costs[k+'_'+s]-costs[k+'_alwaysA']).mean()
        util=-(excess('B')+excess('C'))/2>=.03 and excess('scatter')<=.03 and excess('stable')<=.01
        equal([loc,struct,util,loc and struct and util],[decision[s][k] for k in ('localization','structure','utility','all')])
        print(s,'paired histories, all forecast hashes, actions, costs, forced probes and decisions OK',flush=True)
if __name__=='__main__':check()
