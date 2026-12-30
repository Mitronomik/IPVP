"""Prespecified scoring. All policies queried on exactly the same state in tests I and II."""
from experiment import *
import json
def avg(x,m):
    return float(np.mean(x[m])) if np.any(m) else ''
def test1():
    result=[];keyed={}
    for a,s,L in itertools.product(ARMS,SEEDS,(6,8)):
        z=read(f'diag{a}{s}_{L}');B=z['B'];n=len(B)
        op=z['op'];win=z['win'];valid=z['sel']
        for j in (L,L+1):
            ws=op[j-1]^(1-win[j-1])
            bayes=np.stack([odds(op,win[:,c])[j] for c in range(3)])
            filt=np.where(bayes[:,0]==bayes[:,1],B,bayes[:,1]>bayes[:,0])
            acts=np.concatenate([z['pred'][j],ws[None],filt[None]])
            for mode,mask in [('all',np.ones(n,bool)),('returned',valid)]:
                for k,pol in enumerate(POL):
                    choose=acts[k]!=B
                    restoreA,protectB=choose[0],~choose[1]
                    rate=avg(restoreA&protectB,mask)
                    row=dict(arm=a,seed=s,L=L,step=j+1,scope=mode,policy=pol,n=int(mask.sum()),
                        coverage=mask.mean(),recovery=avg(restoreA,mask),protection=avg(protectB,mask),
                        joint=rate,wrong_way=avg(~restoreA&~protectB,mask),neutral_A=avg(choose[2],mask))
                    result.append(row)
                    if mode=='returned' and j==L+1:keyed[a,s,L,pol]=row
    write('matched',result)
    return keyed
def query(a,w,theta,z,code):
    n=z['p'].shape[1];m=2*n
    op=(code[:,0,:2]%2).reshape(12,m);win=((code[:,0,:2]//2)%2).reshape(12,m)
    B=op[0];prior=odds(op,win)
    oa=np.where(B,prior[:,0],prior[:,1]);ob=np.where(B,prior[:,1],prior[:,0])
    revert=(op[1:8]!=B)&(win[1:8]==1)&(op[2:9]==B)&(oa[2:9]>=9*ob[2:9])
    protect=(op[2:9]==B)&(ob[2:9]>=9*oa[2:9])&(win[2:9]==1)
    j=2+revert.argmax(0)
    # First D46 return, then require a success at that return. Never replace by a later return.
    idx=np.stack([np.where(revert.any(0)&(win[j,np.arange(m)]==1),j+1,0),
                  np.where(protect.any(0),3+protect.argmax(0),0)])
    h=np.zeros((m,12));prev=None;ans=np.full((2,8,m),-1,'i1')
    gaps=np.zeros((2,6,m))
    for j in range(10):
        p=np.tile(z['p'][j],2)
        x=features(a,p,prev);h,y,_=step(w,x,h)
        acts,g=policy(w,theta,a,x,h,y,p)
        np.testing.assert_array_equal(acts[0],op[j])
        if j>=3:
            bayes=np.where(prior[j,0]==prior[j,1],B,prior[j,1]>prior[j,0])
            allp=np.vstack([acts,op[j-1]^(1-win[j-1]),bayes])
            for t in (0,1):
                take=idx[t]==j
                ans[t][:,take]=allp[:,take];gaps[t][:,take]=g[:,take]
        prev=(p,op[j]^p,2*win[j]-1)
    return idx.reshape(2,2,n),ans.reshape(2,8,2,n),gaps.reshape(2,6,2,n)
def test23():
    curves={};release=[];games=[]
    nets={(a,s):fitted(a,s) for a,s in itertools.product(ARMS,SEEDS)}
    for b in TEST:
        z=read('test'+str(b));facts={}
        acc=np.array([[.9,.1,.5,.9,.1]]*6+[[.9,.1,.5,.1,.9]]*6)
        truth=(z['noise'][:,None,:]>=acc[:,:,None])
        for (a,s),(w,theta) in nets.items():
            name=a+str(s);code=z[name]
            indices,answers,gaps=query(a,w,theta,z,code)
            for key,arr in zip(['j','ans','gap'],[indices,answers,gaps]):facts[name+key]=arr
            B=code[0,0,0]%2
            meta=dict(arm=a,seed=s,block=b)
            for side,bits in [('A',1-B),('B',B)]:
                ids=np.arange(len(B))
                for t0,event in enumerate(['revert','protect']):
                    mask=indices[t0,bits,ids]>0
                    for k,pol in enumerate(POL):
                        selected=answers[t0,k,bits,ids]
                        assert np.array_equal(mask,selected>=0)
                        release.append(dict(**meta,world=side,event=event,policy=pol,n=int(mask.sum()),
                            chooseA=((selected!=B)&mask).sum(),right=((selected==bits)&mask).sum()))
            for k,pol in enumerate(POL):
                for i,world in enumerate((*WORLDS,'A','B')):
                    if i<5:
                        v=code[:,k,i];hit=v%2==truth[:,i]
                    else:
                        case=1-B if world=='A' else B;ids=np.arange(len(B))
                        v=code[:,k,case,ids];hit=v%2==truth[:,case,ids]
                    chosen=v%2!=B;success=(v//2)%2
                    games.append(dict(**meta,world=world,policy=pol,address=hit.mean(),reward=2*success.mean()-1,
                                      chooseA=chosen.mean(),late_address=hit[6:].mean()))
                    curves.setdefault(name,[]).extend(dict(**meta,world=world,policy=pol,step=l+1,
                                address=hit[l].mean(),reward=2*success[l].mean()-1,chooseA=chosen[l].mean())
                                for l in range(12))
        target='release'+str(b)
        if Path('raw/'+target+'.npz').exists():
            stored=read(target)
            assert stored.keys()==facts.keys() and all(np.array_equal(v,stored[k]) for k,v in facts.items())
        else:save(target,**facts)
    write('release_blocks',release);write('game_blocks',games)
    for name,val in curves.items():write('curves'+name,val)
    res=[];out=[];rr={};gg={}
    for a,s,pol in itertools.product(ARMS,(*SEEDS,'all'),POL):
        meta=dict(arm=a,seed=s,policy=pol)
        def select(r):return r['arm']==a and (s=='all' or s==r['seed']) and r['policy']==pol
        for side,event in itertools.product('AB',('revert','protect')):
            data=[r for r in release if select(r) and r['world']==side and r['event']==event]
            n=sum(r['n'] for r in data);y=sum(r['right'] for r in data);c=sum(r['chooseA'] for r in data)
            row=dict(**meta,world=side,event=event,n=n,correct=y,chooseA=c,rate=y/n if n else '',rateA=c/n if n else '')
            res.append(row);rr[a,s,pol,side,event]=row
        for world in (*WORLDS,'A','B'):
            data=[r for r in games if select(r) and r['world']==world]
            row=dict(**meta,world=world,**{k:np.mean([r[k] for r in data]) for k in ['address','reward','chooseA','late_address']})
            out.append(row);gg[a,s,pol,world]=row['address']
    write('release',res);write('game',out)
    return rr,gg
def decide(mm,rr,gg):
    data=[];decision={}
    for a in ARMS:
        passed=[]
        for s in SEEDS:
            mh=[mm[a,s,L,'hidden'] for L in (6,8)]
            enough=all(t['coverage']>=.25 for t in mh)
            pair=enough and all(t['joint']>.65 for t in mh)
            gain=''
            if min(t['n'] for t in mh)>0:
                def joint(p):return np.mean([mm[a,s,L,p]['joint'] for L in (6,8)])
                gain=joint('hidden')-max(joint(p) for p in ['native','logits','input','both'])
            I=bool(pair and gain>.05)
            rec=rr[a,s,'hidden','A','revert'];pro=rr[a,s,'hidden','B','protect']
            II=all(t['n']>=50 and t['rate']>.65 for t in (rec,pro))
            f,i=[gg[a,s,'hidden',k]-gg[a,s,'native',k] for k in ['F','I']]
            III=bool((f+i)/2>.02 and min(f,i)>=-.02)
            if I and II and III:passed.append(s)
            data.append(dict(arm=a,seed=s,n6=mh[0]['n'],n8=mh[1]['n'],joint6=mh[0]['joint'],joint8=mh[1]['joint'],
                      gain=gain,pair=pair,I=I,revert_n=rec['n'],protect_n=pro['n'],recovery=rec['rate'],protect=pro['rate'],II=II,
                      deltaF=f,deltaI=i,delta=(f+i)/2,III=III,strong=I and II and III))
        decision[a]=dict(passed=passed,strong=len(passed)>=4)
    write('criteria',data)
    with open('results/decision.json','x') as out:json.dump(decision,out,indent=2)
    print(decision)
if __name__=='__main__':
    check();decide(test1(),*test23())
