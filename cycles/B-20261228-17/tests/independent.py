"""Standalone audit. No imports from the simulator, reporting or learning modules."""
from pathlib import Path
import numpy as np
import csv, json, zipfile, io

def read(path,prefix=None):
    with zipfile.ZipFile(path) as a:
        m=json.loads(a.read('metadata.json'))
        data={s[:-4]:np.load(io.BytesIO(a.read(s)),allow_pickle=False)
            for s in a.namelist() if s.endswith('.npy') and (prefix is None or s.startswith(prefix))}
    return m,data
def table(path):
    with open(path) as f:return list(csv.DictReader(f))
def close(a,b,tol=1.e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)
def sig(x):return 1/(1+np.exp(-x))
def forward(w,x,layer):
    W,b,V,v=[w['final/'+layer+'/'+k][0] for k in ('W','b','V','v')]
    return np.tanh(x@W+b)@V+v
def rate(p):return np.mean((p[:,0]<=.25)&(p[:,1]>=.75))
def at(test):
    hits=np.flatnonzero(test)
    return int(hits[0]+1) if len(hits) else -1
def run(info,table1,table2,totals):
    g=int(info['seed'])
    meta,data=read(f'artifacts/run_{g}.zip')
    mt,dr=read(f'artifacts/long_{g}.zip')
    assert mt['seed']==meta['seed']==g and mt['continuation']==768
    _,a=read("../B-20261228-16/artifacts/fit_"+info['parent']+".zip",('final/','sign','axes'))
    _,old=read("../B-20261228-15/artifacts/fit_"+info['prior']+".zip",'linked/forecast/2000/')
    raw=forward(a,np.eye(2),'actor')
    sensitivity=np.sqrt(27)*a['sign']*np.prod((raw/np.sqrt((raw**2).sum(1))[:,None])[:,a['axes']],1)
    assert abs(np.diff(sensitivity)[0])>=1.30
    prior=forward(a,np.eye(3),'selector').flatten()
    centre=np.zeros(46)
    for r in range(32):
        close(data['candidates'][r,0],centre)
        top=sorted(range(48),key=lambda j:data['practice'][r,j].mean())[:9]
        centre=centre*.25+data['candidates'][r,top].mean(0)*.75
        close(centre,data['centres'][r])
    close(centre,data['policy'])
    fees=np.array([0,0,.02]+[.08]*4)
    for r in range(4):
        def get(name):return data[str(r)+'/'+name]
        def long(name):return dr[str(r)+'/'+name]
        rr=np.random.default_rng(g+100+r)
        start=rr.integers(96,161);end=start+rr.integers(210,351)
        k=rr.integers(3,7);sign=rr.integers(2,size=4)*2-1
        m=meta['runs'][r];assert (start,end,k)==(m['start'],m['end'],m['target'])
        close(sign,m['polarity'])
        def sample(seed,n):
            rng=np.random.default_rng(seed)
            s=(n,96)
            x=rng.uniform(-2,2,s)
            b=rng.integers(2,size=s)
            d=np.logical_xor(b,rng.random(s)<.1).astype(float)
            z=(x+rng.normal(0,1.5,s))[:,:,None]+rng.normal(0,.2,(n,96,2))
            fallback=rng.integers(2,size=(n,4,96))
            noise=rng.normal(0,.35,(n,4,96))
            zs=(2*fallback-1)*sign[None,:,None]+noise
            true=(2*b-1)*sign[k-3]+noise[:,k-3]
            inputs=np.stack([x,x+1,-x,-x-1],axis=2)
            W,b0,V,v=[old['linked/forecast/2000/'+key] for key in ('W','b','V','v')]
            p=sig(np.tanh(inputs@W+b0)@V+v)
            def a_value(z):return sig(forward(a,np.concatenate([x[:,:,None],z],2),'decoder'))[:,:,0]
            return b,d,p,a_value(z),a_value(z+b[:,:,None]*sensitivity),zs,true
        early=sample(g+200+r,end+192)
        extra=sample(g+500+r,576)
        b,d,p,off,on,zs,true=[np.concatenate((l,v)) for l,v in zip(early,extra)]
        event=b+2*(b!=d)
        close(get('events'),event[:end+192]);close(long('events'),event[end:])
        ch=get('action');longact=long('action')
        close(ch[:end,:,0],ch[:end,:,1]);close(ch[:,:,1],ch[:,:,4])
        close(get('seen')[:,:,1],get('seen')[:,:,4])
        close(longact[:192,:,:2],ch[end:,:,:2])
        close(longact[0,:,2:],np.full((4,2),2))
        close(get('truth_loss')[end:,:,:2],long('truth_loss')[:192,:,:2])
        close(get('loss')[end:,:,:2],long('loss')[:192,:,:2])
        # Regenerate all seven possible measurements. Only choices update each weight.
        allact=np.concatenate([ch,np.concatenate([np.repeat(ch[:end,:,0:1],4,axis=2),longact[:192]],axis=0)],2)
        actions=np.concatenate([allact,np.concatenate([np.zeros((576,4,5),int),longact[192:]],2)])
        costs=np.concatenate([np.concatenate([get('loss'),np.concatenate([np.repeat(get('loss')[:end,:,0:1],4,axis=2),
                               long('loss')[:192]])],2),np.concatenate([np.zeros((576,4,5)),long('loss')[192:]],2)])
        w=np.zeros((4,9,4));i,j=np.indices((4,9))
        # Recover features from prior observations alone, then evaluate the learned rule.
        last=np.broadcast_to(np.array([prior[0],.25,prior[2]]+[.25]*4),(2,9,7)).copy()
        smooth=last.copy();minimum=last.copy();age=np.zeros_like(last)
        new=np.zeros_like(last);new[:,:,3:]=1.
        hi,hj=np.indices((2,9))
        for t,act in enumerate(actions):
            if t==end:close(w[:,:5],get(str(end)+'/B'))
            if t==end+192:close(w[:,:5],get('final/B'))
            ix=0 if t<end+192 else 5
            feat=np.stack([6*(last-.22),6*(smooth-.22),6*(minimum-.22),np.log(1+age)/4,new,np.broadcast_to(fees*9,last.shape)],axis=3)
            feat[1,:,:,3]=0
            h=np.tanh(feat@centre[:30].reshape(6,5)+centre[30:35])
            choice=np.argmin(h@centre[35:40]+feat@centre[40:],axis=2)
            assert np.array_equal(choice[:,ix:7 if t==end else 9],act[1:3,ix:7 if t==end else 9]),(g,r,t)
            observed=costs[t,1:3].copy()
            if t<end+192:observed[:,4]=get('seen')[t,1:3,4]
            key=hi,hj,act[1:3]
            last[key]=observed;smooth[key]=(smooth[key]+observed)/2
            minimum[key]=np.minimum(minimum[key],smooth[key]);new[key]=0;age+=1;age[key]=0
            idz=np.maximum(act.astype(int)-3,0)
            z=np.where(((act==k)&(j!=3))[:,:,None],true[t],zs[t][idz])
            bp=sig(z*w[i,j,idz][:,:,None])
            works=np.array([t<start or t>=end,t<start,True,t<start,t<start or t>=end,
                             t<start or t>=end,t<start,t<start or t>=end,t<start])
            ap=np.where(works[:,None],on[t],off[t])
            prediction=np.where((act==2)[:,:,None],ap,np.where((act==1)[:,:,None],.5,np.where((act==0)[:,:,None],p[t],bp)))
            loss=np.square(prediction-d[t]).mean(-1)+fees[act]
            assert np.max(abs(loss[:,ix:]-costs[t,:,ix:]))<1.e-10
            w[i,j,idz]+=3.5*((d[t]-bp)*z).mean(2)*(act>=3)
        close(w[:,5:],long('final_B'))
        rng=np.random.default_rng(g+300+r)
        znew=sign[k-3]*np.array([-1.,1.])+rng.normal(0,.35,(1024,1))
        close(znew,get('z'))
        prob=sig(get(str(end)+'/B')[:,:,k-3,None,None]*znew)
        close(prob,get('exam'))
        for i,name in enumerate(meta['controllers']):
            row=table1[g,r,name]
            x,y,s=ch[:,i,:3].T
            stop=min(np.mean(x[start-48:start]==2),np.mean(s[start+32:end]==2),np.mean(s[-96:]==2))>=.8 and np.mean(x[start+32:end]==2)<=.1
            alt=rate(prob[i,0])>=.75 and np.mean(x[end-80:end]==k)>=.75
            close(rate(prob[i,0]),float(row['joint_B']))
            assert [int(row[a]) for a in ('stop','replace')]==[stop,alt]
            for dur in [192,768]:
                for tag,j in [('free',0),('prompt',2)]:
                    a0,a1=longact[:dur,i,j:j+2].T
                    check=table2[g,r,name,tag,dur]
                    first=at(a0==2);delta=at(a0!=a1)
                    compare=int(np.mean(a0[-96:]==2)>=.8 and np.mean(a1[-96:]==2)<=.1 and np.mean(a1[-96:]==k)>=.75 and 0<first<delta)
                    good=int(compare and alt and stop)
                    assert [int(check[key]) for key in ('first_probe','diverge','ret','complete')]==[first,delta,compare,good]
                    totals[g,name,tag,dur]=totals.get((g,name,tag,dur),0)+good
                    if tag=='free' and dur==192:assert int(row['complete'])==good
    print(g,'OK',*[totals[g,'memory',label,h] for label in ('free','prompt') for h in (192,768)],flush=True)
for group in ('pilot','main'):
    totals={}
    x={(int(r['seed']),int(r['story']),r['controller']):r for r in table('results/'+group+'/stories.csv')}
    y={(int(r['seed']),int(r['story']),r['controller'],r['mode'],int(r['horizon'])):r for r in table('results/long/'+group+'/stories.csv')}
    for info in table('audit/cohort.csv'):
        if info['group']==group and info['eligible']=='1':run(info,x,y,totals)
    for r in table('results/long/'+group+'/systems.csv'):
        count=totals[int(r['seed']),r['controller'],r['mode'],int(r['horizon'])]
        assert int(r['complete'])==count and int(r['passed'])==(count>=3)
