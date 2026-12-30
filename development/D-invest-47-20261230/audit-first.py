"""Saved-data verification of D47 using tanh gates and a second ridge solver."""
from core import read,rows,check,tape,SEEDS,ARMS,np,Path
import json,itertools
check()
eq=np.testing.assert_array_equal
def near(x,y):
    np.testing.assert_allclose(x,y,atol=2e-9,rtol=0.)
params=read('weights')
modes=['native','hidden','logits','input','both','null','switch','bayes']
def index(name,keys):
    data=rows(name)
    out={tuple(r[k] for k in keys.split()):r for r in data}
    assert len(out)==len(data)
    return out
def replay(a,s,p,op,win):
    # Reconstruct the trajectory from operations and outcomes, no calls to the producer step.
    u,b,w,c,o,d=np.split(params[a+str(s)],[384,408,600,612,648])
    h=np.zeros((p.shape[1],12));hseq=[];xs=[]
    for j in range(len(p)):
        x=np.zeros((len(h),4))
        x[:,0]=2*p[j]-1 if a=='Slot' else 1
        if j:
            x[:,1]=2*p[j-1]-1 if a=='Slot' else 1
            x[:,2]=2*(p[j-1]^op[j-1] if a=='Slot' else op[j-1])-1
            x[:,3]=2*win[j-1]-1
        z,g=np.split(.5+.5*np.tanh((np.c_[x,h]@u.reshape(16,24)+b)/2),2,axis=1)
        h=(1-z)*h+z*np.tanh(np.c_[x,h*g]@w.reshape(16,12)+c)
        hseq.append(h);xs.append(x)
    h=np.array(hseq);xs=np.array(xs);W=o.reshape(12,3)[:,:2]
    y=h@W+d[:2];v=W[:,1]-W[:,0]
    return [h,y,xs,np.concatenate([y,xs],-1),h@(np.eye(12)-np.outer(v,v)/(v@v))]
def infer(a,fit,reps,p):
    q=[reps[1]]
    for key,h in zip(modes[1:6],reps):
        q.append(h@fit[key][1:]+fit[key][0])
    q=np.stack(q,axis=1)
    gap=q[...,0]-q[...,1]
    op=q.argmax(-1).astype('i1')
    if a=='Slot':gap*=1-2*p[:,None];op^=p[:,None]
    return op,gap
def mass(op,win):
    n=op.shape[1];r=np.ones((len(op)+1,2,n),dtype='i8')
    for k in range(len(op)):
        for t in (0,1):
            prob=np.where(op[k]==t,19,11)
            r[k+1,t]=r[k,t]*np.where(win[k]==1,prob,20-prob)
    return r
def ref(op,win,B):
    r=mass(op,win)
    return np.where(r[:,0]==r[:,1],B,r[:,0]<r[:,1])
alltrain=[]
for i in range(3401,3465,8):
    z=read('train'+str(i))
    for k in range(8):
        d=tape(47,i+k,256)
        for key in d:eq(z[key][k],d[key])
        op=np.random.default_rng([2026123041,470,i+k]).integers(2,size=(12,256),dtype='i1')
        eq(op,z['op'][k])
        live=d['noise']>=np.where(d['regime']>=.5,.1,.9)
        eq(z['win'][k],(op==live)|(d['coin']==1))
        alltrain.append((d['p'],op,z['win'][k]))
P,O,R=[np.concatenate(t,axis=1) for t in zip(*alltrain)]
mx=0
fits={}
for a,s in itertools.product(ARMS,SEEDS):
    f=read('fit'+a+str(s));fits[a,s]=f
    old=params[a+str(s)]
    expected=old.copy()
    expected[612:648].reshape(12,3)[:,:2]=f['hidden'][1:]
    expected[648:650]=f['hidden'][0]
    assert expected.tobytes()==f['new'].tobytes()
    for key,h in zip(modes[1:6],replay(a,s,P,O,R)):
        for i in [0,1]:
            sel=(O^P if a=='Slot' else O)==i
            X=h[sel];target=2*R[sel]-1
            mat=np.vstack([np.column_stack([np.ones(len(X)),X]),np.c_[np.zeros(X.shape[1]),np.eye(X.shape[1])]])
            beta=np.linalg.lstsq(mat,np.r_[target,np.zeros(X.shape[1])],rcond=None)[0]
            mx=max(mx,float(abs(beta-f[key][:,i]).max()))
            near(beta,f[key][:,i])
print('All 64 training blocks verified. 100 independent least squares solutions, max coefficient difference',mx)
print('All non-actor values, including the full recurrent core, identical by bytes.')
M=index('matched','arm seed L step scope policy')
G=index('game_blocks','arm seed block world policy')
C=index('release_blocks','arm seed block world event policy')
pair={};res={};games={}
for (a,s),f in fits.items():
    for L in (6,8):
        z=read(f'diag{a}{s}_{L}');n=len(z['B']);B=z['B']
        eq(z['op'][-1],B)
        eq(z['op'][0:L:2],z['orders']);eq(z['op'][1:L:2],1-z['orders'])
        eq(z['win'][:L-2,0],z['op'][:L-2]!=B);eq(z['win'][:L-2,1],z['op'][:L-2]==B)
        assert z['win'][:,2].all() and z['win'][L-2:].all()
        choices=[]
        for c in range(3):
            rep=replay(a,s,z['p'],z['op'],z['win'][:,c])
            near(rep[0][-2:],z['h'][:,c])
            eq(rep[2][-2:],z['x'][:,c])
            op,gap=infer(a,f,rep,z['p'])
            eq(op,z['pred'][:,:,c]);near(gap,z['gap'][:,:,c])
            eq(op[0,0],B)
            ws=np.vstack([B,z['op']^(1-z['win'][:,c])])
            choices.append(np.concatenate([op,ws[:,None],ref(z['op'],z['win'][:,c],B)[:,None]],axis=1))
        ok=(choices[0][L-2,0]!=B)
        for branch in choices:ok&=branch[L,0]==B
        eq(ok,z['sel'])
        for t,scope,k in itertools.product([L,L+1],['all','returned'],range(8)):
            mask=ok if scope=='returned' else np.ones(n,bool)
            rec=choices[0][t,k]!=B;pro=choices[1][t,k]==B
            row=M.pop((a,str(s),str(L),str(t+1),scope,modes[k]))
            for name,v in [('recovery',rec),('protection',pro),('joint',rec&pro),('wrong_way',~rec&~pro),('neutral_A',choices[2][t,k]!=B)]:
                assert mask.sum()==int(row['n'])
                if mask.any():near(float(row[name]),v[mask].mean())
            if t==L+1 and scope=='returned':
                pair[a,s,L,k]=(ok.mean(),(rec&pro)[mask].mean())
assert not M
print('All 640 matched rows, old and replacement decisions, interventions and eligibility checked.')
for b in range(3601,3613):
    z=read('test'+str(b));q=read('release'+str(b))
    for key,val in tape(47,b,256).items():eq(z[key],val)
    live=np.stack([z['noise']>=t for t in [.9,.1,.5]],axis=1)
    truth=np.concatenate([live,live[:,:2].copy()],axis=1);truth[6:,3:]=live[6:,[1,0]]
    for (a,s),f in fits.items():
        name=a+str(s);code=z[name];op=code%2;win=(code//2)%2;B=op[0,0,0]
        eq(win,(op==truth[:,None])|(z['coin'][:,None,None,:]==1))
        eq(code//4,np.where(op^z['p'][:,None,None,:],z['y'][:,None,None,:],z['x'][:,None,None,:]))
        for k,m in enumerate(modes):
            o=op[:,k].reshape(12,-1);r=win[:,k].reshape(12,-1)
            p=np.tile(z['p'],(1,5))
            if k<6:
                reps=replay(a,s,p,o,r)
                if k==0:
                    out,gap=infer(a,f,reps,p)
                    eq(o,out[:,0])
                    oldout=out[:,:,:512];oldgap=gap[:,:,:512]
                else:
                    w=f[m];eq(o,((reps[k-1]@w[1:]+w[0]).argmax(-1)^(p if a=='Slot' else 0)))
            if k==6:
                eq(o[0],np.tile(B,5));eq(o[1:],o[:-1]^(1-r[:-1]))
            if k==7:eq(o,ref(o,r,np.tile(B,5))[:-1])
            for i,world in enumerate(('F','I','noise','FI','IF','A','B')):
                maps=np.full(256,i) if i<5 else (1-B if world=='A' else B)
                ids=np.arange(256)
                x=op[:,k,maps,ids]
                hit=x==truth[:,maps,ids]
                row=G.pop((a,str(s),str(b),world,m))
                near(float(row['address']),hit.mean());near(float(row['late_address']),hit[6:].mean())
                near(float(row['reward']),2*win[:,k,maps,ids].mean()-1)
                near(float(row['chooseA']),(x!=B).mean())
                games.setdefault((a,s,k,world),[]).append(hit.mean())
        o=op[:,0,:2].reshape(12,-1);r=win[:,0,:2].reshape(12,-1);base=np.tile(B,2)
        odds=mass(o,r)
        pA=np.where(base,odds[:,0],odds[:,1]);pB=np.where(base,odds[:,1],odds[:,0])
        idx=np.zeros((2,512),int)
        for j in range(8,1,-1):
            idx[0,(o[j]==base)&(o[j-1]!=base)&(r[j-1]==1)&(pA[j]>=9*pB[j])]=j+1
            idx[1,(o[j]==base)&(r[j]==1)&(pB[j]>=9*pA[j])]=j+1
        idx[0,r[idx[0]-1,np.arange(512)]==0]=0
        eq(q[name+'j'],idx.reshape(2,2,-1))
        bay=ref(o,r,base)
        for t,event in enumerate(['revert','protect']):
            ind=np.flatnonzero(idx[t]);j=idx[t,ind]
            pred=np.column_stack([oldout[j,:,ind],o[j-1,ind]^(1-r[j-1,ind]),bay[j,ind]])
            eq(q[name+'ans'][t].reshape(8,-1)[:,ind].T,pred)
            near(q[name+'gap'][t].reshape(6,-1)[:,ind].T,oldgap[j,:,ind])
            for side in 'AB':
                keep=(ind//256==base[ind])==(side=='B')
                for k,pol in enumerate(modes):
                    hit=pred[keep,k]==ind[keep]//256
                    row=C.pop((a,str(s),str(b),side,event,pol))
                    assert int(row['n'])==keep.sum() and int(row['correct'])==hit.sum()
                    if k==1:res.setdefault((a,s,side,t),[]).extend(hit.tolist())
    print(b,'free and common-state decisions verified',flush=True)
assert not G and not C
criteria=index('criteria','arm seed')
decision=json.loads(Path('results/decision.json').read_text())
for a in ARMS:
    good=[]
    for s in SEEDS:
        row=criteria.pop((a,str(s)))
        def meanjoint(i):return sum(pair[a,s,L,i][1] for L in [6,8])/2
        gain=meanjoint(1)-max(map(meanjoint,[0,2,3,4]))
        near(float(row['gain']),gain)
        I=gain>.05 and all(pair[a,s,L,1][0]>=.25 and pair[a,s,L,1][1]>.65 for L in [6,8])
        II=all(len(t)>=50 and np.mean(t)>.65 for t in [res[a,s,'A',0],res[a,s,'B',1]])
        delta=[np.mean(games[a,s,1,key])-np.mean(games[a,s,0,key]) for key in 'FI']
        near(delta,[float(row['deltaF']),float(row['deltaI'])])
        III=min(delta)>=-.02 and sum(delta)>.04
        for key,val in zip(['I','II','III'],[I,II,III]):assert row[key]==str(bool(val))
        if I and II and III:good.append(s)
    assert decision[a]==dict(passed=good,strong=len(good)>=4)
assert not criteria
print('3840 common-state rows, 6720 game rows, all criteria and final decisions verified.')
