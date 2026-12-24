"""Census of 24 worlds per context with delayed recall and four interventions."""
from split import *
import io,zipfile,csv,json
from scipy.stats import norm,t
def read(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def write(name,rows):
    with open('results/'+name+'.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def load(z,r,j):
    m=make(0)
    m.p={k:read(z,f'{r}/{j}/{k}') for k in m.p}
    return m

def forecast(net,h,a,bit):
    y=reply(a,bit).astype(net.dtype)
    mid=net.gru(y[None],h)[0]
    end=net.gru(np.zeros_like(y)[None],mid)[0]
    l=net.value(end)[0][:,4:].reshape(-1,2,2)
    return mid,end,l.argmax(2),softmax(l,axis=2)

def testnet(net,context):
    # hidden L, hidden R, then both visible. Same eight worlds in each block.
    w=np.concatenate([np.arange(8)+8*s for s in (1,2,0)])
    truth,_,_,x=decode(w,'cold',1)
    x[:,2]=1 if context!='locked' else -1
    h=net.gru(initial(x)[None].astype(net.dtype))[0]
    logits,_,units=policy(net,x.astype(net.dtype))
    pol=np.stack(np.split(units,2),1)
    a=logits.argmax(1);prob=softmax(logits.astype(float),axis=1)
    ii=np.arange(24);i=ii[:16]
    which=(w//8)[:16];s=which-1
    def choose(a):
        return forecast(net,h,a,(2*truth[ii,a-1]-1)*(a>0))
    mid,end,ans,p=choose(a)
    buy=(a[:16]==which)
    correct=ans[i,s]==truth[i,s]
    other=(a[:16]==3-which)
    flips=(buy[:8]&buy[8:]).mean()
    asked=np.r_[which,np.zeros(8,int)]
    bit=(2*truth[ii,asked-1]-1)*(asked>0)
    right=forecast(net,h,asked,bit)[2][i,s]
    wrong=forecast(net,h,asked,-bit)[2][i,s]
    wait=choose(np.zeros_like(a))[2][i,s]
    cforced=(right==truth[i,s]).mean()
    assert abs((wait==truth[i,s]).mean()-.5)<1e-10
    q=0.;stoch_correct=0.
    for k in range(4):
        pred=choose(np.full_like(a,k))[3]
        q+=(prob[i,k]*pred[i,s,truth[i,s]]).mean()
        stoch_correct+=(prob[i,k,None]*pred[i[:,None],np.arange(2),truth[:16,:2]]).mean()
    score=(ans[:16]==truth[:16,:2]).mean()
    charged=.04*(a[:16]>0).mean()
    info=buy.mean();known=(a[16:]>0).mean()
    conditional=correct[buy].mean() if buy.any() else None
    enough=(info>=.75 and correct.mean()>=.9 and known<=.25)
    joint=(info>=.5 and info-other.mean()>=.25 and info-(a[:16]==3).mean()>=.25
           and (a[:16]>0).mean()-known>=.25 and flips>=.5 and conditional is not None and conditional>=.75)
    data=dict(new=info,repeat=other.mean(),noise=(a[:16]==3).mean(),skip=(a[:16]==0).mean(),
        both_buy=known,paired_swap=flips,spent=charged,hidden_accuracy=correct.mean(),
        accuracy_bought=conditional,both_forecasts=score,forced=cforced,forced_skip=(wait==truth[i,s]).mean(),
        inverted=(wrong==truth[i,s]).mean(),changed=(right!=wrong).mean(),
        p_new=prob[i,which].mean(),p_repeat=prob[i,3-which].mean(),p_noise=prob[i,3].mean(),
        p_skip=prob[i,0].mean(),p_spent=.04*(1-prob[i,0]).mean(),p_both_buy=(1-prob[16:,0]).mean(),
        sampled_hidden=q,sampled_both=stoch_correct,capable=int(enough),joint=int(joint),reads=int(cforced>=.90))
    assert abs(info+data['repeat']+data['noise']+data['skip']-1)<1e-12
    return data,dict(world=w,visible=x,policy_hidden=pol,prior=h,logits=logits,action=a,after=mid,delayed=end,answer=ans,
            forced=right,inverted=wrong,skip=wait)

def journal(z,i,r):
    logs=read(z,r+'/log')
    if r=='neutral':logs=np.concatenate([read(z,'switch/log')[:1200],logs])
    w=read(z,'world')[:len(logs)]
    a,val,ans,gross=unpack(logs.ravel())
    a=a.reshape(w.shape);gross=gross.reshape(w.shape)
    hidden=(w>>3)&3
    paid=(w>=32) if r in ('mixed','ledger') else np.broadcast_to(((np.arange(len(w))<1200)&(r=='switch'))[:,None],w.shape)
    out=[]
    for lo,hi in zip(POINTS+SHIFT,(POINTS+SHIFT)[1:]):
        if hi>len(w):break
        if r=='neutral' and lo<1200:continue
        for mode in [True,False]:
            use=(paid==mode)
            use[:lo]=False;use[hi:]=False
            if not use.any():continue
            k=use&(hidden>0)
            hits=(a>0)&use
            gross_sum=gross[use].sum()
            expense=COST*hits.sum()
            out.append(dict(index=i,role=r,begin=lo+1,end=hi,open=int(mode),episodes=use.sum(),
             one_missing=k.sum(),new=(k&(a==hidden)).sum(),repeat=(k&(a==3-hidden)).sum(),noise=(k&(a==3)).sum(),
             skip=(k&(a==0)).sum(),known_buy=(hits&~k).sum(),purchases=hits.sum(),resource=expense,
             no_skip_batches=int(np.all((a[lo:hi]>0)|~use[lo:hi],axis=1).sum()),
             first_buy=(int(np.where(hits.ravel())[0][0]+1) if hits.any() else None),
             last_buy=(int(np.where(hits.ravel())[0][-1]+1) if hits.any() else None),
             gross=gross_sum,net=gross_sum-(0 if r in ('neutral','ledger') and not mode else expense)))
    assert sum(o['episodes'] for o in out)==(600*N if r=="neutral" else logs.size)
    return out

def interval(n):
    z=norm.ppf(.975);p=n/16;w=z*np.sqrt(p*(1-p)/16+z*z/1024)
    return [max(0.,(p+z*z/32+sign*w)/(1+z*z/16)) for sign in (-1,1)]
def describe(rows):
    by={}
    for o in rows:by.setdefault((o['role'],o['step'],o['mode']),[]).append(o)
    summary=[]
    for (r,j,c),group in by.items():
        assert len(group)==16
        vals={k:[a[k] for a in group if a[k] is not None] for k in group[0] if k not in ('index','role','step','mode')}
        avg={k:np.mean(v) if v else None for k,v in vals.items()}
        avg['n_buyers']=len(vals['accuracy_bought'])
        for key in ['capable','joint','reads']:
            n=sum(vals[key]);avg[key+'_n']=n
            avg[key+'_lo'],avg[key+'_hi']=interval(n)
        summary.append(dict(role=r,step=j,mode=c,**avg))
    write('summary',summary)
    def grab(r,j,c,k):
        return np.array([a[k] for a in by[r,j,c]])
    contrasts=[]
    def pair(label,u,v):
        d=u-v
        rad=t.ppf(.975,15)*d.std(ddof=1)/4
        contrasts.append(dict(name=label,mean=d.mean(),lo=d.mean()-rad,hi=d.mean()+rad,
            higher=int((d>1e-10).sum()),lower=int((d< -1e-10).sum()),ties=int((abs(d)<=1e-10).sum())))
    def closed(k):return grab('mixed',1200,'locked',k)
    pair('new_open_minus_locked',grab('mixed',1200,'open','new'),closed('new'))
    pair('locked_new_minus_repeat',closed('new'),closed('repeat'))
    pair('locked_new_minus_noise',closed('new'),closed('noise'))
    pair('forced_minus_skip',closed('forced'),closed('forced_skip'))
    pair('ledger_minus_mixed',grab('ledger',1200,'locked','new'),closed('new'))
    pair('switch_before_minus_end',grab('switch',1200,'open','new'),grab('switch',1800,'blind','new'))
    pair('neutral_minus_switch',grab('neutral',1800,'blind','new'),grab('switch',1800,'blind','new'))
    write('contrasts',contrasts)
    capable=int(grab('mixed',1200,'open','capable').sum())
    n=int(closed('joint').sum())
    decision={'capable_and_reads':int((grab('mixed',1200,'open','capable')*closed('reads')).sum()),'open_pass':capable,'joint_pass':n,'closed_forced_readers':int(closed('reads').sum()),
        'open_wilson_95':interval(capable),'joint_wilson_95':interval(n),
        'decision':'inconclusive' if capable<12 else ('criterion_met' if n>=12 else 'criterion_not_met')}
    Path('results/decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(decision)

def run():
    rows=[];events=[];archive={};runs=[]
    for i in range(16):
        seed=6200000+101*i
        with zipfile.ZipFile(f'artifacts/split_{seed}.zip') as z:
            meta=json.loads(z.read('metadata.json'))
            runs.append({k:meta[k] for k in ['index','seed','env_seed','readout_seed','seconds','status']})
            for r in ROLES+('neutral',):
                events.extend(journal(z,i,r))
                for j in (SHIFT if r=='neutral' else POINTS+SHIFT if r=='switch' else POINTS):
                    net=load(z,r,j)
                    contexts=['open','locked'] if r in ('mixed','ledger') else (['locked'] if r=='cold' else ['open' if j<=1200 else 'blind'])
                    for c in contexts:
                        d,states=testnet(net,c)
                        d['net_pay']=(d['both_forecasts'] if c=='open' else .75)-(0 if r=='neutral' or (r=='ledger' and c=='locked') else d['spent'])
                        rows.append(dict(index=i,role=r,step=j,mode=c,**d))
                        if j in (1200,1800):
                            for k,v in states.items():archive.setdefault(r+'_'+c+'_'+k,[]).append(v)
    write('runs',runs);write('training',events);write('individual',rows)
    np.savez_compressed('results/states.npz',**{k:np.stack(v) for k,v in archive.items()})
    describe(rows)
if __name__=='__main__':run()
