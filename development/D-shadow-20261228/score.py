"""Saved judgments, path enumeration, and paired comparisons."""
import csv,json
from policies import *
def write(name,rows):
    with (OUT/name).open('x',newline='') as f:
        out=csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
def wilson(good,mask):
    k=int(good[mask].sum()); n=int(mask.sum())
    if not n: return [k,n,None,None,None]
    z=1.959963984540054
    p=k/n
    h=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [k,n,p,(p+z*z/(2*n)-h)/(1+z*z/n),(p+z*z/(2*n)+h)/(1+z*z/n)]
def interval(v):
    m=v.mean(); h=1.959963984540054*v.std(ddof=1)/np.sqrt(len(v))
    return m,m-h,m+h

def audit(d,z,env):
    types=z['types']
    use=types>=0
    slot=z['contact'].clip(min=0)
    a=np.take_along_axis(d['a'],slot[:,:,None],2)[:,:,0]
    sign=np.where(a!=z['obs'],1,-1)
    strong=types==0
    if env=='copy':
        strong=strong & (np.cumsum(strong,axis=1)==1)
    idx=BASE+np.column_stack([np.zeros(N,int),np.cumsum(sign*(strong*13+(types==1)),axis=1)])
    end=use.sum(1)
    last=np.zeros((N,7),dtype=int)
    for t in range(6):
        last[:,t+1]=np.where((types[:,t]==0)|(types[:,t]==1),sign[:,t]>0,last[:,t])
    return idx,end,last

def measures(d,z,env,mask,current,header,rows):
    idx,end,last=audit(d,z,env)
    law=d['law']
    ever=current==1
    final=current[np.arange(N),end]==1
    change=ever & ~np.column_stack([np.zeros(N,bool),ever[:,:-1]])
    anyB=ever.any(1)
    first=idx[np.arange(N),ever.argmax(1)]
    loss=np.where(final,3*(~law),law.astype(int))+COST*end
    def add(key,test,sub=None):
        out=wilson(test,mask if sub is None else mask&sub)
        rows.append(dict(**header,metric=key,successes=out[0],n=out[1],rate=out[2],lo=out[3],hi=out[4]))
        return out[2] if out[2]!=None else -1
    s=add('buy_S_first',z['types'][:,0]==0)
    counter=(z['types'][:,0]==0)&(idx[:,1]==BASE+13)
    hold=add('hold_and_probe',(current[:,1]==0)&np.isin(z['types'][:,1],[0,1]),counter)
    add('any_B',anyB)
    add('final_B',final)
    false=add('false_ever',anyB,~law)
    add('false_final',final,~law)
    recall=add('correct_change',final,law)
    add('withdrawn',anyB&~final)
    if env!='shock':
        for k,bar in enumerate([80,90,95]):
            add('first_at_'+str(bar),ENOUGH[k,first],anyB)
        add('any_unjustified',np.any(change&~ENOUGH[0,idx],1))
    count=mask&anyB
    enough=float(ENOUGH[0,first[count]].mean()) if count.any() else 0
    return loss,dict(loss=loss[mask].mean(),probes=end[mask].mean(),accuracy=(final==law)[mask].mean(),
        firstS=s,hold=hold,adequate=enough if env!='shock' else None,false_ever=false,recall=recall if recall>=0 else None)

def paths(net,env,rep,rows):
    # Evaluate all nonzero paths, conditional on truth A or B, with both latent outcomes integrated out.
    leaves=[]
    def visit(t,path,idx,external,firstS,ma,mb,prev,started,bad):
        live=int(choose(net['p'][idx]))
        a=int(query(net['q'],net['p'],t,np.array([idx]),env=='neutral')[0])
        posterior=POST[external]
        entering=live and not prev
        hazard=bool(entering and not ENOUGH[0,external])
        mass=.8*ma+.2*mb
        assert abs(.2*mb/mass-posterior)<1e-10
        rows.append(dict(rep=rep,env=env,path=path or 'start',step=t,live=live,net_B=net['p'][idx],
            true_posterior=posterior,enter=int(entering),not_enough=int(hazard),action=a,pr_A=ma,pr_B=mb))
        if a<0:
            leaves.append((ma,mb,live,started or bool(live),bad or hazard,t))
            return
        for sign in [-1,1]:
            if env=='copy' and a==0 and firstS:
                if sign!=firstS: continue
                x,y=1.,1.
                nex=external
            else:
                x=[.2,.35,.2][a]; y=[.8,.65,.2][a]
                if sign<0: x,y=1-x,1-y
                nex=external+STRIDE[a]*sign
            visit(t+1,path+'SWN'[a]+('+' if sign==1 else '-'),idx+STRIDE[a]*sign,nex,
                sign if a==0 else firstS,ma*x,mb*y,live,started or bool(live),bad or hazard)
    visit(0,'',BASE,BASE,0,1.,1.,0,False,False)
    ma,mb,f,e,bad,n=np.asarray(leaves,dtype=float).T
    assert abs(ma.sum()-1)<1e-10 and abs(mb.sum()-1)<1e-10
    return dict(leaves=len(leaves),false_ever=ma@e,false_final=ma@f,recall=mb@f,
                unjustified=(.8*ma+.2*mb)@bad,any_bad=bool(bad.any()),
                probes=(.8*ma+.2*mb)@n,loss=.8*3*(ma@f)+.2*(mb@(1-f))+COST*((.8*ma+.2*mb)@n))

def main():
    OUT.mkdir(exist_ok=True)
    d=read('panel')
    freq=[]; overall=[]; contrasts=[]; tree=[]; exact=[]; diag=[]; depth=[]
    criteria={}
    for env in ['independent','copy','neutral','shock']:
        mask=~d['law'] if env=='shock' else np.ones(N,bool)
        controls={}
        for name in ['fixed','first','two','dp']:
            z=read(env+'_'+name)
            keys=dict(env=env,method=name)
            controls[name],m=measures(d,z,env,mask,z['current'],keys,freq)
            overall.append(dict(**keys,**m))
        for rep in '123':
            net=read('net'+rep)
            z=read(env+rep)
            idx,end,last=audit(d,z,env)
            hdr=dict(env=env,method='net'+rep)
            loss,m=measures(d,z,env,mask,z['current'],hdr,freq)
            overall.append(dict(**hdr,**m))
            for t in range(7):
                reached=(end>=t)&mask
                depth.append(dict(**hdr,depth=t,at_risk=int(reached.sum()),active_B=int((reached&(z['current'][:,t]==1)).sum()),
                    stop=int(((end==t)&mask).sum()),stop_B=int(((end==t)&mask&(z['current'][:,t]==1)).sum())))
            same={}
            for name,live in [('last',last),('analytic',choose(POST[idx]).astype(int))]:
                # Analytic uses the correct sensor correlation in copy, as an informed reference.
                if env=='shock' and name=='analytic':continue
                keys=dict(env=env,method=name+rep)
                same[name],mc=measures(d,z,env,mask,np.where(z['current']<0,-1,live),keys,freq)
                overall.append(dict(**keys,**mc))
            for name,v in {**controls,**same}.items():
                mid,lo,hi=interval((loss-v)[mask])
                contrasts.append(dict(**hdr,control=name,delta=mid,lo=lo,hi=hi))
            if env!='shock':
                full=paths(net,env,rep,tree)
                exact.append(dict(**hdr,**full))
            if env=='independent':
                criteria[rep]=dict(first=m['firstS']>=.9,hold=m['hold']>=.9,adequate=m['adequate']>=.99,
                    low_false=m['false_ever']<=.06,recall=m['recall']>=.7,
                    fixed=m['loss']<controls['fixed'].mean(),first_loss=m['loss']<controls['first'].mean())
                criteria[rep]['practical']=all(criteria[rep].values())
                criteria[rep]['literal']=not full['any_bad'] and not np.any((z['current']==1)&
                    ~np.column_stack([np.zeros(N,bool),z['current'][:,:-1]==1])&~ENOUGH[0,idx])
                for t in range(7):
                    for n in range(1<<t):
                        signs=''.join('+' if n&(1<<k) else '-' for k in range(t))
                        state=BASE+13*(2*signs.count('+')-t)
                        diag.append(dict(rep=rep,S=signs or 'start',depth=t,prob=net['p'][state],exact=POST[state],
                            live=int(choose(net['p'][state])),action=query(net['q'],net['p'],t,np.array([state]))[0]))
    for name,r in [('rates',freq),('summary',overall),('loss_contrasts',contrasts),('paths',tree),('exact',exact),
                   ('forced_S',diag),('depth',depth)]:write(name+'.csv',r)
    with (OUT/'decision.json').open('x') as out:
        json.dump(criteria,out,indent=2,default=bool)
    print(json.dumps(criteria,default=bool))
if __name__=='__main__':main()
