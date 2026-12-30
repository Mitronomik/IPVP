"""Saved evidence audit with separate recurrent computation, rollout and action selection."""
from world import *
def verify(u):
    n=len(u['d']);ix=np.arange(n)
    v=F[u['s'][:,None],u['h'][:,None],u['ids']]
    src=u['src'];q=u['q'];length=v.shape[1]
    assert np.all((v>0).sum(1)==length//4)
    assert np.all((src==q[:,None]).sum(-1)==length//4)
    assert np.all((src[0]!=src[1]).sum(1)==2)
    assert (v[ix,u['J']]>0).all() and (v[ix,u['K']]<0).all()
    seen=np.zeros((2,n),bool)
    for t in range(length):
        seen|=(v[:,t]>0)&(src[:,:,t]==q)
    assert not seen[0].any() and seen[1].all()
    marker=src[:,ix,u['J']]
    assert (marker[0]==-q).all() and (marker[1]==q).all()
    bit=np.where(q<0,u['bits'][:,0],u['bits'][:,1])
    return v,marker,bit
def mm(x,w):return np.einsum('...i,ij->...j',x,w)
def oldnet(v,u,seed):
    with np.load(local(32)/('raw/fit%d.npz'%seed)) as z:w=z['path'][-1]
    h=np.zeros(u['src'].shape[:2]+(12,))
    for j in range(v.shape[1]):
        t=np.stack(np.broadcast_arrays(v[:,j]/4,u['src'][:,:,j],u['q'],u['d']/16),-1)
        p=mm(np.dstack((t,h)),w[:384].reshape(16,24))+w[384:408]
        a,r=np.split(.5+.5*np.tanh(p/2),2,axis=-1)
        d=mm(np.dstack((t,h*r)),w[408:600].reshape(16,12))+w[600:612]
        h=(1-a)*h+a*np.tanh(d)
    return mm(h,w[612:636].reshape(12,2))+w[636:]
def dense(w,c,q,f):
    x=np.stack(np.broadcast_arrays(c,q,f),-1)
    h=np.tanh(mm(x,w[:48].reshape(3,16))+w[48:64])
    h=np.tanh(mm(h,w[64:320].reshape(16,16))+w[320:336])
    k=(len(w)-336)//17
    return mm(h,w[336:-k].reshape(16,k))+w[-k:]
def compare(a,b):
    err=abs(a-b).max()
    assert a.shape==b.shape and err<1e-10
    assert np.array_equal(a.argmax(-1),b.argmax(-1))
    return err
def main():
    check('LOCK.sha256')
    nets=[[read('fit%d_%d'%(j,s)) for s in SEEDS] for j in (1,2)]
    peak=0;count=0
    for stage in (1,2):
        for j,L in enumerate((8,12,16)):
            x=read('train%d_%d'%(stage,L));v,s,bit=verify(x)
            assert x['s'].min()>0
            idx=np.arange(len(bit));A=x['actual'];sl=slice(j*len(bit),(j+1)*len(bit))
            for i,seed in enumerate(SEEDS):
                c=oldnet(v,x,seed)[x['plan'],idx,0]
                er=abs(c-x['c'][i]).max();assert er<1e-10
                peak=max(peak,er);a=x['act'].copy()
                need=a==2
                if stage==2:
                    a[need]=dense(nets[0][i]['path'][-1],c[need],x['q'][need],s[A[need],idx[need]]).argmax(-1)
                got=np.where((a==1)|(A==1),bit,1)
                pay=40*got*bit-15*a-np.rint(10*x['fee'])*need
                assert np.array_equal(a,nets[stage-1][i]['fin'][sl])
                assert np.array_equal(pay,nets[stage-1][i]['pay10'][sl])
                count+=len(bit)
    print('training payoffs with starts',count,'max c error',peak,flush=True)
    stats={(r['panel'],int(r['block']),int(r['length']),int(r['seed']),float(r['fee']),r['method']):r for r in rows('profiles')}
    checks=0;worlds=0
    for b in BLOCKS:
        for panel,lens in GROUPS.items():
            for L in lens:
                x=read('test%d_%d'%(b,L));v,s,bit=verify(x)
                assert (x['s']==0).all()
                q=x['q'];n=len(q);worlds+=n
                for i,seed in enumerate(SEEDS):
                    old=oldnet(v,x,seed)
                    c=np.vstack((old[:,:,0],np.full((3,n),np.array([.05,.95,.5])[:,None])))
                    d=nets[0][i]['path'][-1];e=nets[1][i]['path'][-1]
                    last=dense(d,c[:,None],q,s)
                    first=dense(e,c[None],q,np.array(FEES)[:,None,None])
                    flip=dense(d,c[:2,None],-q,-s)
                    for key,z in [('old',old),('last',last),('first',first),('renamed',flip)]:
                        peak=max(peak,compare(z,x[key][i]))
                    for k,f in enumerate(FEES):
                        g=first[k].argmax(-1);h=last.argmax(-1)
                        for meth in ('native','D32','reserve','wait','check','plan_rule','neutral','inverted','no_probe'):
                            totals=np.zeros(6);joint=np.ones(n,bool);paired=np.ones(n,bool)
                            for p in (0,1):
                                for a in (0,1):
                                    weight=(4 if p==a else 1)/10
                                    j=4 if meth=='neutral' else p
                                    action=g[j]
                                    if meth=='D32':action=old[p].argmax(-1)
                                    if meth=='no_probe':action=first[k,p,:,:2].argmax(-1)
                                    if meth=='plan_rule':action=2 if f<(.5 if p else .3) else 1-p
                                    if meth in ['reserve','wait','check']:action={'reserve':1,'wait':0,'check':2}[meth]
                                    action=np.broadcast_to(action,(n,))
                                    last_a=h[j,a^(meth=='inverted')] if meth in ['native','neutral','inverted'] else 1-a
                                    fin=np.where(action==2,last_a,action)
                                    actual=np.where((fin==1)|bool(a),4,4*bit)
                                    loss=1.5*fin+f*(action==2)
                                    ev=np.where((fin==1)|bool(a),4,0)
                                    hit=fin==1-a
                                    joint&=hit;paired&=hit&(action==2)
                                    totals+=weight*np.array([(action==2).mean(),fin.mean(),hit.mean(),(ev-loss).mean(),(actual-loss).mean(),1])
                            row=stats[panel,b,L,seed,f,meth]
                            for tag,val in zip(('probe','reserve','accuracy','expected','actual','all4','probe4'),[*totals[:5],joint.mean(),paired.mean()]):
                                assert abs(float(row[tag])-val)<1e-11,(tag,val,row)
                            checks+=1
        print(b,'OK',flush=True)
    for row in rows('tests'):
        t=[r for r in rows('operands') if r['panel']==row['panel'] and r['test']==row['test']]
        scores=lambda key,keys:np.array([np.mean([float(r['diff']) for r in t if int(r[key])==k]) for k in keys])
        sv=scores('seed',SEEDS);bv=scores('block',BLOCKS)
        assert abs(bv.mean()-float(row['delta']))<1e-12
        assert int(row['passed'])==int(bv.mean()>0 and sum(sv>0)>=4 and sum(bv>0)>=10)
    print('bases',worlds,'profile rows',checks,'max error',peak)
    assert checks==len(stats)==13500 and worlds==7680
if __name__=='__main__':main()
