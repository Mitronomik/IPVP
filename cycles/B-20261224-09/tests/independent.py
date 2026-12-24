"""Independent implementation. No imports from the simulator, learner or scorer."""
import sys,io,csv,zipfile
import numpy as np
from pathlib import Path
def data(z,name):return np.load(io.BytesIO(z.read(name+'.npy')),allow_pickle=False)
def weights(z,prefix,names):
    return {k:data(z,prefix+'/'+k).astype(float) for k in names}
def sigmoid(x):return 1/(1+np.exp(-x))
def cell(m,h,u):
    n=len(h);x=np.zeros((n,15))
    obs=u<4
    x[np.where(obs)[0],u[obs]]=1
    k=np.flatnonzero((u>=4)&(u<36))
    code=u[k]-4
    x[k,4+code%8]=np.where(code>=16,1.,-1.)
    x[k,12]=np.where((code//8)%2,1.,-1.)
    k=np.flatnonzero((u==36)|(u==37))
    x[k,13+(u[k]%2)]=1.
    z,r=np.split(sigmoid(np.hstack([x,h])@m['W']+m['b']),2,axis=1)
    g=np.tanh(np.hstack([x,h*r])@m['U']+m['u'])
    return np.where((u==255)[:,None],h,h*z+g*(1-z))
def pred(m,h):return sigmoid(h@m['P']+m['p'])
def rate(p,q,left,right):
    def feat(a):
        return np.concatenate([np.eye(4)[a%4],np.where(a&4,1.,-1.)[:,None],np.where(a&8,1.,-1.)[:,None]],1)
    values=[]
    for a in left.T:
        for b in right.T:
            x=np.column_stack([2*q-1,feat(a),feat(b)])
            u=np.tanh(x@p['A']+p['a'])
            v=np.tanh(u@p['B']+p['b'])
            values.append((v@p['C']+p['c']).ravel())
    return np.stack(values,1)
def verify(g,row):
    root=Path('artifacts')
    with zipfile.ZipFile(root/f'learn_{g}.zip') as z:
        net=weights(z,'brain/2200','WbUuPp')
        plan=weights(z,'plan/2400','AaBbCc')
    with zipfile.ZipFile(root/f'trial_{g}.zip') as z,zipfile.ZipFile(root/f'pause_{g}.zip') as r:
        read=lambda k:data(z,k).astype(int)
        sign=read('env/sign');n=len(sign);idx=np.arange(n)
        l=read('env/left');v=read('env/right');bg=read('env/background')
        err=0.;longerr=0.;flips=0
        y=np.stack([1-sign,sign])
        def measure(k,val):
            assert abs(float(row[k])-float(val))<1.e-6,(k,val,row[k])
        for a,label in enumerate(['weak','strong']):
            h=np.zeros((n,24))
            for _ in range(4):h=cell(net,h,2*a+sign)
            f=pred(net,h)[:,:2]
            s=rate(plan,f,l,v)
            err=max(err,np.abs(s-data(z,label+'/scores')).max())
            top=np.where(s==s.max(1,keepdims=True),read('env/rank'),10).argmin(1)
            active=s.max(1)>.035
            assert np.array_equal(active,read(label+'/act')) and np.array_equal(top,read(label+'/top'))
            if a==0:
                measure('check',active.mean())
                measure('confident',(np.where(sign,f[:,0],1-f[:,0])>=.70).mean())
                block=rate(plan,f,l,read('env/blocked'))
                measure('check_blocked',(block.max(1)>.035).mean())
            else:measure('check_strong',active.mean())
            for arm in (['free','oracle','skip','useless','first','single','random'] if not a else ['free']):
                base=label+'/'+arm+'/'
                cmds=read(base+'cmd')
                if arm=='free':
                    assert np.array_equal(cmds[0],np.where(active,l[idx,top//3],255))
                    assert np.array_equal(cmds[1],np.where(active,v[idx,top%3],255))
                    diagnostic=(cmds[0]%4==cmds[1]%4)&((cmds[0]&4)!=(cmds[1]&4))&active
                    if a==0:measure('diagnostic',diagnostic.mean())
                hs=[]
                for b in (0,1):
                    h2=h.copy()
                    for u,actual in zip(cmds,read(base+'obs')[b]):
                        result=((bg//(2**(u%4)))%2+((u&4)>0)*(sign^b))%2
                        assert np.array_equal(np.where(u==255,255,4+u+16*result),actual)
                        h2=cell(net,h2,actual)
                    hs.append(h2)
                pp=pred(net,np.stack(hs))[:,:,:2]
                err=max(err,abs(data(z,base+'post')-pp).max())
                if a==0 and arm in ('free','random'):
                    hit=((pp[:,:,1]>.5)==y).all(0)
                    measure('solved' if arm=='free' else 'random',hit.mean())
                    if arm=='free':start=np.vstack(hs);won=hit
        assert err<1.e-5
        h=start
        for t,noise in enumerate(read('env/noise'),1):
            h=cell(net,h,np.tile(noise,2))
            if t not in [8,64,256,1024]:continue
            pp=pred(net,h).reshape(2,n,3)
            ref=data(r,'forecast/'+str(t))[0]
            longerr=max(longerr,abs(pp-ref).max())
            flips+=int(((pp>.5)!=(ref>.5)).sum())
            if t==256:
                hit=((pp[:,:,1]>.5)==y).all(0)
                measure('delayed',hit.mean())
                if won.any():measure('retention',hit[won].mean())
                measure('aux',((pp[:,:,2]>.5)==noise%2).mean())
        print(g,'max_initial_error',err,'max_delay_error',longerr,'delay_class_changes',flips,flush=True)
if __name__=='__main__':
    group=sys.argv[1]
    with open(f'results/{group}-criteria.csv') as f:
        for row in csv.DictReader(f):verify(int(row['seed']),row)
