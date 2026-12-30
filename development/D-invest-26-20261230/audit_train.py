"""Re-index purchased returns and check censoring, update timing and training tapes."""
from market import *
from learner import *
def verify():
    allpay=[];contexts=[]
    for b in range(1001,1013):
        q=read(f'trainingMarket{b}')
        w,x,d=prior(f'lock{b}','who','x','budget')
        j=prior(f'out{b}','j')[0]
        g=prior(f'bank{b}','gaps')[0][:,0][w]
        panels=[]
        for r in range(8):
            a,h=draw(b,r,g)
            assert np.array_equal(q['a'][:,r],a) and np.array_equal(h,q['h'][r])
        for i,s in enumerate(SEEDS):
            orientation=[]
            for ci,fees in enumerate([(4,1),(1,4)]):
                gross=np.zeros((8,48))
                for slot,price in enumerate(fees):
                    size=d[i,ci,:,slot]//10
                    p=np.take_along_axis(q['a'][i,:,:,:,slot],size[None,None,:]-1,axis=1)[:,0]
                    xx=np.stack(np.broadcast_arrays(p,size,int(price==4)),axis=-1)
                    take=score(read(f'B{s}'),xx)>0
                    y=j[i,:,slot]
                    gross+=.5*take*np.where(y<0,price*y,y)
                orientation.append(gross-.005)
            panels.append(np.stack(orientation,axis=1))
        assert np.array_equal(q['y'],np.stack(panels))
        allpay.append(q['y']);contexts.append(context(x)[:,:2])
    pay=np.concatenate(allpay,axis=-1);X=np.concatenate(contexts,axis=2)
    for i,s in enumerate(SEEDS):
        stream=read('stream'+str(s))
        panels=stream['panels'];c=np.take_along_axis(stream['orientation'],panels,1)
        assert np.array_equal(X[i,c,panels].reshape(-1,14),stream['x'])
        y=pay[i,np.arange(8)[:,None],c,panels].ravel()
        for arm in ARMS:
            z=read(arm+str(s))
            mask=np.isfinite(z['label'])
            assert np.array_equal(z['label'][mask],y[mask])
            assert np.array_equal(z['buy'],(z['pred']>0)|((arm=='Probe')&(stream['coins'].ravel()<.15)))
            assert np.array_equal(mask,z['buy']) if arm!='Full' else mask.all()
            assert mask[z['replay']].all()
            ends=np.arange(48,4609,48);ends=ends[mask.cumsum()[ends-1]>0]
            assert (z['replay']<np.repeat(ends,4)[:,None]).all()
            print(s,arm,len(y),mask.sum(),z['replay'].size,'OK')
if __name__=='__main__':verify()
