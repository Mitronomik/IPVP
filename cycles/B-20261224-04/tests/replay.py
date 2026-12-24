"""Reconstruct the active and observing GRUs solely from visible events."""
import io,zipfile,sys,json,copy
import numpy as np
from experiment import Agent,WINDOW,N,batch,unpack,episode,pack
def array(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def verify(nets,z,prefix):
    for role,model in zip(['agent','observer'],nets):
        for k,sub in [('g',model.g),('p',model.p)]:
            for field,v in sub.p.items():
                target=array(z,f'{prefix}/{role}/{k}/{field}')
                assert target.shape==v.shape and target.dtype==v.dtype and target.tobytes()==v.tobytes()
                assert np.isfinite(target).all()
def stage(nets,name,base):
    with zipfile.ZipFile(f'artifacts/{name}_{base}.zip') as z:
        assert z.testzip() is None
        m=json.loads(z.read('metadata.json'))
        length=array(z,'lengths');log=array(z,'log');r=array(z,'receipt')
        assert len(log)==len(r)==len(length)==(2100 if name=='initial' else 2400)
        assert np.min(length)==1 and np.max(length)==3 and log.shape[1]==N
        assert m['seed']==base+11+(name!='initial') and m['delay']==1+(name=='changed')
        rng=np.random.default_rng(m['seed'])
        for j,row in enumerate(log):
            x,c,o=unpack(row,WINDOW[j%6],length[j])
            g,a,y,t,w=o;use=g==2
            # Verify that a real simulator with matching seeds could emit the logged events.
            xx,cc,rr,_=episode(rng,j)
            assert np.array_equal(rr,r[j]) and np.array_equal(xx,x) and np.array_equal(cc[:,use],c[:,use])
            assert len(cc)==length[j] and np.array_equal(pack(x,c,o),row)
            assert (g<=2).all() and (g[~use]==t[~use]).all() and not y[~use].any()
            assert np.all(a[:,~use]==0)
            ok=(rr&1).astype(bool)
            for b in range(len(a)):
                prev=(a[b-m['delay']] if b>=m['delay'] else 0)
                ok&=(a[b]==(c[b]^prev))
            assert np.all(y[use]==np.where(ok,(rr>>2)&1,(rr>>1)&1)[use])
            assert np.all(w==np.where(t,(rr>>4)&1,(rr>>3)&1))
            for net in nets:
                batch(net,x,c,observed=o)
                net.step()
            if name!='initial' and j+1 in (120,400,1200):verify(nets,z,str(j+1))
        verify(nets,z,'final')
        print(base,name,'visible-only bitwise replay OK, maximum training length',length.max(),flush=True)
def run(i):
    base=4100000+101*i
    nets=[Agent(base),Agent(base+2)]
    stage(nets,'initial',base)
    stage(copy.deepcopy(nets),'changed',base)
    stage(nets,'stable',base)
if __name__=='__main__':run(int(sys.argv[1]))
