"""Reproduce the extensions without simulator outcomes in the weight update."""
from pathlib import Path
import sys,zipfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'secondary'))
from extend import restore,arr,read,stream,batch,packed
from replay import verify
def validate(i,variant):
    base=4100000+101*i
    nets=restore(base)
    with zipfile.ZipFile(f'secondary/artifacts/{variant}_{base}.zip') as z:
        assert z.testzip() is None
        r=arr(z,'receipt');logs=arr(z,'log');lengths=arr(z,'lengths')
        assert len(logs)==2400 and lengths.max()==(5 if 'longer' in variant else 3)
        with zipfile.ZipFile(f'artifacts/changed_{base}.zip') as orig:
            assert np.array_equal(arr(orig,'receipt'),r)
            assert np.array_equal(arr(orig,'lengths')+2*int('longer' in variant),lengths)
        for j,x,c,sim,d in stream(base,variant):
            xx,cc,o=read(logs[j],len(x),len(c))
            assert np.array_equal(xx,x) and np.array_equal(sim,r[j])
            g,a,y,t,w=o
            use=g==2
            assert np.array_equal(cc[:,use],c[:,use]) and np.all(g<=2)
            assert np.array_equal(logs[j],packed(x,c,o))
            assert not y[~use].any() and not a[:,~use].any() and np.array_equal(t[~use],g[~use])
            ok=(sim%2).astype(bool)
            for k in range(len(c)):ok&=(c[k]==(a[k]^(a[k-2] if k>=2 else 0)))
            assert np.all(y[use]==np.where(ok,sim//4%2,sim//2%2)[use])
            assert np.all(w==np.where(t,sim//16%2,sim//8%2))
            if 'greedy' in variant:assert all(not mask.any() for mask,draw in d)
            for net in nets:
                batch(net,xx,cc,observed=o)
                net.step()
            if j+1 in [120,400,1200]:verify(nets,z,str(j+1))
        verify(nets,z,'final')
        print(base,variant,'exact',flush=True)
if __name__=='__main__':validate(int(sys.argv[1]),sys.argv[2])
