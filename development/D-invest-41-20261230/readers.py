"""D40 FreeCut, frozen. Equivalent two-key attention and D40 policy."""
import numpy as np
from pathlib import Path
import itertools,hashlib,sys
def main():
    for line in Path('D40.sha256').read_text().splitlines():
        sha,p=line.split('  ')
        assert hashlib.sha256((Path(sys.argv[1])/p).read_bytes()).hexdigest()==sha
        if p.startswith('raw'):assert Path(p).read_bytes()==(Path(sys.argv[1])/p).read_bytes()
    tags=np.array([v for v in itertools.product((-1,1),repeat=4) if np.prod(v)==1],float)
    pairs=np.array([(u,v) for u in tags for v in tags if u@v==0])
    l,i,x,y,s=np.indices((2,48,3,3,2)).reshape(5,-1)
    keys=pairs[i].copy();keys[l==1,:,0]*=-1
    mem=np.column_stack([np.eye(3),1-np.eye(3)])[np.column_stack([x,y])]
    q=keys[np.arange(len(i)),s]
    data={}
    for seed in (11,23,37,41,53):
        with np.load(f'raw/fitFreeCut{seed}.npz') as f:v=f['path'][-1]
        A,b,C,d,W=np.split(v,[510,595,935,939])
        delta=keys[:,0]-keys[:,1]
        alpha=1/(1+np.exp(-((q@W.reshape(4,4))*delta).sum(1)))
        inp=alpha[:,None]*mem[:,0]+(1-alpha[:,None])*mem[:,1]
        logits=np.tanh(inp@A.reshape(6,85)+b)@C.reshape(85,4)+d
        pred=logits[:,:3].argmax(1)
        shape=(2,48,3,3,2)
        data['logits'+str(seed)]=logits.reshape(*shape,4)
        data['mass'+str(seed)]=np.where(s==0,alpha,1-alpha).reshape(shape)
        data['id'+str(seed)]=pred.reshape(shape).astype('i1')
        print(seed,len(s),(pred==np.where(s==0,x,y)).sum(),data['mass'+str(seed)].min())
    with open('raw/readers.npz','xb') as f:np.savez_compressed(f,**data)
    for k,a in data.items():
        if k.startswith('id'):assert np.array_equal(a.ravel(),np.where(s==0,x,y))
if __name__=='__main__':main()
