import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from assess import *
def verify():
    rng=np.random.default_rng(133341)
    for pars in (MAIN,OTHER):
        tab=law(pars)
        e,s,p,k=pars
        assert abs(k+p-2*k*p-s)<1e-14
        assert np.allclose(tab[0].mean(0),tab[3].mean(0))
        v=paired(rng,pars)
        assert np.array_equal(v['truth_P']^v['common'],v['truth_S'])
        role=channel(v['c'])
        y=v['truth_P'][:,:,None]
        assert np.array_equal(bits(v['first']),np.where(role,y^v['odd_flip'][:,:,None],
            y^v['common'][:,:,None]^bits(v['pair_flip'])))
        print('matched first-view law',pars,'max difference',np.abs(tab[:3].mean(1)-tab[3:].mean(1)).max())
    exact=law(MAIN)
    for label in (0,1):
        odds=exact[[0,3],label,1]
        print('P(100 | truth, role 0), S and P',label,odds)
    for arm in ARMS:
        model=Network(133342,arm,'float64')
        data=train_data(rng)[:8,:31]
        loss,logits=model.loss(data)
        grad={k:v.copy() for k,v in model.g.items()}
        err=[]
        for k,orig in model.p.copy().items():
            for _ in range(3):
                vec=rng.normal(size=orig.shape);vec/=np.linalg.norm(vec)
                model.p[k]=orig+1.e-5*vec
                hi=model.loss(data)[0]
                model.p[k]=orig-1.e-5*vec
                lo=model.loss(data)[0]
                model.p[k]=orig
                err.append(abs((hi-lo)/2.e-5-(grad[k]*vec).sum()))
        assert max(err)<1.e-7
        altered=data.copy();altered[3:]^=56
        assert np.array_equal(model.loss(altered)[1][:4],logits[:4])
        for j in range(len(data)):
            assert np.array_equal(model.predict(data[:j+1]%8,data[:j]//8)[0][-1],logits[j])
        print(arm,'directions',len(err),'max gradient error',max(err),'no future readout leakage')
    assert np.array_equal(encode(bits(np.arange(8,dtype='uint8'))),np.arange(8))
    # Bayes formula via explicit enumeration at a tiny history.
    a=np.array([[7,2],[5,4],[0,3]],'uint8');b=np.array([[3,2],[5,1]],'uint8')
    est=reference(exact,a,b)
    for j in range(2):
        prob=np.zeros(2)
        for r,y1,y2,y3 in product(range(6),range(2),range(2),range(2)):
            prob[y3]+=exact[r,y1,a[0,j]]*exact[r,y1,b[0,j]]*exact[r,y2,a[1,j]]*exact[r,y2,b[1,j]]*exact[r,y3,a[2,j]]
        assert (prob[1]>=prob[0])==est[j]
    print('Bayes and packing checks passed')
if __name__=='__main__':verify()
