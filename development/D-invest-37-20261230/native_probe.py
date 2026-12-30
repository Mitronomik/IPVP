"""One forced success after a network's own six decisions in both regimes."""
from score import *
from audit import trace

def run():
    check()
    blocks=[read(f'block{b}') for b in BLOCKS]
    out=[];archive={}
    for arm in ARMS:
        for i,s in enumerate(SEEDS):
            model=read(f'fit{arm}{s}')['path'][-1]
            data=np.concatenate([d[arm][0,i].reshape(12,6,4,64).transpose(0,2,1,3).reshape(12,4,-1) for d in blocks],2)
            before=data[:6,0]
            assert (data[:6]==before[:,None,:]).all()
            active=np.tile(np.repeat(PERM[:,0],64),12)
            lost=before>=4
            marks=(lost[...,None]&((before%4)[...,None]==np.arange(3))).any(0)
            sel=np.flatnonzero(marks.sum(-1)==2)
            z=before[:,sel];true=active[sel]
            assert (marks[sel].argmin(-1)==true).all()
            last=z[5-(z>=4)[::-1].argmax(0),np.arange(len(sel))]%4
            archive[f'{arm}{s}_index']=sel
            archive[f'{arm}{s}_last']=last
            n=len(sel)
            assert n>0
            for port,ac in [('last',last),('other',3-last-true)]:
                choices=np.tile(np.vstack([z,ac,np.zeros_like(ac)]),(1,2))
                regime=np.arange(2*n)<n
                scores=trace(model,arm,'own',choices,regime)
                h=np.zeros((2*n,12));x=obs(regime,arm)
                for t in range(8):
                    h,y,_=step(restore(model),x[t],h)
                    assert np.allclose(scores[t],y[:,:3],atol=1e-10,rtol=0)
                    if t<7:update(x,t,choices[t]%4,np.where(choices[t]<4,1,-1),arm)
                first=scores[6].argmax(1).reshape(2,n)
                assert np.array_equal(first[0],data[6,0,sel]%4)
                for k in range(1,4):assert np.array_equal(first[1],data[6,k,sel]%4)
                p=probs(scores[7]).reshape(2,n,3);a,b=p.argmax(-1)
                archive[f'{arm}{s}_{port}']=p
                if 'S' not in arm:assert np.array_equal(a,b)
                out.append(dict(arm=arm,seed=s,port=port,n=n,chosen_G=(first[0]==ac).mean(),
                  chosen_R=(first[1]==ac).mean(),retain=(a==true).mean(),adopt=(b==ac).mean(),
                  change=(a!=b).mean(),joint=((a==true)&(b==ac)).mean()))
    save('own_prefix',**archive)
    write('own_prefix_seed',out);write('own_prefix',avg(out,['arm','port']))
    print('matched prefixes',sum(r['n'] for r in out)//2,'all tested actions agree')
if __name__=='__main__':run()
