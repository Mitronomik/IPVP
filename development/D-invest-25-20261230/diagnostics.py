"""Saved-only decomposition. No change to decisions."""
from decide import *
def main():
    check_lock()
    counts=[];profile=[]
    for b in BLOCK:
        o=read(f'out{b}');h=read(f'lock{b}')
        for i,s in enumerate(SEEDS):
            for k,world in enumerate(('41','14')):
                net=o['net'][i,2,k].mean(-1)
                use=o['buy'][i,3,k]
                low,high=o['bb'][i,:,k]>0
                decide=o['take'][i,2,k]
                for keep in [False,True]:
                    q=net[use==keep]
                    counts.append(dict(block=b,seed=s,world=world,purchased=int(keep),n=len(q),
                        profit=int((q>0).sum()),loss=int((q<0).sum()),total=float(q.sum())))
                profile.append(dict(block=b,seed=s,world=world,n=low.size,low=int(low.sum()),high=int(high.sum()),
                    stricter=int((low&~high).sum()),relaxed=int((high&~low).sum()),
                    missed_good=int(((o['j'][i,:,None,:]>0)&o['take'][i,0,k]&~decide).sum()),
                    avoided_bad=int(((o['j'][i,:,None,:]<0)&o['take'][i,0,k]&~decide).sum())))
    write('selection_counts',counts);write('acceptance_counts',profile)
    for keep in (0,1):
        z=[r for r in counts if r['purchased']==keep]
        print(keep,{k:sum(r[k] for r in z) for k in ('n','profit','loss','total')})
    print({k:sum(r[k] for r in profile) for k in list(profile[0])[3:]})
    print('thresholds by observed length and price, median across seeds')
    grid=read('grid')
    for idx in range(3):
        q=grid['B'][:,idx]>0
        assert (np.diff(q.astype(int),axis=-1)>=0).all() and q.any(-1).all()
        print((idx+1)*10,np.median(grid['a'][q.argmax(-1)],0))
if __name__=='__main__':main()
