"""Exploratory breakdown after registered decision. Read saved outcomes only."""
from exam import *
from collections import Counter
def analyze():
    case=[];out=[];base=[];starts=[]
    for b in BLOCKS:
        d=read(str(b));r=d['order'][1,:5,0];risk=d['dead'][1,25,0];act=d['act'][1,:5,0]
        buy=np.unpackbits(d['bits'][1],axis=-1).astype(bool)
        mask=np.arange(1,97)>=d['c'][:,None]
        miss=~(buy[:,0]&mask).any(-1)
        ordinary=buy[:5,0]&(np.arange(96)!=d['special'][1,:5,0,None].transpose(0,2,1))
        restored=(ordinary[:,:,84:].sum(-1)>=8)&(buy[:5,0]&mask&d['plus'].any(-1)).any(-1)
        assert np.array_equal(miss[25],risk>=0)
        for k in np.flatnonzero(miss[25]):
            base.append(dict(block=b,stream=k,T=d['c'][k],hit=int((r[:,k]==risk[k]).sum()),
                        restored=restored[:,k].sum(),missed=miss[:5,k].sum()))
        for i,seed in enumerate(SEEDS):
            lock=(risk>=0)&(r[i]==risk);used=r[i]>=0
            starts.append(dict(block=b,seed=seed,orders=used.sum(),in_lock=lock.sum(),other=(used&~lock).sum(),
                    cancelled_or_late=(used&(d['special'][1,i,0]<0)).sum(),no_order=(~used).sum(),
                    **{'age'+str(TIMES[j]):(lock&(act[i]==j)).sum() for j in range(1,6)}))
        if b==1601:
            k=57
            for j in [0,5,10,15,20,25,31,32]:
                for t in range(96):
                    case.append(dict(policy=NAMES[j][0],t=t+1,T=d['c'][k],first=d['first'][1,j,0,k]+1,lock=d['dead'][1,j,0,k]+1,
                          order=d['order'][1,j,0,k]+1,actual=d['special'][1,j,0,k]+1,
                          bought=int(buy[j,0,k,t]),kind='extra' if d['special'][1,j,0,k]==t else ('regular' if buy[j,0,k,t] else 'skip')))
    write('example',case);write('threats',base);write('precision',starts)
    print('Restored by n starts',Counter(r['restored'] for r in base))
    print({k:int(sum(z[k] for z in starts)) for k in list(starts[0])[2:]})
    print('One-shot controls',[(z['policy'],z['first'],z['lock'],z['order'],z['actual']) for z in case[::96]])
    print('Twin orders',sum(int(r['order']) for r in rows('twin_summary') if r['peak']!='0'),'/ 960')
    print('same early vs original',sum(int(r['action'])==int(s['action']) for r,s in zip(rows('twins')[::13],rows('twins')[1::13])))
    for p in ['Full','Clock','FullFirst','Preview30','Repeat30','Timer','None']:
        profile=[x for x in rows('summary') if x['policy']==p and x['panel'].startswith('new')]
        print(p,'5-base mean',np.average([float(r['mix']) for r in profile],weights=[1,4]))
if __name__=='__main__':analyze()
