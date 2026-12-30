"""Descriptive decomposition of the registered results. No policy forward calls."""
from exam import *
from collections import Counter
def inspect():
    check()
    lut=read('lookup');v=lut['values'];wait=lut['wait']
    paths=[];stats=[];examples=[];clock=[];totals=[];counts=[];risk=[]
    pooled=np.zeros((5,10,6),'i8')
    delays=[];quiet=[];last=[]
    for b in BLOCKS:
        d=read(f'exam{b}');z=read(f'delay{b}')
        t=d['T'].astype(int)
        pooled+=d['paid2'].sum((-1,-2))
        delays.append(z['first']);quiet.append(z['noise_first']);last.append(z['censored'])
        for i,s in enumerate(SEEDS):
            for r,h in enumerate(t):
                tag=dict(block=b,seed=s,stream=r)
                key=d['state'][i,0,1,r,h];age=d['age'][i,0,1,r,h]
                gap=int(wait[i,0,key,age]);no=z['censored'][i,0,r]
                head=d['buy'][i,0,1,r,:h]
                stopped=len(head)-np.flatnonzero(head)[-1]-1 if head.any() else len(head)
                assert no==(gap<0) and (no or z['first'][i,0,r]==gap)
                assert z['pause'][i,0,r]==(stopped>=3)
                after=z['quick'][i,0,r]
                paths.append(dict(**tag,T=h+1,id=key,bits=bin(key)[3:],age=age,skips=stopped,opens_after=gap,
                    paused=int(stopped>=3),quick=int(after),trapped=int(no)))
                if not examples and after and head.any():
                    earlier=np.flatnonzero(head)[-1];first=h+gap
                    rec=d['buy'][i,0,1,r];base=d['buy'][i,0,0,r]
                    if -1 in d['signal'][1,r,earlier] and (rec!=base).any() and earlier>=h-12:
                        for j in range(earlier,min(96,first+13)):
                            for y in range(2):
                                a=d['state'][i,0,y,r,j];ag=d['age'][i,0,y,r,j];buy=d['buy'][i,0,y,r,j]
                                examples.append(dict(**tag,T=h+1,t=j+1,world=ENVS[y],state=a,history=bin(a)[3:],
                                 age=ag,forecast=v[i,0,a,ag],open=int(buy),pay=d['paid2'][i,0,y,r,j]/2,
                                 signal=''.join('+' if x==1 else '-' for x in d['signal'][y,r,j] if buy and x)))
    for p,name in enumerate(METHODS):
        cash=pooled[:,p,:].sum(0)/(2*5*12*64*96)
        a=np.concatenate(delays,-1)[:,p].ravel()
        z=np.concatenate(quiet,-1)[:,p].ravel()
        l=np.concatenate(last,-1)[:,p].ravel()
        totals.append(dict(policy=name,mix=cash[:2].mean(),**dict(zip(ENVS,cash)),first16=(a<16).mean(),
            avg_capped16=np.minimum(a,16).mean(),noise_capped16=np.minimum(z,16).mean(),none=l.sum()))
        for j in range(17):
            counts.append(dict(policy=name,lag=j if j<16 else '>=16 or censored',actual=int((np.minimum(a,16)==j).sum()),
                            same_noise_budget=int((np.minimum(z,16)==j).sum())))
        for q in range(101):
            risk.append(dict(policy=name,share=q/100,net=cash[0]+q/100*(cash[1]-cash[0])))
    ev=rows('events')
    for s in SEEDS:
        sample=[r for r in paths if r['seed']==s]
        gap=Counter(int(r['skipped']) for r in ev if r['policy']=='Native' and int(r['seed'])==s)
        for k in range(3,17):clock.append(dict(seed=s,refusals=k,events=gap[k]))
        stats.append(dict(seed=s,noise_events=sum(gap.values()),paused=sum(r['paused'] for r in sample),quick=sum(r['quick'] for r in sample),
            trapped=sum(r['trapped'] for r in sample),unreachable_after_reset=int((wait[SEEDS.index(s),0,1:,0]<0).sum())))
    write('cases',paths);write('coverage',stats);write('gaps',clock);write('example',examples)
    write('mixture',risk);write('overall',totals);write('first',counts)
    print('OK',len(paths),'state-to-latency checks',len(examples),'example rows')
    print('traps including history/time',Counter((r['seed'],r['id'],r['bits']) for r in paths if r['trapped']))
    print('all times',Counter(r['opens_after'] for r in paths))
    print('paused',Counter(r['opens_after'] for r in paths if r['paused']))
    for i in [7,5]:
        y=totals[0]['Recovery']-totals[i]['Recovery'];x=totals[0]['Noise']-totals[i]['Noise']
        print('break even vs',METHODS[i],x/(x-y))
if __name__=='__main__':inspect()
