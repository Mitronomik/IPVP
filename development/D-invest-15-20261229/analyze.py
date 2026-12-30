from common import *
from pathlib import Path
def latency(b,d):
    return np.min(np.where(b[:,d:],np.arange(H-d),H),axis=1)
def cycle(b,d):
    return (b[:,d-16:d].sum(1)<=4)&(latency(b,d)<16)&(b[:,-24:].sum(1)>=12)
def frac(x):return float(x.mean()) if len(x) else np.nan
def main():
    profiles=[];timing=[];totals=[];curves=[];gates=[];training=[];latencies=[]
    ab={};acc={}
    for s in B:
        for i in range(3):
            z=read(f'learn{s}_{i}')
            for j in range(16):
                buys=np.unpackbits(z['actions'][j],axis=2)
                val=z['reward20'][j].mean(1)/20
                training.append(dict(seed=s,generation=16*i+j+1,mean=val.mean(),best=val.max(),
                      positive=(val>0).sum(),empty=(~buys.any((1,2))).sum(),empty_elite=(~buys[z['elite'][j]].any((1,2))).sum(),
                      open=buys[:,:80].mean(),sealed=buys[:,80:].mean()))
    for p in sorted(Path('raw').glob('trace_*.npz')):
        key=p.stem[6:]
        trace=read('trace_'+key)
        b=np.unpackbits(trace['buy'],axis=2).astype(bool)
        pay=trace['reward20']/20
        subsets={'all':np.ones(2048,bool)}
        if key.startswith('A'):
            old=read(key.removesuffix('_frozen'))['old'].repeat(32)
            subsets.update(old_stop=old,other=~old)
        for group,m in subsets.items():
            f=b[:,m];y=pay[:,m]
            prefix=dict(policy=key,subset=group,n=m.sum())
            eligible=[];false=[]
            for j,d in enumerate(TAU):
                a=f[j]
                assert np.array_equal(a[:,:d],f[0,:,:d]) if j else True
                profiles.append(dict(**prefix,tau=d,any=frac(a.any(1)),first24=frac(a[:,:24].any(1)),
                     rate=frac(a),purchases=frac(a.sum(1)),gain=frac(y[j]),positive=frac(y[j]>0),
                     zeros=frac(y[j]==0),expected=frac(.3*a[:,d:].sum(1)-.1*a[:,:d].sum(1))))
                if group=='all':
                    for r,rate in enumerate(a.mean(0)):
                        curves.append(dict(policy=key,tau=d,round=r,rate=rate))
                if j==0:continue
                l=latency(a,d);base=latency(f[0],d)
                assert np.array_equal(l,base)
                yes=cycle(a,d);no=cycle(f[0],d)
                eligible.append(frac(yes));false.append(frac(no))
                timing.append(dict(**prefix,tau=d,quiet=frac(a[:,d-16:d].sum(1)<=4),
                    probe16=frac(l<16),miss=frac(l==H),delay_if_bought=frac(l[l<H]),
                    sustained=frac(a[:,-24:].sum(1)>=12),complete=frac(yes),
                    noise_complete=frac(no),recovery_only=frac(yes&~no)))
                if group=='all':
                    for t in range(H-d):
                        latencies.append(dict(policy=key,tau=d,delay=t,by_time=frac(l<=t)))
            total=frac(.8*y[0]+y[1:].sum(0)/15)
            base_rate=frac(f[0]);early=frac(f[0,:,:24].any(1))
            passed=(min(eligible)>=.6 and max(false)<=.1 and base_rate<=.2) if m.any() else None
            if group=='all':
                ab[key]=(np.array(eligible),early,base_rate,passed,total)
                acc[key]=.8*y[0]+y[1:].sum(0)/15
            totals.append(dict(**prefix,weighted=total,noise_rate=base_rate,first24=early,
                 min_complete=min(eligible),max_false=max(false),behavior=passed,profitable=total>0))
    diffs=[]
    for key,(t,p,r,ok,score) in ab.items():
        gain=acc[key]
        for other in ['stop','always','clock','follow','likelihood']:
            delta=gain-acc[other]
            diffs.append(dict(policy=key,against=other,difference=delta.mean(),win=frac(delta>0),tie=frac(delta==0)))
        if key.endswith('_open'):
            _,q,v,_,_=ab[key.replace('_open','_sealed')]
            td=ab[key.replace('_open','_deprived')][0]
            info=(p-q>=.5 and v<=.05 and min(t-td)>=.4)
            gates.append(dict(policy=key,behavior=ok,open_minus_sealed=p-q,sealed_rate=v,
                              min_advantage=min(t-td),information=info,joint=info and ok,profitable=score>0))
    for k,data in [('conditions',profiles),('cycle',timing),('delay',latencies),('weighted',totals),
                   ('by_round',curves),('criteria_B',gates),('training',training),('vs_controls',diffs)]:
        write(k,data)
if __name__=='__main__':main()
