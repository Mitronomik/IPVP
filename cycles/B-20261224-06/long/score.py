from persist import *
from measure import interval

def evaluate():
    rows=[];events=[];archive={};runs=[];changes=[];controls=[]
    for i in range(16):
        seed=6200000+i*101
        with zipfile.ZipFile(f'artifacts/long_{seed}.zip') as z:
            meta=json.loads(z.read('metadata.json'))
            runs.append({k:meta[k] for k in ['index','seed','env_seed','control_seed','seconds','status']})
            w=read(z,'world');v=read(z,'log')
            h=(w//8)%4;a=v%4
            a1,x1,ans1,_=unpack(read(z,'control_v'));a2,x2,ans2,_=unpack(read(z,'control_t'))
            controls.append(dict(index=i,readings_changed=(x1!=x2).sum(),predictions_changed=(ans1!=ans2).any(1).sum(),
                paid_choices_changed=(a1!=a2).sum(),identical_gradient_checked_in_replay=True))
            for lo,hi in zip(SHOTS,SHOTS[1:]):
                s=slice(lo-600,hi-600);hh=h[s];aa=a[s]
                miss=hh>0
                events.append(dict(index=i,begin=lo+1,end=hi,episodes=aa.size,one_missing=miss.sum(),
                   new=(miss&(aa==hh)).sum(),repeat=(miss&(aa==3-hh)).sum(),noise=(miss&(aa==3)).sum(),
                   skip=(miss&(aa==0)).sum(),known_buy=((~miss)&(aa>0)).sum(),
                   purchases=(aa>0).sum(),resource=.04*(aa>0).sum(),
                   no_skip_missing=((~(miss&(aa==0))).all(1)).sum(),net=.75*aa.size-.04*(aa>0).sum()))
            skips=[]
            for j in SHOTS:
                net=load(z,'switch',j)
                d,states=testnet(net,'blind')
                rows.append(dict(index=i,role='switch',step=j,mode='blind',**d,net_pay=.75-d['spent']))
                if d['skip']==1:skips.append(j)
                if j==4800:
                    for k,vv in states.items():archive.setdefault('switch_blind_'+k,[]).append(vv)
            changes.append(dict(index=i,first_skip_snapshot=min(skips) if skips else None,
                            last_skip_snapshot=max(skips) if skips else None,
                            final_skip=d['skip'],final_new=d['new'],final_other=d['noise']+d['repeat']))
    for name,arr in [('runs',runs),('individual',rows),('training',events),('change',changes),('noise',controls)]:write(name,arr)
    np.savez_compressed('results/states.npz',**{k:np.stack(v) for k,v in archive.items()})
    summary=[]
    for j in SHOTS:
        selected=[a for a in rows if a['step']==j]
        assert len(selected)==16
        vals={k:np.mean([a[k] for a in selected]) for k in ['new','repeat','noise','skip','spent','p_new','forced','inverted','hidden_accuracy','net_pay']}
        n=sum(a['new']==1 for a in selected)
        low,high=interval(n)
        summary.append(dict(step=j,episodes=j*128,always_new=n,always_skip=sum(a['skip']==1 for a in selected),
            lower95=low,upper95=min(1.,high),**vals))
    write('summary',summary)
    print(summary[-1])
if __name__=='__main__':evaluate()
