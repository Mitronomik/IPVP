"""Descriptive analysis on the actual histories. No test policy learning or inference."""
from score36 import *
def extra():
    counts=[];profiles=[];stages=[]
    for b in BLOCKS:
        t=read(f'tape{b}');p,m,y,a,live=prev.environment(t,'Main')
        d=read(f'Main{b}')
        uniform=np.where((m[...,:3]==1)&(a[...,None]==0),-.1,y[...,:3]/10.).mean(-1)
        archive=[]
        for i,arm in enumerate(ARMS):
            for j,stage in enumerate(STAGES):
                for k,mode in enumerate(MODES[:3]):
                    for r,seed in enumerate(SEEDS):
                        meta=dict(arm=arm,stage=stage,mode=mode,seed=seed,block=b)
                        z=d['selected'][i,j,k,r];act=z%4;buy=act<3
                        failed=np.zeros((*p.shape[1:],3),bool)
                        events=np.zeros((3,4),int)
                        at=np.zeros_like(p[0]);route=[]
                        for h in range(64):
                            choice=np.where(buy[h],at,3)
                            route.append(choice)
                            bad=np.take_along_axis(y[h],choice[...,None],-1)[...,0]<0
                            at=(at+(bad&buy[h]))%3
                            if h<36:continue
                            same=act[h,...,None]==np.arange(3)
                            if h>=48:
                                q=failed.sum(-1)
                                assert (q<=2).all()
                                seen=(same&failed).any(-1)
                                for f in range(3):
                                    ix=q[:,1:]==f
                                    events[f]+=np.array([ix.sum(),buy[h,:,1:][ix].sum(),
                                        (live[h]==act[h])[:,1:][ix].sum(),seen[:,1:][ix].sum()])
                            failed|=(z[h,...,None]>=8)&same
                            assert not (failed&(live[h,...,None]==np.arange(3))).any()
                        for n,(total,paid,direct,seen) in enumerate(events):
                            assert (n!=0 or seen==0) and (n!=2 or paid==direct+seen)
                            counts.append(dict(**meta,excluded=n,total=total,paid=paid,direct=direct,repeat=seen))
                        assert events[:,0].sum()==6144
                        cycle=np.array(route,dtype='u1')
                        assert np.array_equal(cycle<3,buy)
                        if k!=1:assert np.array_equal(cycle,d['alt'][3+(k==2)])
                        else:archive.append(cycle)
                        v=profile((p,m,y,a,live),t,'Main',cycle,uniform)[0]
                        assert v['paid_count']==events[:,1].sum()
                        profiles.append(dict(**meta,**v))
        stages.append(np.array(archive).reshape(2,2,5,64,6,3,32))
    save('matched',actions=np.array(stages))
    def sums(cols):
        groups=defaultdict(lambda:np.zeros(4,int))
        fields=('total','paid','direct','repeat')
        for r in counts:
            groups[tuple(r[k] for k in cols)]+=np.array([r[f] for f in fields])
        return [dict(zip(cols,key),**dict(zip(fields,vals))) for key,vals in groups.items()]
    cols=['arm','stage','mode']
    write('evidence',counts);write('evidence_totals',sums(cols+['excluded']))
    write('evidence_seed',sums(cols+['seed','excluded']))
    write('matched',profiles);write('matched_summary',group(profiles,cols))
    print('OK',len(counts),'evidence strata',len(profiles),'cost-matched profiles')
if __name__=='__main__':extra()
