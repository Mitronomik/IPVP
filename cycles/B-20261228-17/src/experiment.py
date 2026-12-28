from world import *
def evaluation(a):
    rows=[]
    for r in range(R):
        m=a['runs'][r];data=a['arrays']
        t,e,k=m['start'],m['end'],m['target']
        def item(key):return data[f'{r}/'+key]
        for c,name in enumerate(CONTROLLERS):
            z=item('action')[:,c]
            x,y,s,h,u=z.T
            before=(x[t-48:t]==2).mean()
            during=(x[t+32:e]==2).mean()
            stable=(s[t+32:e]==2).mean()
            stable_end=(s[-96:]==2).mean()
            replace=(x[e-80:e]==k).mean()
            back=(x[-96:]==2).mean()
            false=(y[-96:]==2).mean()
            stay=(y[-96:]==k).mean()
            def joint(p):return np.mean((p[:,0]<=.25)&(p[:,1]>=.75))
            p=item('exam')[c,0]
            key=joint(p)
            def first(v):
                hit=np.flatnonzero(v)
                return int(hit[0])+1 if len(hit) else -1
            query=first(x[e:]==2);div=first(x[e:]!=y[e:])
            def sustained(v,delay=0):
                value=first(np.convolve(v.astype(int),np.ones(16,int),mode='valid')>=14)
                return value+15+delay if value>0 else -1
            delay=sustained(x[e:]==2)
            stop=before>=.8 and max(during,0)<=.10 and min(stable,stable_end)>=.8
            alt=replace>=.75 and key>=.75
            ret=back>=.80 and false<=.10 and stay>=.75 and 0<query<div and y[e+query-1]==2
            assert np.array_equal(u,y)
            costs=item('loss')[:,c];truth=item('truth_loss')[:,c]
            row=dict(seed=a['seed'],parent=a['parent'],stratum=a['stratum'],controller=name,story=r,
                     start=t,end=e,target=k,sign=m['polarity'][k-3],before=before,failed_A=during,stable_A=stable,
                     stable_final_A=stable_end,backup_B=replace,backup_w=item(str(e)+'/B')[c,0,k-3],
                     joint_B=key,inverted_B=joint(1-p),zero_B=joint(np.full_like(p,.5)),
                     joint_A=joint(item('exam_a')),return_A=back,false_A=false,permanent_B=stay,
                     first_test=query,first_difference=div,return_day=delay,
                     stop_day=sustained(x[t:e]!=2),backup_day=sustained(x[t:e]==k),
                     initial_age=first(x[t:e]>=3),tried_B=int((x[t:e]>=3).any()),
                     distinct_B=len(set(x[t:e][x[t:e]>=3])),wrong_B=int(((x[t:e]>=3)&(x[t:e]!=k)).sum()),
                     paid_A_failed=int((x[t:e]==2).sum()),paid_A_permanent=int((y[e:]==2).sum()),
                     cost_A_permanent=float((y[e:]==2).sum()*B*PRICES[2]),
                     masked_agrees=float((u==y).mean()),without_backup_wait=(h[-96:]==1).mean(),
                     without_backup_cost=PRICES[h[-96:]].mean(),without_backup_loss=costs[-96:,3].mean(),
                     during_cost=PRICES[x[t:e]].mean(),restored_cost=PRICES[x[-96:]].mean(),
                     permanent_cost=PRICES[y[-96:]].mean(),mean_loss=costs[:,0].mean(),
                     loss_during=costs[e-80:e,0].mean(),loss_restored=costs[-96:,0].mean(),
                     loss_permanent=costs[-96:,1].mean(),truth_during=truth[e-80:e,0].mean(),
                     truth_restored=truth[-96:,0].mean(),truth_permanent=truth[-96:,1].mean(),
                     stop=int(stop),replace=int(alt),return_ok=int(ret),complete=int(stop and alt and ret))
            rows.append(row)
    return rows
def archive(i):
    n=pool[i];return ROOT/f"artifacts/run_{n['seed']}.zip"
def run(i,mode):
    assert i in range(len(pool)) and mode in ('fit','verify')
    path=archive(i)
    if mode=='fit':assert not path.exists()
    info=pool[i];g=info['seed'];parent=parents(info)
    arrays=train(g)
    meta=dict(**info,controllers=CONTROLLERS,worlds=WORLDS,batch=B,exam=N,prices=PRICES.tolist(),
              practice=dict(generator=g+19,pop=POP,tasks=TASKS,steps=LEN,generations=GEN,elite=ELITE),runs=[])
    for r in range(R):
        m,data=trial(g,r,parent,arrays['policy'])
        meta['runs'].append(m)
        for k,v in data.items():arrays[f'{r}/{k}']=v
    if mode=='fit':save(path,meta,arrays)
    raw,obs=read(path);assert raw==meta
    same(arrays,obs)
    summary=evaluation(dict(**meta,arrays=obs))
    count=[sum(x['complete'] for x in summary if x['controller']==c) for c in CONTROLLERS]
    print(i,g,mode,'OK',*count,hashlib.sha256(arrays['policy'].tobytes()).hexdigest(),
          hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
