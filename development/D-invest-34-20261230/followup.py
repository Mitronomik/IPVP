"""One-step isolated changes to negative feedback on saved native prefixes."""
from agent import *
from collections import defaultdict
def group(rows_,keys):
    parts=defaultdict(list)
    for r in rows_:parts[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{j:sum(row[j] for row in z) for j in z[0] if j not in (*keys,'block','seed')}) for k,z in parts.items()]
def main():
    report=[];choices=[];summaries=[]
    for b in BLOCKS:
        t=read('test%d'%b)
        rec=np.full((4,5,T-1,2,64),-1,dtype='i1')
        for j,panel in enumerate(PANELS):
            p,m,pay,a,good=env(t,panel);p=p[:,64:]
            for i,seed in enumerate(SEEDS):
                w=restore(read('fit%d'%seed)['path'][-1])
                z=t['selected'][j,0,i,:,1:].reshape(T,-1).astype(int)
                act=z%4;msg=(z//4)%2;neg=z>=8
                score=np.where(msg==0,25,np.where(neg,-40,40))-(act!=3)
                after=np.arange(T-1)[:,None]>=np.tile(t['tau'],2)
                eligible=(act[:-1]<3)&after&neg[:-1]
                h=np.zeros((128,12));x=obs(p);idx=np.arange(128)
                changed=np.full((T-1,128),-1,dtype='i1')
                for k in range(T):
                    if k:
                        sel=eligible[k-1]
                        if sel.any():
                            y=x[k,sel].copy()
                            assert (y[:,7]==-41/40).all()
                            y[:,7]=39/40
                            changed[k-1,sel]=step(w,y,h[sel])[1][:,:4].argmax(1)
                    h,y,_=step(w,x[k],h)
                    assert np.array_equal(y[:,:4].argmax(1),act[k])
                    feedback(x,k,idx,act[k],msg[k],score[k])
                assert np.array_equal(changed>=0,eligible)
                rec[j,i]=changed.reshape(T-1,2,64)
                base=dict(panel=panel,block=b,seed=seed)
                for named,mask in [('old',act[:-1]==0),('spare',act[:-1]>0)]:
                    e=mask&eligible;num=e.sum()
                    d=act[:-1];true=act[1:];other=changed
                    def leave(v):return (d!=v)&e
                    def spare(v):return leave(v)&((v==1)|(v==2))
                    for scope,sub in [('all',e),('first',e&(np.cumsum(e,axis=0)==1))]:
                        report.append(dict(**base,source=named,scope=scope,n=int(sub.sum()),
                             actual_leave=int((sub&leave(true)).sum()),masked_leave=int((sub&leave(other)).sum()),
                             actual_spare=int((sub&spare(true)).sum()),masked_spare=int((sub&spare(other)).sum()),
                             changed=int((sub&(true!=other)).sum()),trigger=int((sub&leave(true)&~leave(other)).sum()),
                             prevent=int((sub&~leave(true)&leave(other)).sum()),
                             sessions_with_leave=int(np.any(sub&leave(true),axis=0).sum())))
                tail=act[-16:];sp=(tail==1)|(tail==2)
                choices.append(dict(**base,total=tail.size,old=int((tail==0).sum()),first_port=int((tail==1).sum()),
                            second_port=int((tail==2).sum()),skip=int((tail==3).sum()),spare=int(sp.sum()),
                            right_spare=int((sp&(tail==good[-16:,64:])).sum())))
        summaries.append(rec)
    save('isolated',changed=np.stack(summaries))
    for title,items,keys in [('loss',report,['panel','source','scope']),('ports',choices,['panel'])]:
        write(title,items);write(title+'_seeds',group(items,keys+['seed']));write(title+'_summary',group(items,keys))
    print('one-step interventions',int((np.array(summaries)>=0).sum()))
if __name__=='__main__':main()
