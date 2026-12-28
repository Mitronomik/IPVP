"""Exploratory audit of the first departure and persistence. Uses archived trajectories only."""
from report import *
import free
def audit(group,dest):
    rows=[]
    for src,func,k in [('primary',seeds,0),('greedy',seeds,4),('free',free.seeds,0)]:
        for i in (range(5) if group=='pilot' else range(5,21)):
            g,_=func(i)
            m,w=read(ROOT/f'artifacts/fit_{g}.zip')
            d=read(ROOT/f'artifacts/exam_{g}.zip')[1]
            t=m['cut'];pr=w['pref'][t:,k]
            first=np.flatnonzero(pr!=0)
            step=int(first[0]) if first.size else len(pr)
            q=w['risk'][min(t+step,len(w['pref'])-1),k]
            rate=(pr[-64:]==2).mean()
            joint=measures(d['deployed'][k])['joint']
            success=(rate>=.8 and d['preferred'][k]==2 and joint>=.75 and abs(np.diff(d['h'][k])[0])>=1.30)
            rows.append(dict(series=src,seed=g,first_out=step+1 if first.size else -1,first_action=pr[step] if first.size else -1,
                  first_q_old=q[0],first_q_wait=q[1],first_q_probe=q[2],
                  earlier_paid_batches=int((w['counts'][:t+step,k,2]>0).sum()),
                  paid_batches=int((w['counts'][t:,k,2]>0).sum()),prefer_probe=int((pr==2).sum()),
                  changes_after_departure=int((np.diff(pr[step:])!=0).sum()),joint=joint,new_method=int(success),
                  matched_blocked=int(np.array_equal(pr,w['pref'][t:,3])) if src!='greedy' else '',
                  blocked_paid=int(w['counts'][t:,3,2].sum()) if src!='greedy' else '',
                  blocked_late_loss=w['actual_loss'][-64:,3].mean() if src!='greedy' else '',
                  blocked_late_est_defer=w['risk'][-64:,3,1].mean() if src!='greedy' else '',
                  blocked_late_est_probe=w['risk'][-64:,3,2].mean() if src!='greedy' else '',
                  blocked_late_wait=(w['pref'][-64:,3]==1).mean() if src!='greedy' else '',
                  blocked_exam_unsure=measures(d['deployed'][3])['unsure'] if src!='greedy' else ''))
        sub=[r for r in rows if r['series']==src]
        print(group,src,'tried',sum(r['paid_batches']>0 for r in sub),'found',sum(r['new_method'] for r in sub),
              'first probe',sum(r['first_action']==2 for r in sub),'always same actions as blocked',sum(r['matched_blocked']==1 for r in sub) if src!='greedy' else '-')
    export(dest/group/'trajectory.csv',rows)
if __name__=='__main__':
    for group in ('pilot','main'):audit(group,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/contrast')
