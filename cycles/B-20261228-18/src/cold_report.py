from report import write,select,bounds
from cold import *
def main(group,dest):
    wh=dest/group;wh.mkdir(exist_ok=True,parents=True)
    records=[];ranks=[];summary=[];gains=[]
    for i,inf in enumerate(POOL):
        if inf['group']!=group:continue
        info,x=read(path3(i));r=x['rank'];g=info['seed']
        for k,cond in enumerate(info['tests']):
            act=x['actions'][k]
            assert ((act<K).sum(2)==24).all()
            cal=act[0,0]<K
            role=np.take_along_axis(np.column_stack([r,np.full(N,K)]),act[0],1)[:,cal]
            fast=role>=2;nf=int(cal[:48].sum())
            one=fast[:,0].mean();a=fast[:,:nf].mean()
            b=(fast[:,nf:] if k==0 else ~fast[:,nf:]).mean()
            live,ignore=x['losses'][k].mean((1,2))/K
            replay=x['replay'][:,k].mean()/K
            key=dict(seed=g,origin=info['origin'],condition=cond)
            records.append(dict(**key,initial=one,first_half=a,second_half=b,live=live,ignore=ignore,replay=replay,
                        gain_ignore=ignore-live,gain_replay=replay-live,pass_all=int(b>.5 and live<min(ignore,replay)),
                        changed=(act[0][:,cal]!=act[1][:,cal]).mean(),late_live=x['losses'][k,0,:,48:].mean()/K,
                        late_ignore=x['losses'][k,1,:,48:].mean()/K))
            for j in range(4):
                z=(role==j).sum(1)
                ranks.append(dict(**key,initial_rank=j,checks=z.mean(),omitted=(z==0).mean(),rechecked=(z>1).mean()))
    for st in ('16','16F'):
        for cond in ('stable','switch'):
            sel=select(records,origin=st,condition=cond)
            key=dict(origin=st,condition=cond,n=len(sel))
            summary.append(dict(**key,passed=sum(v['pass_all'] for v in sel),
                   **{k:np.mean([v[k] for v in sel]) for k in list(sel[0])[3:] if k!='pass_all'}))
            for label in ('gain_ignore','gain_replay'):
                gains.append(dict(**key,metric=label,**bounds([v[label] for v in sel])))
            print(group,st,cond,'passed',summary[-1]['passed'],'of',len(sel))
    for k,data in [('systems',records),('ranks',ranks),('summary',summary),('comparisons',gains)]:write(wh/(k+'.csv'),data)
if __name__=='__main__':
    for group in ('pilot','main'):main(group,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/cold')
