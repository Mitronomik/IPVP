"""Descriptive decomposition after opening the results. No refits."""
from trials import *
check()
g=read('grid');out=[]
for a,m,s in networks():
    z=read('probe'+key(a,m,s))
    for label,order in [('other',~g['seen']),('abcabc',g['seen'])]:
        mask=order.repeat(72)&(g['k']!=g['q']);k=g['k'][mask];q=g['q'][mask]
        for branch,v in z.items():
            logits=v[g['index'][mask]]
            p=probs(logits);pick=p.argmax(1);i=np.arange(len(k))
            out.append(dict(arm=a,mode=m,seed=s,order=label,branch=branch,n=len(k),
                 old=(pick==k).mean(),recent=(pick==q).mean(),other=(pick==3-k-q).mean(),
                 p_old=p[i,k].mean(),p_recent=p[i,q].mean()))
write('conflict_breakdown',out)
for a in ARMS:
 for label in ('other','abcabc'):
    z=[r for r in rows('diagnostic') if r['order']==label and r['mode']=='Conflict' and r['arm']==a]
    print(a,label,'Joint',sum(round(float(r['Joint'])*int(r['triplets'])) for r in z),'/',sum(int(r['triplets']) for r in z))
    for branch in ('G','B','Stay','Return','errB1','errB2','errReturn1','errReturn2'):
        rr=[r for r in out if r['arm']==a and r['mode']=='Conflict' and r['order']==label and r['branch']==branch]
        print(branch,*[f'{np.mean([r[n] for r in rr]):.6f}' for n in ('old','recent','other','p_old','p_recent')])
