"""Enumerate the complete local policy, and intervene on both observations."""
from report import *
import itertools
def make(group,dest):
    out=dest/group;out.mkdir(exist_ok=True,parents=True)
    maps=[];answers=[]
    for i in (range(5) if group=='pilot' else range(5,21)):
        g=seed(i)
        w=read(ROOT/f'artifacts/fit_{g}.zip')[1]
        z=read(ROOT/f'artifacts/exam_{g}.zip')[1]
        cue=np.repeat(np.arange(3),6)
        order=np.tile(np.array(list(itertools.permutations(range(3)))),(3,1))
        x=np.linspace(-2.,0.,1024,endpoint=False)
        final=-x
        for arm in ARMS:
            pol,fore=restore(g,w,arm)
            act=pol.actions(cue[:,None],order[:,None,:],np.ones(18))[0][:,0]
            for j in range(len(act)):
                maps.append(dict(seed=g,arm=arm,cue=cue[j],order=order[j].tolist(),button=act[j],
                                 symbol=order[j,act[j]] if act[j]!=3 else -1,required=w['key'][cue[j]]))
            # The deterministic lookup compiled from the full local action table.
            lookup={(int(c),tuple(o)):a for c,o,a in zip(cue,order,act)}
            count=0
            for mode,L in CONDITIONS:
                c=z[mode+'/cue'];o=z[mode+'/cards']
                calc=np.full((N,L),-1)
                for j in range(N):
                    for k in range(L):
                        calc[j,k]=lookup[c[j,k],tuple(o[j,k])]
                        if calc[j,k]==3:break
                assert np.array_equal(calc,z[mode+'/'+arm+'/path'])
                count+=N
            p=np.column_stack([fore.prob(features(x+2*b,final,-1.)) for b in (0,1)])
            remove=np.column_stack([fore.prob(features(x,final,-1.)) for b in (0,1)])
            assert np.array_equal(remove[:,0],remove[:,1])
            r=dict(seed=g,arm=arm,lookup_matches=count,
                   wiring_matches=sum(int(a!=3 and o[a]==w['key'][c]) for a,c,o in zip(act,cue,order)))
            for key,vals in [('common_end',p),('same_start',remove)]:
                r.update({key+'_'+k:v for k,v in compare(vals).items()})
            answers.append(r)
    export(out/'policy.csv',maps);export(out/'observations.csv',answers)
    print(group,'all lookups match',len(answers)*3*N,'paths')
if __name__=='__main__':
    for group in ('pilot','main'):make(group,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/mechanism')
