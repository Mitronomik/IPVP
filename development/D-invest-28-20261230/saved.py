"""Saved-only summary cross-check and exploratory absorbing-state census."""
from exam import *
from fractions import Fraction
def inspect():
    m=read('memory');Q=m['pred']
    action=Q.argmax(-1)
    dead=(action==0).all(1)
    states=[];entry=[];profiles=[];nets=[]
    for i,s in enumerate(SEEDS):
        for j,z in enumerate(m['states']):
            states.append(dict(seed=s,id=j,history=''.join('+' if x>0 else '-' for x in z if x) or 'empty',
                               stop=int(dead[i,j]),**{f'k{u}':int(action[i,u,j]) for u in range(4)}))
    tab={(int(d['block']),int(d['seed']),d['world'],d['policy']):d for d in rows('detail')}
    table={(r['world'],r['policy']):r for r in rows('summary')}
    hashmem={tuple(z):j for j,z in enumerate(m['states'])}
    aggregate=np.zeros((5,7,5),dtype='i8')
    allquota=aggregate.copy();S=0
    for b in BLOCKS:
        d=read(f'exam{b}')
        aggregate+=d['net8'].sum((3,4),dtype='i8')
        allquota+=d['k'].sum((3,4),dtype='i8')
        S+=768
        for i,s in enumerate(SEEDS):
            for j,reg in enumerate(REG):
                h=d['mem'][i,0,j]
                hh=np.array([[hashmem[tuple(row)] for row in line] for line in h])
                a=dead[i,hh]
                k=d['k'][i,0,j]
                assert ((~a)|(k==0)).all()
                assert np.all(a[:,:-1]<=a[:,1:])
                assert np.array_equal(a[:,12],(k[:,12:]==0).all(1))
                assert np.all((np.sort((d['h']*4+d['c8']).reshape(32,6,4),axis=-1)==[10,14,26,30]))
                entry.append(dict(seed=s,world=reg,block=b,stopped=int(a[:,12].sum()),
                    untested=int((k[:,12:]==0).all(1).sum()),at_end=int(a[:,-1].sum()),streams=len(k)))
                for t in range(24):
                    profiles.append((s,reg,b,t+1,int(a[:,t].sum())))
                for p,pol in enumerate(POL):
                    row=tab[b,s,reg,pol]
                    kk=d['k'][i,p,j]
                    y=np.take_along_axis(d['ledger8'][j],kk[...,None],-1)
                    assert abs(float(row['net'])-int(y.sum())/6144)<1e-14
                    assert abs(float(row['quota'])-int(kk.sum())/768)<1e-14
    for j,reg in enumerate(REG):
        for p,pol in enumerate(POL):
            assert abs(float(table[reg,pol]['net'])-aggregate[:,p,j].sum()/(8*S*5))<1e-13
            assert abs(float(table[reg,pol]['quota'])-allquota[:,p,j].sum()/(S*5))<1e-13
    for p,pol in enumerate(POL):
        q=int(aggregate[:,p,[0,2]].sum());d=8*S*10
        nets.append(dict(policy=pol,net=float(Fraction(q,d)),exact=str(Fraction(q,d))))
    for j,reg in enumerate(REG):
        sub=[d for d in entry if d['world']==reg]
        print(reg,sum(d['stopped'] for d in sub),sum(d['at_end'] for d in sub),sum(d['streams'] for d in sub))
    for i,s in enumerate(SEEDS):
        sample=[d for d in states if d['seed']==s and d['stop']]
        print(s,'dead states',len(sample),'shortest',min((q['history'] for q in sample),key=len,default=None))
    write('absorbing_states',states);write('entry',entry);write('extremes',nets)
    write('absorbing_time',[dict(seed=s,world=r,block=b,step=t,stopped=n) for s,r,b,t,n in profiles])
    print('OK',len(tab),'detail rows',len(table),'summaries')
if __name__=='__main__':inspect()
