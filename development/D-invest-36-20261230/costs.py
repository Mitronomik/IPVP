"""Descriptive training exposure and exact frequencies. No hypothesis tests."""
from common import *
def exposure():
    out=[]
    for arm in ARMS:
        for seed in SEEDS:
            for j in (120,240,360,480):
                name=f'log{seed}_{j}'
                if arm=='D35':
                    with np.load(B35/'raw'/(name+'.npz')) as file: log=file['selected']
                else:log=read(name)['selected']
                y=(np.where(log>=8,-40,np.where((log//4%2)==1,40,25))-(log%4<3))/10.
                f=prior(seed) if arm=='D35' else read(f'fit{seed}')
                assert np.allclose(y.mean((1,2)),f['stats'][j-120:j,-1],atol=1e-12,rtol=0)
                out.append(dict(arm=arm,seed=seed,step=j,n=log.size,paid=int((log%4<3).sum()),
                            losses=int((log>=8).sum()),paid_losses=int(((log>=8)&(log%4<3)).sum()),
                            actual=y.mean(),paid_fraction=(log%4<3).mean()))
    write('training_exposure',out)
    for arm in ARMS:
        for last in [False,True]:
            z=[a for a in out if a['arm']==arm and ((a['step']==480)==last)]
            print(arm,'late' if last else 'early',sum(a['n'] for a in z),sum(a['paid'] for a in z),sum(a['paid_losses'] for a in z))
if __name__=='__main__': exposure()
