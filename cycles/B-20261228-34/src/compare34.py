"""Matched evidence for diagnosis, followed by separate test scenes."""
import numpy as np
from family34 import HABIT
from method34 import SIZES,basis,alternatives,choose,forecast
NAMES=('policy','sham','swap','direct','scramble','boost','oracle','old','linear','square','always')
def compare(seed,rep,context,old,params,h,w,strength,nets,boost=None):
    rng=np.random.default_rng([seed,rep,341])
    side=rng.permutation(np.repeat(np.arange(4,dtype=np.int8),SIZES))
    coin=rng.random(7680)
    z=basis(context)
    def evaluate(par):
        alt=alternatives(z,par)
        cmds=np.concatenate([np.broadcast_to(HABIT,(7680,1,7)),old[:,None],alt],axis=1)
        prob=.5+strength*h[:,None]*(cmds@w)
        trial=coin[:6656]<prob[np.arange(6656),side]
        rates=np.bincount(side,weights=trial)/SIZES
        expected=prob[6656:].mean(0)
        feedback=coin[6656:,None]<prob[6656:]
        return rates,expected,trial,feedback
    a,e,trial,final=evaluate(params[0])
    b,f,mixed,mixed_final=evaluate(params[1])
    val=forecast(nets[0],a)
    u=forecast(nets[1],a)
    r=forecast(nets[0],a[[0,1,3,2]])
    v=forecast(nets[0],b)
    forced=a.copy()
    forced[1]=.80 if boost is None else boost
    g=forecast(nets[0],forced)
    choices=np.array([choose(val),choose(u),choose(r),choose(a),choose(v),choose(g),choose(e),
                      1,2,3,2+int(a[3]>a[2])],dtype=np.int8)
    expected=e[choices].copy()
    expected[4]=f[choices[4]]
    return dict(rates=a,mixed_rates=b,expected=e,mixed_expected=f,choice=choices,values=expected,
                prediction=np.stack([val,u,r,v,g]),boost=np.array(forced[1]),
                trial=np.packbits(trial),mixed_trial=np.packbits(mixed),
                feedback=np.packbits(final,axis=0),mixed_feedback=np.packbits(mixed_final,axis=0))
