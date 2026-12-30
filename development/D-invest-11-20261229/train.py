from model import *
def fit(g,x,targets,initial):
    states={}
    for key in targets:
        states[key]=([v.copy() for v in initial],[v*0 for v in initial],[v*0 for v in initial],[])
    for epoch in range(10):
        for ix in g.permutation(len(x)).reshape(-1,256):
            for key,(w,m,v,curve) in states.items():
                act,y=targets[key]
                obj,gr=loss(x[ix],w,act[ix],y[ix],key=='plan')
                norm=step(w,m,v,gr,len(curve)+1)
                curve.append((epoch+1,obj,norm))
        print(epoch+1,*[(key,float(np.mean(np.array(t[3])[-256:,1]))) for key,t in states.items()],flush=True)
    rec={}
    for key,(w,m,v,curve) in states.items():
        assert len(curve)==2560 and np.isfinite(curve).all()
        rec[key+'_curve']=curve
        rec.update({key+str(j):p for j,p in enumerate(w)})
    return rec
def run(s):
    g=gen(s)
    print('seed',s)
    rec={}
    for name in ['dec','policy']:
        d=logdata(g,65536)
        x=d['records'][:,:24]
        a,y,h=unpack(d['records'][:,-1])
        if name=='dec':
            targets=dict(decode=(a*2+y,h))
            initial=init(g,4)
        else:
            dec=weights(rec,'decode')
            logits=np.concatenate([out(z,dec) for z in np.split(x,16)])
            error=bce(logits[np.arange(len(x)),a*2+y],h)
            d['target_loss']=error
            targets=dict(plan=(a,error),signal=(a,y))
            initial=init(g,2)
        save(f'{name}{s}',**d)
        rec.update({name+'_init'+str(i):p for i,p in enumerate(initial)})
        rec.update(fit(g,x,targets,initial))
    save(f'net{s}',**rec)
if __name__=='__main__':
    for s in SEEDS:run(s)
