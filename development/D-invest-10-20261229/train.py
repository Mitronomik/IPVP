from model import *
def decoder(g,d):
    x=np.stack((d['y']*2.-1,np.ones(len(d['y']))),1)
    w=[np.zeros(2)];m=[np.zeros(2)];v=[np.zeros(2)]
    curve=[]
    for epoch in range(20):
        for ix in g.permutation(len(x)).reshape(-1,512):
            z=x[ix]@w[0];y=d['H'][ix]
            obj=np.mean(np.logaddexp(0,z)-y*z)
            gr=x[ix].T@(sigmoid(z)-y)/len(ix)
            norm=step(w,m,v,[gr],len(curve)+1)
            curve.append([epoch+1,obj,norm])
    return w[0],np.array(curve)
def run(s):
    g=gen(s)
    small=logged(g,16384)
    dec,dc=decoder(g,small)
    save('decoder'+str(s),**small,params=dec,curve=dc)
    d=logged(g,131072)
    ok=decode(dec,d['y'])==d['H']
    save(f'train{s}',**d,correct=ok)
    x=design(d);a=d['j']-1
    w0=init(g)
    rec={'initial'+str(i):p for i,p in enumerate(w0)}
    states={}
    for name,y in [('choose',ok),('bright',d['y'])]:
        states[name]=([p.copy() for p in w0],[p*0 for p in w0],[p*0 for p in w0],y,[])
    for epoch in range(12):
        for ix in g.permutation(len(a)).reshape(-1,512):
            for name,(w,m,v,y,curve) in states.items():
                obj,gr=loss(x[ix],w,a[ix],y[ix])
                norm=step(w,m,v,gr,len(curve)+1)
                curve.append((epoch+1,obj,norm))
        print(s,epoch+1,*[float(np.mean(np.array(z[-1])[-256:,1])) for z in states.values()],flush=True)
    for name,(w,m,v,y,curve) in states.items():
        assert np.isfinite(curve).all() and len(curve)==3072
        rec.update({name+str(i):p for i,p in enumerate(w)})
        rec[name+'_curve']=curve
    save(f'net{s}',**rec)
if __name__=='__main__':
    for s in SEEDS:run(s)
