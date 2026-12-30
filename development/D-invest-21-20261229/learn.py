from net import *
PRE=Path('../invest20')
if not PRE.exists():PRE=Path('../D-invest-20-20261229')
def prior(name):
    with np.load(PRE/f'raw/{name}.npz') as u:return dict(u)
def trainobs(b):
    def get(z,i):
        a=gather(z[f's{i}_k'],z[f's{i}_bits'])
        return np.concatenate([a,np.zeros_like(a[:,:1])],1)
    chunks=[prior(f'train{b}_{j:02}') for j in range(16)]
    a,r,y=[np.concatenate([get(z,i) for z in chunks]) for i in [2,3,4]]
    return a,np.concatenate([a,r],3),money(y)
def main():
    before,both,y=trainobs(1)
    x=np.concatenate([features(before),features(both)]).reshape(-1,33)
    print('A',x.shape)
    for s in SEEDS:save('A'+str(s),**fit(x,np.tile(y.ravel(),2),s,11,(32,16),32))
    before,both,y=trainobs(2)
    ix=np.arange(len(y))
    for s in SEEDS:
        model=read('A'+str(s));p=score(model,features(before));q=score(model,features(both))
        l,ok,gates=candidate_data(before,p)
        def chosen(v):return np.where(v>v[ix,l,None],y,y[ix,l,None])
        gain=chosen(q)-chosen(p)
        save('G'+str(s),**fit(gates[ok],gain[ok],s,12,(16,8),16))
        save('teacher'+str(s),p=p,q=q,y=y,lead=l,ok=ok,features=gates,gain=gain)
        print('G',s,ok.sum())
if __name__=='__main__':main()
