from net import *
def training_data(b,seen):
    bank_x=bank(b,1024,seen);weights,gaps=compile_all(bank_x)
    data=dict(genes=bank_x,weights=weights,gaps=gaps)
    parts=[]
    for k,n in [(2,10),(3,40),(4,40)]:
        arrays,obs=sample(b,k,n,gaps)
        data.update({f's{k}_{q}':v for q,v in arrays.items()});parts.append(obs)
    for j in range(0,1024,64):save(f'train{b}_{j//64:02}',**{k:v[j:j+64] for k,v in data.items()})
    return parts[0],np.concatenate(parts[:2],3),money(parts[2])
def main():
    seen=excluded()
    before,both,y=training_data(1,seen)
    x=np.concatenate([features(before),features(both)]).reshape(-1,33)
    print('A',x.shape,flush=True)
    for s in SEEDS:
        save(f'A{s}',**fit(x,np.tile(y.ravel(),2),s,11,(32,16),32))
    before,both,y=training_data(2,seen)
    x0=features(before);x1=features(both)
    ix=np.arange(len(y))
    for s in SEEDS:
        net=read('A'+str(s));p=score(net,x0);q=score(net,x1)
        l,ok,gates=candidate_data(before,p)
        choose=lambda est:np.where(est>est[ix,l,None],y,y[ix,l,None])
        gain=choose(q)-choose(p)
        save(f'G{s}',**fit(gates[ok],gain[ok],s,12,(16,8),16))
        save(f'teacher{s}',p=p,q=q,y=y,lead=l,ok=ok,features=gates,gain=gain)
        print('G',s,ok.sum(),flush=True)
if __name__=='__main__':main()
