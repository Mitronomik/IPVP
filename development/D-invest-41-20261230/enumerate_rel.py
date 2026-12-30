"""Exploratory finite tree of the trained greedy Rel policies. No generated worlds."""
from model import *
check()
# Each 11-bit word specifies rewards before the twelfth action.
n=2**11
reward=((np.arange(n)[:,None]>>np.arange(10,-1,-1))&1).astype('i1')
results=[];data=dict(reward=reward)
for seed in SEEDS:
    w=restore(read('fitRel%d'%seed)['path'][-1])
    h=np.zeros((n,12));x=np.zeros((n,4));x[:,0]=1;logits=[]
    for t in range(12):
        h,y,_=step(w,x,h)
        logits.append(y[:,:2])
        if t<11:
            x[:,1]=1;x[:,2]=2*y[:,:2].argmax(1)-1
            x[:,3]=2*reward[:,t]-1
    logits=np.stack(logits,axis=1);op=logits.argmax(-1)
    data['logits%d'%seed]=logits
    delta=np.diff(op,axis=1)
    returning=(delta<0).any(1)
    switched=(delta>0).any(1)
    # Once an operation is the same at shared prefixes, hidden pointers
    # cannot change the continuation for the same reward sequence.
    for t in range(12):
        buf=op[:,t].reshape(2**t,-1)
        assert np.all(buf==buf[:,:1])
    print(seed,switched.sum(),returning.sum(),abs(logits[:,:,1]-logits[:,:,0]).min())
    for name in ('H','L','HL','LH'):
        r=np.repeat([.9 if k=='H' else .1 for k in (name*2)[:2]],6)
        address=np.where(op,1-r,r);pr=.5+.5*address[:,:11]
        weight=np.prod(np.where(reward,pr,1-pr),axis=1)
        assert abs(weight.sum()-1)<1e-12
        results.append(dict(seed=seed,scenario=name,words=n,ever_inverted=int(switched.sum()),
                   ever_returned=int(returning.sum()),most_changes=int(abs(delta).sum(1).max()),
                   margin=float(abs(logits[:,:,1]-logits[:,:,0]).min()),
                   p_invert_ever=weight[switched].sum(),p_return_ever=weight[returning].sum(),
                   expected_final_address=weight@address[:,8:].mean(1)))
# Recheck the observed histories against exhaustive table for every Rel case.
for b in BLOCKS:
    d=read(f'pathsRel{b}');p=read(f'base{b}')['p']
    for seed in SEEDS:
        log=d['code%d'%seed][:,:9]
        ids=np.einsum('tij,t->ij',log[:-1]<8,1<<np.arange(10,-1,-1))
        predicted=data['logits%d'%seed].argmax(2)[ids].transpose(2,0,1)
        np.testing.assert_array_equal(predicted,log%2^p[:,None,:])
write('tree_rel',results)
save('tree_rel',**data)
