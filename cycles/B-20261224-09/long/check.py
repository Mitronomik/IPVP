from pair import *
import inspect
def check():
    original=inspect.getsource(Brain.loss)
    extended=inspect.getsource(Extended.loss)
    assert original.replace('loss(self,rec)','loss(self,rec,late)').replace(
        'weight[6:,:,:2]=.40/(len(H)-6)','start=46 if late else 6\n        weight[start:start+8,:,:2]=.40/8')==extended
    assert inspect.getsource(experiment).replace('experiment(i,net,plan)','trials(g,net,plan)').replace('menu(seed_for(i))','menu(g)')==inspect.getsource(trials)
    rng=np.random.default_rng(763312)
    net=Extended(314,'float64');r=passive(rng,31,48)
    err=[]
    for late in (False,True):
        net.loss(r,late)
        grad={k:v.copy() for k,v in net.g.items()}
        for k,old in net.p.copy().items():
            v=rng.normal(size=old.shape);v/=np.linalg.norm(v)
            net.p[k]=old+v*1.e-5;a=net.loss(r,late)
            net.p[k]=old-v*1.e-5;b=net.loss(r,late)
            net.p[k]=old
            err.append(abs((a-b)/2.e-5-(grad[k]*v).sum()))
    assert max(err)<1.e-6
    print('loss and trials match except temporal window and new seeds. Gradient error',max(err))
    for j in range(16):
        e=menu(setup(j))
        assert not correct(*join(e['left'],e['blocked'])).any()
        assert (correct(*join(e['left'],e['right'])).sum(1)==1).all()
        assert source(j).is_file()
    print('all 16 source snapshots and new menu controls present')
if __name__=='__main__':check()
