from model import *
from oracles import dist
from eval import write,choose
from pathlib import Path
import sys,time,json
EXTRA=[60101,60203,60317,60427,60539]
def setup(seed):
    net=Net(seed)
    net.p['V']=np.column_stack([net.p['V'],np.zeros(net.d,'float32')])
    net.p['v']=np.zeros(3,'float32')
    for k in ('V','v'):
        net.m[k]=np.zeros_like(net.p[k]);net.s[k]=np.zeros_like(net.p[k])
    return net

def advance(net,rng,n=BATCH):
    y,truth=world0(rng,n)
    x=np.zeros((12,2*n,2),'float32');x[:,:,0]=binary(y)
    h,c=net.gru(x,grad=True); V,H=net.value(h)
    L=V[:n]+V[n:,[1,0,2]]
    row=np.arange(n)
    actions=np.argmax(expit(L)-np.array([.17,.17,0]),axis=1)
    action=np.where(rng.random(n)<.5,rng.integers(3,size=n),actions)
    seen=np.where(action==2,0,truth[row+n*(action%2)])
    query=rng.integers(2,size=n,dtype='int8')
    ix=row+query.astype(int)*n
    after,c2=net.gru(open_input(query==action,seen),h[ix],True)
    p=net.read(after)
    ans=(p>.5).astype('int8')
    score=(ans==truth[ix]).astype('int8'); target=ans^(1-score)
    coded=(y.T.astype('uint32')@(1<<np.arange(11,-1,-1,dtype='uint32')))
    rec=(coded[:n]<<12)|coded[n:]|(action.astype('uint32')<<24)
    for j,t in enumerate((seen,query,ans,score)):rec|=t.astype('uint32')<<(26+j)
    net.zero()
    dq=np.zeros_like(L);dq[row,action]=(expit(L[row,action])-score.astype(net.dtype))/n
    dh=net.dvalue(h,H,np.concatenate([dq,dq[:,[1,0,2]]],0))
    dr=(p-target.astype(net.dtype))[:,None]/n
    net.g['R']+=after.T@dr;net.g['t']+=dr.sum(0)
    dh[ix]+=net.back(dr@net.p['R'].T,c2)
    net.back(dh,c)
    net.step()
    return rec
def assess(net,seed,folder):
    w,p=dist(12);c=np.maximum(p,1-p)
    x=np.zeros((12,4096,2),'float32')
    x[:,:,0]=binary(bits(np.arange(4096),12).T)
    h,_=net.gru(x)
    v=net.value(h)[0]
    def pred(show,y):
        return net.read(net.gru(open_input(np.full(len(p),show),np.full(len(p),y)),h)[0])
    ph=pred(False,0)
    hidden=p*choose(ph,.5)+(1-p)*choose(-ph,-.5)
    opened=p*choose(pred(True,1),.5)+(1-p)*choose(-pred(True,0),-.5)
    rows=[]
    np.savez_compressed(folder/'states.npz',v=v,opened=opened,hidden=hidden,p=p,w=w,h=h)
    prices=[.17,.10,.22]
    sums=np.zeros((3,8))
    for j in range(0,len(p),64):
        sl=slice(j,j+64);m=w[sl,None]*w
        A=v[sl,0,None]+v[None,:,1];B=v[sl,1,None]+v[None,:,0];C=v[sl,2,None]+v[None,:,2]
        buy_value=expit(np.maximum(A,B))-expit(C)
        no=(hidden[sl,None]+hidden)/2
        yes=np.where(A>=B,opened[sl,None]+hidden,hidden[sl,None]+opened)/2
        ideal=(1-np.minimum(c[sl,None],c))/2
        for g,price in enumerate(prices):
            buy=buy_value>=price;worth=ideal>price
            acts=np.where(buy,yes,no)
            vals=[buy,worth,buy&worth,acts,no,yes,np.maximum(0,ideal-price),buy==worth]
            sums[g]+=[(m*v).sum() for v in vals]
    for price,(freq,good,tp,correct,no,yes,extra,match) in zip(prices,sums):
        net_result=correct-price*freq
        rows.append(dict(seed=seed,fee=price,open_rate=freq,oracle_open_rate=good,sensitivity=tp/good,false_positive=(freq-tp)/(1-good),accuracy=correct,utility=net_result,never=no,always= yes-price,net_gain=net_result-max(no,yes-price),optimal=w@c+extra,match=match))
    return rows
if __name__=='__main__':
    seed=EXTRA[int(sys.argv[1])];out=Path(sys.argv[2] if len(sys.argv)>2 else 'artifacts')/f'paid_{seed}'
    out.mkdir(exist_ok=False,parents=True)
    net=setup(seed);rng=np.random.default_rng(seed+11);t=time.monotonic()
    log=np.stack([advance(net,rng) for i in range(STEPS)])
    assert np.isfinite(net.p['V']).all()
    np.save(out/'experience.npy',log);net.save(out/'active.npz')
    (out/'active.json').write_text(json.dumps(dict(task='paid',role='active',seed=seed,world=seed+11,steps=STEPS,batch=BATCH,seconds=time.monotonic()-t,status='complete'),indent=2))
    write(out/'eval.csv',assess(net,seed,out))
    (out/'done').write_text('complete\n')
