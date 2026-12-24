"""A matched intervention on when the main output is assessed. Same sensory stream, same optimizer."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pause import *
NAMES=('early','late')
COUNT=320
SIZE=64

class Extended(Brain):
    def loss(self,rec,late):
        self.zero();G=self.g;p=self.p
        x=BOOK[rec[:-2]].astype(self.dtype,copy=False)
        h=None;states=[];cells=[]
        for a in x:
            h,cache=self.gru(a[None],h,True)
            cells.extend(cache);states.append(h)
        H=np.stack(states)
        logits=H@p['P']+p['p']
        target=np.zeros_like(logits)
        target[:,:,:2]=rec[-2:].T
        target[6:,:,2]=rec[6:-2]-36
        weight=np.zeros((len(H),1,3),self.dtype)
        weight[3,:,:2]=.25
        weight[5,:,:2]=.35
        start=46 if late else 6
        weight[start:start+8,:,:2]=.40/8
        weight[6:,:,2]=.30/(len(H)-6)
        weight/=x.shape[1]
        loss=((np.logaddexp(0,logits)-target*logits)*weight).sum()
        dl=(expit(logits)-target)*weight
        G['P']=H.reshape(-1,D).T@dl.reshape(-1,3)
        G['p']=dl.sum((0,1))
        grad=dl@p['P'].T
        delta=0.
        for (X,Y,z,r,t),g in zip(reversed(cells),reversed(grad)):
            delta=delta+g;old=X[:,K:]
            du=delta*(1-z)*(1-t*t)
            G['U']+=Y.T@du;G['u']+=du.sum(0)
            dy=du@p['U'][K:].T
            dw=np.concatenate((delta*(old-t)*z*(1-z),dy*old*r*(1-r)),1)
            G['W']+=X.T@dw;G['b']+=dw.sum(0)
            delta=delta*z+dy*r+dw@p['W'][K:].T
        return float(loss)

def trials(g,net,plan):
    e=menu(g)
    out={'env/'+k:v for k,v in e.items()}
    row=np.arange(W)
    u,v=join(e['left'],e['right'])
    good=correct(u,v)
    assert (good.sum(1)==1).all() and not correct(*join(e['left'],e['blocked'])).any()
    assert ((u//8)!=(v//8)).all()
    for grade,tag in enumerate(['weak','strong']):
        history=np.tile(2*grade+e['sign'],(4,1))
        planned=proposal(net,plan,history,e['left'],e['right'],e['rank'])
        blocked=proposal(net,plan,history,e['left'],e['blocked'],e['rank'])
        out[tag+'/history']=history
        out[tag+'/blocked']=blocked['scores']
        for k,r in planned.items():out[tag+'/'+k]=r
        # A single physical plan is shared by the twins. No hidden target in proposal().
        for arm in ARMS if grade==0 else ('free',):
            idx={'random':e['random'],'single':e['random'],'oracle':good.argmax(1),
                 'useless':np.where(~good,e['rank'],100).argmin(1)}.get(arm,planned['top'])
            cmd=np.stack([u[row,idx],v[row,idx]])
            if arm in ('first','single'):cmd[1]=255
            if arm in ('free','first','random','single'):cmd[:,~planned['act']]=255
            if arm=='skip':cmd[:]=255
            rec=[execute(net,planned['pre'],cmd,e['background'],e['sign']^flip) for flip in range(2)]
            out[tag+'/'+arm+'/cmd']=cmd
            for key,vals in zip(['obs','state','post'],zip(*rec)):
                out[tag+'/'+arm+'/'+key]=np.stack(vals)
            if arm=='free':
                for obs,h,p in rec:
                    copy=net.walk(history)
                    for event in obs:
                        keep=event!=255
                        if keep.any():copy[keep]=net.walk(event[None,keep],copy[keep])
                    assert np.array_equal(h,copy)
                    assert np.array_equal(p,net.predict(copy)[:,:2])
    return out

def source(i):return Path('../artifacts')/f'learn_{seed_for(i+5)}.zip'
def setup(i):
    assert i in range(16)
    return 9300000+101*i

def generate(g):
    rng=np.random.default_rng(g+11)
    return np.stack([passive(rng,SIZE,48) for _ in range(COUNT)])

def fit(i,stream):
    g=setup(i)
    out={'stream':stream}
    for l,name in enumerate(NAMES):
        base,plan=restore(source(i),i+5)
        net=Extended(g);net.init(base.p,'float32')
        pre=name+'/'
        loss=[]
        for j,r in enumerate(stream,1):
            loss.append(net.loss(r,l));net.step()
            if j in (160,320):net.snapshot(out,pre+'net/'+str(j))
        out[pre+'loss']=np.array(loss)
        test=trials(g,net,plan)
        for k,v in test.items():
            if k.startswith('env/'):
                if l:assert np.array_equal(out[k],v)
                else:out[k]=v
            else:out[pre+k]=v
    return out

class View:
    def __init__(self,z,name):self.z=z;self.name=name
    def read(self,key):
        key=key if key.startswith('env/') else self.name+'/'+key
        return self.z.read(key)

def again(i,z):
    out={}
    for name in NAMES:
        net=Extended(setup(i));v=View(z,name)
        net.p={k:get(v,'net/320/'+k) for k in net.p}
        out.update({name+'/'+k:a for k,a in resume(net,v).items()})
    return out

def same(z,data):
    assert z.testzip() is None
    assert len(z.namelist())==1+len(data)
    for k,v in data.items():
        ref=get(z,k)
        assert v.dtype==ref.dtype and v.shape==ref.shape and v.tobytes()==ref.tobytes(),k

def process(i,mode):
    g=setup(i);out=Path('artifacts')
    path=out/f'fit_{g}.zip'
    test=out/f'delay_{g}.zip'
    start=time.monotonic()
    if mode=='fit':
        assert not path.exists()
        data=fit(i,generate(g))
        write(path,dict(seed=g,index=i,source=source(i).name,sha256=hashlib.sha256(source(i).read_bytes()).hexdigest(),
              passive=g+11,world=g+21,steps=COUNT,batch=SIZE,order=NAMES,aux=48,seconds=time.monotonic()-start),data)
    elif mode=='delay':
        with zipfile.ZipFile(path) as z:data=again(i,z)
        write(test,dict(seed=g,index=i,order=TRACK,steps=DELAYS,reload='exact',seconds=time.monotonic()-start),data)
    elif mode=='verify':
        with zipfile.ZipFile(path) as z,zipfile.ZipFile(test) as r:
            assert json.loads(z.read('metadata.json'))['sha256']==hashlib.sha256(source(i).read_bytes()).hexdigest()
            stream=get(z,'stream')
            assert np.array_equal(stream,generate(g))
            same(z,fit(i,stream));same(r,again(i,z))
    else:raise ValueError(mode)
    print(g,mode,'complete',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':process(int(sys.argv[1]),sys.argv[2])
