"""Runs in a separate process. Only weights, committed state and distractor stream are loaded."""
from bench import *
TRACK=('free','oracle','skip')
def resume(net,z):
    noise=get(z,'env/noise')
    hs=[];out={}
    for arm in TRACK:
        h=get(z,'weak/'+arm+'/state').reshape(2*W,D)
        before=get(z,'weak/'+arm+'/post')
        assert np.array_equal(net.predict(h)[:,:2].reshape(2,W,2),before)
        hs.append(h)
    h=np.vstack(hs)
    out['reset']=net.predict(np.zeros((W,D),net.dtype))
    last=0
    for t in DELAYS:
        for r in noise[last:t]:h=net.walk(np.tile(r,2*len(TRACK))[None],h)
        last=t
        p=net.predict(h).reshape(len(TRACK),2,W,3)
        out[f'forecast/{t}']=p
        out[f'state/{t}']=h.reshape(len(TRACK),2,W,D).copy()
    return out
if __name__=='__main__':
    i=int(sys.argv[1]);g=seed_for(i);root=Path(sys.argv[2])
    start=time.monotonic()
    net,_=restore(root/f'learn_{g}.zip',i)
    path=root/f'trial_{g}.zip'
    with zipfile.ZipFile(path) as z:out=resume(net,z)
    write(root/f'pause_{g}.zip',dict(index=i,seed=g,delays=DELAYS,order=list(TRACK),
          reload='exact',source=hashlib.sha256(path.read_bytes()).hexdigest(),
          seconds=time.monotonic()-start),out)
    print(g,'reload and 1024 steps saved',flush=True)
