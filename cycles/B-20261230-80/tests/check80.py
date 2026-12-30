"""Reconstruct the world and every policy from archived trajectories, without trial code."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train80 import np,STORE,B79,B76,read,sha

eq = np.testing.assert_array_equal
slots = np.arange(4)
n = 512
i = np.arange(n)
t = np.arange(64)[:,None]
paths = [d/f'fit_{k}.zip' for d in (STORE,B79/'artifacts') for k in range(8)]
models = [read(f)[1] for f in paths]
for f in paths[:8]:
    h = read(f)[0]
    assert h['source']==sha(B79/'src/train79.py') and h['base']==sha(B76/'src/train76.py')
def stats(a,loss,d):
    # Reconstruct observed error, signed severity and opportunities.
    change = (a[:,:,None]==slots)&d[:,:,None]
    original = np.logical_xor(loss>0,change)
    aerr = original[:,:,0]*1.+original[:,:,1]
    polarity = np.where(change,1-slots%2,slots%2)
    high = np.where(loss==6,.78,np.where(loss>0,-.22,0))
    signed = (high*(2*polarity-1)/.18).sum(-1)
    count = (loss!=0).sum(-1)
    seq = np.stack(((.5-aerr)/.15,signed,np.full_like(aerr,2),count),axis=2)
    prefix = np.zeros((65,n,4))
    prefix[1:] = seq.cumsum(0)
    stamp = np.arange(64)
    def window(begin,end):
        z = prefix[end]-prefix[begin]
        w = z.copy()
        w[:,:,:2] /= 2+z[:,:,2:]
        w[:,:,2:] /= 16
        w[:,:,:2] = w[:,:,:2].clip(-1.5,1.5)
        return w
    latest = np.maximum(0,stamp-10)
    return np.concatenate([window(0,np.minimum(stamp,12)),window(latest,stamp),
          window(np.maximum(0,stamp-20),latest),window(np.maximum(0,stamp-4),stamp)],axis=-1)


def choice(z):
    return (z>1.e-12) @ np.array([2,1])


def verify(name,a,loss,d,log,cut):
    x = stats(a,loss,d)
    early,recent = x[:,:,:2],x[:,:,4:6]
    if name in ('always','recent'):
        weight = .6 if name=='always' else 0.
    else:
        tag,k = name.rsplit('_',1)
        k = int(k)
        if tag=='old79':
            m = models[k+8]
            h = np.tanh(x @ m['two_w']+m['two_b'])
            weight = 1/(1+np.exp(-h @ m['two_y']-m['two_d']))
        else:
            m = models[k]
            gate = np.zeros_like(early,dtype=bool)
            for j in (0,1):
                e = early[:,:,j]
                s = np.where(abs(e)<=1.e-12,0.,np.sign(e))
                f = np.concatenate([s[:,:,None]*x[:,:,j::4],x[:,:,j+2::4],
                                    np.full((64,n,1),2*j-1)],-1)
                h = np.tanh(f @ m['w']+m['b'])
                gate[:,:,j] = (s!=0)&((h @ m['y']+m['d'])>1.e-12)
            if tag=='lock':
                close = sum((~gate[j:j+49]).astype(int) for j in range(12,16))>=3
                gate[15:] &= ~np.logical_or.accumulate(close,axis=0)
            elif tag.startswith('cut'):
                gate[cut:,:,int(tag=='cut_p')] = False
            else:
                assert tag=='net'
                eq(gate,log['on'][k])
                eq(choice(recent),log['recent'][k])
                eq(x[12:,:,:4],np.broadcast_to(log['record'][k],(52,n,4)))
                # Replacing a closed record after the access decision cannot alter its readout.
                new = np.where(gate,early,1000.)
                eq(a,choice(.6*gate*new+(1-.6*gate)*recent))
            weight = .6*gate
    eq(a,choice(weight*early+(1-weight)*recent))


total = 0
for j,panel in enumerate(('test','confirm')):
    path = STORE/f'{panel}_tape.zip'
    tape = read(path)[1]
    rng = np.random.default_rng([8002,j])
    eq(tape['u'],rng.random((3,64,128,4)))
    eq(tape['rand'],rng.integers(4,size=(64,128),dtype='i1'))
    u = tape['u'][:,:,i//4]
    parents = [sha(f) for f in paths+[path]]
    for sc in ['none','full37','price37','source37','full45','price45','source45']:
        cut = 44 if sc.endswith('45') else 36
        s = np.where(t<16,i%4//2,1-i%4//2)
        v = np.where(t<16,i%2,1-i%2)
        if sc.startswith(('source','full')):
            s[cut:] = i%4//2
        if sc.startswith(('price','full')):
            v[cut:] = i%2
        p = np.where(slots>=2,.25,np.where(s[:,:,None]==0,.40,.10))
        c = np.where(v[:,:,None]==slots%2,3.,1.2)
        gain = .95*p*c-.05*(1-p)*c[:,:,[1,0,3,2]]
        eq(gain.argmax(-1),2*s+v)
        truth = (u[0]<p)^(slots%2)
        sensor = truth^(u[1]<.05)
        penalty = np.where(5*u[2]+1<np.where(truth==1,c[:,:,0:1],c[:,:,1:2]),6,1)
        meta,r = read(STORE/f'{panel}_{sc}.zip')
        assert meta['panel']==panel and meta['scene']==sc and meta['parents']==parents
        names = meta['names']
        assert len(set(names))==len(r['a'])==44
        if sc=='none':
            base = r
        for q,name in enumerate(names):
            a = r['a'][q]
            assert a.shape==(64,n)
            bought = a[:,:,None]==slots
            assert np.all(bought.sum(-1)==1)
            total += a.size
            executed = np.where(bought,sensor,slots%2)
            loss = penalty*(executed!=truth)
            diff = (executed!=slots%2).any(-1)
            eq(loss,r['loss'][q])
            eq(diff,r['diff'][q])
            if name=='oracle':
                eq(a,2*s+v)
                continue
            idx = q%8 if name.startswith('cut') else q
            end = cut if name.startswith("cut") else cut+1
            eq(a[:end],base["a"][idx,:end])
            eq(loss[:cut],base['loss'][idx,:cut])
            if name=='random':
                eq(a,tape['rand'][:,i//4])
            else:
                verify(name,a,loss,diff,r,cut)
        print(panel,sc,'OK',flush=True)
print('All decisions, costs, prefixes, gates, records and intervention paths OK.')
print('Purchases',total,'cases',total*4,'series',total//64,'budget 64 in every series')
