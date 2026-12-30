"""Check the evidence using an independent forward pass, event decoder and probe masks."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train66 import ROOT,STORE,B65,TRAIN,HOLD,RUNS,bank,np,read,sub,Revised,filehash
sys.path.insert(0,str(B65.parent/'tests'))
from check65 import independent,response

eq = np.testing.assert_array_equal


def forward(x,w,n):
    ps = []
    for arm in np.eye(n):
        xx = np.column_stack((x,np.tile(arm,(len(x),1))))
        logit = np.tanh(xx@w['w']+w['b'])@w['u']+w['c']
        ps.append(1/(1+np.exp(-logit)))
    return np.stack(ps,axis=1)


def audit_line(line,models,truth):
    _,src = read(B65/f'choices_{line}.zip')
    meta,d = read(STORE/f'choices_{line}.zip')
    assert meta['parent']==filehash(B65/f'choices_{line}.zip')
    assert meta['fits']==[filehash(STORE/f'fit_{k}.zip') for k in RUNS]
    b = bank(line)
    count = 0
    for law in ('first','last'):
        s = sub(src,law)
        q,t = s['q'],s['s']
        target = independent(s['e'])[law][np.arange(512),q,t].astype(int)
        eq(target,truth[f'{law}_{line}__active'])
        eq(target[::2],1-target[1::2])
        m = Revised(650,law)
        env = sub(d,law)
        eq(env['original'],target)
        eq(env['state'],np.repeat(np.arange(4),512))
        for i,(events,pair) in enumerate(zip(s['e'],s['pairs'])):
            mem = m.encode(map(int,events))
            assert mem==bytes([src[law+'_pre__byte'][i,0],src[f'{law}_{law}_650_pre__aux'][i,0]])
            assert m.query(mem,int(q[i]),int(t[i]))==target[i]
            w = b['weights'][pair[target[i]]]
            eq([response(w,b['tests'][j]) for j in pair],truth[f'{law}_{line}__code'][i])
        for r in range(3):
            ok = env['state']==r
            eq(env['tapes'][ok,r],src[f'{law}_{law}_650_pre__aux'][:,0])
            tape = env['tapes'][~ok,r]
            eq(tape[::2],tape[1::2])
            eq(env['past'][ok,r],env['key'][ok,0])
        assert not env['gaps'][:,0].any()
        counts = np.unpackbits(env['past']^env['key'],axis=2)[:,:,:12].sum(2)
        x = np.column_stack((env['bits'][:,0]*2-1,1-counts/6))
        for k,w in models.items():
            a = sub(d,f'{law}_{k}_agent')
            v = forward(x,sub(w,'planner'),3)*4-3-[0,.12,.12]
            r = v.argmax(1)
            eq(a['route'],r)
            reply = env['bits'][np.arange(len(r)),r]
            eq(reply,a['reply'])
            obs = np.column_stack((x,np.eye(3)[r],reply==0,reply==1))
            p = forward(obs,sub(w,'terminal'),2)
            z = np.where(p.max(1)>=.75,p.argmax(1),2)
            eq(a['a'],z)
            np.testing.assert_allclose(v,a['v'],atol=1e-6)
            np.testing.assert_allclose(p,a['p'],atol=1e-6)
            eq(sub(d,f'{law}_{k}_forced')['route'],r)
            eq(sub(d,f'{law}_{k}_forced')['a'],p.argmax(1))
            for field in (r,z,reply):
                eq(field[1536::2],field[1537::2])
            count += len(r)
    return count


assert not set(TRAIN)&set(HOLD)
models = {}
for k in RUNS:
    _,w = read(STORE/f'fit_{k}.zip')
    for stage in ('trial','choice'):
        a = sub(w,stage)
        assert len(a['ids'])==16384 and set(a['ids'])==set(TRAIN)
        eq(a['code']==-1,a['a']==2)
    models[k] = w
_,truth = read(STORE/'outcomes.zip')
total = sum(audit_line(line,models,truth) for line in HOLD)
assert total==204800
c = pd.read_csv(ROOT/'results'/'criteria.csv')
assert len(c)==10
eq(c.passed,(c.direct>=.95)&(c.seek>=.90)&(c.recover>=.90)&(c.gap_stop>=.90)&
   (c.lost_stop>=.95)&(c.lost_skip>=.90)&(c.gain_noquery>0)&(c.gain_forced>0)&
   (c.gain_abstain>0)&(c.seek_delta>=.50))
print('OK',len(HOLD),'lines,',total,'decisions, passed both:',
      c.groupby('run').passed.all().loc[lambda s:s].index.tolist())
