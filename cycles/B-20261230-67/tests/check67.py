"""Recompute validation, emitted probabilities, decisions and paired physical evidence."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train67 import (ROOT,B65,B66,STORE,HOLD,TRAIN,RUNS,LAWS,VARIANTS,read,
                     sub,filehash,np,bank,Revised)
sys.path.insert(0,str(B65.parent/'tests'))
from check65 import independent,response

eq = np.testing.assert_array_equal


def forward(w,p,n,r,reply,kind):
    x = p[:,None]
    if kind!='scalar':
        categories = (n[:,:,None]==np.arange(13)).reshape(len(r),39)
        x = np.column_stack((x,categories,r[:,None]==np.arange(3),reply<0))
    h = np.tanh(x@w['w']+w['b'])
    return 1/(1+np.exp(-h@w['u']-w['c']))


def fitted(k):
    h,w = read(STORE/f'fit_{k}.zip')
    assert h['parent']==filehash(B66/f'fit_{k}.zip')
    for stage in ('train','valid'):
        a = sub(w,stage)
        eq(a['a']==2,a['code']==-1)
        eq(a['a']==2,a['null']==-1)
    use = a['a']!=2
    for kind in VARIANTS:
        model = sub(w,kind)
        y = (a['null' if kind=='null' else 'code'][use]>0).astype(float)
        old = a['p'][use]
        new = forward(model,old,a['count'][use],a['route'][use],a['reply'][use],kind)
        np.testing.assert_allclose(new,model['validation'],atol=1e-12)
        gain = (y-old)**2-(y-new)**2
        assert model['adopt'][0]==(gain.mean()>2*gain.std(ddof=1)/np.sqrt(len(y)))
    return w


def audit():
    assert not set(TRAIN)&set(HOLD)
    for i in range(2):
        _,stream = read(STORE/f'stream_{i}.zip')
        assert set(stream['ids'])==set(TRAIN)
    critics = {k:fitted(k) for k in RUNS}
    _,truth = read(STORE/'outcomes.zip')
    _,matched = read(STORE/'matched.zip')
    totals = np.zeros(7,dtype=int)
    for j,line in enumerate(HOLD):
        b = bank(line)
        h,data = read(STORE/f'choices_{line}.zip')
        assert h['bank']==b['parent']
        _,prev = read(B65/f'choices_{line}.zip')
        for law in LAWS:
            d = sub(data,law)
            assert not set(map(bytes,d['e']))&set(map(bytes,prev[law+'__e']))
            y = independent(d['e'])[law][np.arange(512),d['q'],d['s']].astype(int)
            eq(y,truth[f'{law}_{line}__active'])
            eq(y[::2],1-y[1::2])
            reader = Revised(650,law)
            for i,pair in enumerate(d['pairs']):
                w = b['weights'][pair[y[i]]]
                eq([response(w,b['tests'][v]) for v in pair],truth[f'{law}_{line}__code'][i])
                mem = reader.encode(map(int,d['e'][i]))
                assert mem==bytes([d['old'][i,0],d['aux'][i,0]])
                assert reader.query(mem,int(d['q'][i]),int(d['s'][i]))==y[i]
            n = 12-np.unpackbits(d['key']^d['past'],axis=2)[:,:,:12].sum(2)
            for k in RUNS:
                name = f'{law}_fresh_{k}'
                a = sub(data,name)
                eq(d['bits'][np.arange(2048),a['route']],a['reply'])
                z = a['a']
                for kind in ('context','scalar','shuffled'):
                    model = sub(critics[k],kind)
                    p = forward(model,a['p'],n,a['route'],a['reply'],kind)
                    corrected = np.where((z!=2)&model['adopt'][0],p,a['p'])
                    np.testing.assert_allclose(corrected,a[kind],atol=1e-12)
                    eq(np.where(corrected<.75,2,z),a[kind+'_a'])
                new = a['context_a']
                same = matched[name][j]
                assert np.all((same==z)|(same==2))
                eq(new[1536::2],new[1537::2])
                truth4 = np.tile(y,4)
                def errors(v):
                    return ((v!=2)&(v!=truth4)).sum()
                totals += [len(z),(z!=2).sum(),errors(z),(new!=2).sum(),errors(new),
                           (same!=2).sum(),errors(same)]
    table = pd.read_csv(ROOT/'results'/'pooled.csv')
    t = table[table.group=='fresh'].set_index('policy')
    eq(totals,[t.loc['old','n'],*t.loc['old',['answered','errors']],
               *t.loc['context',['answered','errors']],*t.loc['matched',['answered','errors']]])
    assert totals[3]==totals[5]
    print('OK. Fresh decisions, claims and errors for old, revised, matched:',totals.tolist())
    print('OK. Selection, independent event reader, probe masks, model and abstention replay.')


if __name__=='__main__':
    audit()
