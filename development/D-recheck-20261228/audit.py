"""Reconstruct choices from frozen weights and the acquired records, without training."""
from pathlib import Path
import numpy as np
import csv,json
here=Path(__file__).resolve().parent
def read(root,name):
    with np.load(root/'raw'/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)
def table(root,name):
    with (root/'results'/name).open() as f:
        return list(csv.DictReader(f))

def verify(root,is_rare):
    data=read(root,'worlds')
    rows=table(root,'panels.csv')
    paired=table(root,'paired.csv') if is_rare else []
    decision=json.loads((root/'results/decision.json').read_text())
    u,v=data['u'],data['v']
    i=np.arange(384)
    t=np.arange(192)
    on=(t>=u[:,None]) & (t<v[:,None])
    assert np.all((u>=32)&(u<80)&(v>=112)&(v<160))
    assert np.all(data['stable'][:,:,0,None]==data['stable'][:,:,3:])
    assert np.array_equal(data['swap'][:,16:][on],data['stable'][:,16:][on][:,[0,3,4,1,2]])
    assert np.array_equal(data['stable'][:,16:][~on],data['swap'][:,16:][~on])
    assert np.array_equal(data['silent'][:,:,:3],data['stable'][:,:,:3])
    assert (data['silent'][:,16:,3:][on]==data['y'][:,16:][on,None]).all()
    checked=0
    idx=np.random.default_rng(92001 if is_rare else 91001).integers(0,192,(5000,192))
    def lower(diff):
        return np.quantile(((diff[::2]+diff[1::2])/2)[idx].mean(1),.05)
    for rep in '123':
        tr=read(root,'train'+rep)['events']
        assert tr.shape==(131072,17) and tr.max()<32
        if is_rare:
            prev=read(here,'train'+rep)['events']
            assert np.array_equal(tr&7,prev&7)
        stats={}
        for prefix in (['','ref_'] if is_rare else ['']):
            w=read(here if prefix else root,'net'+rep)
            assert w['bce'].shape==(3072,) and np.isfinite(w['bce']).all()
            first={}
            for world in ['stable','swap','partial','silent']:
                z=read(root,prefix+world+rep)
                act=z['net']
                assert np.array_equal(act[i^1],z['yoked'])
                x=data[world]
                y=data['y']
                sides=np.column_stack([np.zeros((384,16),int),act])
                j=np.where(sides==0,1,3)
                grid=np.indices(sides.shape)
                v1=x[grid[0],grid[1],j]
                v2=x[grid[0],grid[1],j+1]
                correct=((x[:,:,0]+v1+v2)>=2)==y
                mixed=(v1!=v2)|(v1!=x[:,:,0])
                # Sum statistics over purchased records only, excluding the current observation.
                terms=np.stack([np.ones_like(mixed),mixed,correct],-1)
                cols=[]
                for arm in [0,1]:
                    cs=np.pad(np.cumsum(terms*(sides==arm)[:,:,None],axis=1),((0,0),(1,0),(0,0)))
                    cols.append(np.concatenate([(cs[:,16:208]-cs[:,16-k:208-k])/k for k in [1,4,8,16]],2))
                est=[]
                for a in [0,1]:
                    h=np.tanh(np.concatenate([cols[a],cols[1-a]],2)@w['a'] + w['b'])
                    est.append(1/(1+np.exp(-((h*w['c']).sum(-1)+w['d']))))
                np.testing.assert_allclose(np.stack(est,2),z['prob'][z['code']],atol=2e-14,rtol=0)
                assert np.array_equal(est[1]>est[0],act)
                checked+=act.size
                first[world]=np.where((t>=u[:,None]) & (act==1),t,192).min(1)
                stats[prefix+world]=correct[:,16:].mean(1)
                selected=[a for a in rows if a['rep']==rep and a['world']==world]
                if not prefix:
                    masks={**read(root,world),'net':act,'yoked':z['yoked']}
                    for row in selected:
                        a=masks[row['arm']]
                        q=x[:,16:]
                        r=np.where(a[:,:,None]==0,q[:,:,1:3],q[:,:,3:])
                        success=(np.sum(r,2)+q[:,:,0]>1)==y[:,16:]
                        assert abs(float(row['accuracy'])-success.mean())<1e-14
                        if world in ('stable','swap') and row['arm'] in ('fixed','yoked') and (world=='swap' or row['arm']=='fixed'):
                            diff=stats[world]-success.mean(1)
                            key=world+'_'+row['arm']
                            assert abs(lower(diff)-decision[rep]['contrasts'][key]['lower95'])<1e-14
                    if world=='swap':
                        late=act[i[:,None],v[:,None]-np.arange(1,25)].mean(1)
                        pre=act[i[:,None],u[:,None]-np.arange(1,25)].mean(1)
                        for key,delta in [('B_increase',late-pre),('return_A',1-act[:,-24:].mean(1))]:
                            assert abs(lower(delta)-decision[rep]['contrasts'][key]['lower95'])<1e-14
            assert np.array_equal(first['stable'],first['silent'])
        for row in paired:
            if row['rep']==rep:
                delta=stats[row['world']]-stats['ref_'+row['world']]
                assert abs(lower(delta)-float(row['lower95']))<1e-14
    print('second' if is_rare else 'first',checked,'choices verified, all score pairs, accuracy, primary lower bounds and silent control OK')
if __name__=='__main__':
    verify(here,False)
    verify(here/'rare',True)
