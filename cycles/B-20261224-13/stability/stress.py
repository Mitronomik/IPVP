"""Frozen test-time interventions. Run from cycle directory."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from report import *
from functools import lru_cache

CASES=('fresh','retain25','retain50','retain75','retain100','equal93')
@lru_cache(None)
def tables(case):
    tab=law(MAIN)
    values=bits(np.arange(8,dtype='uint8'))
    joint=np.zeros((6,8,8))
    retain=np.zeros((6,3))
    for j in range(6):
        separate_channel=np.arange(3)==j%3
        less_reliable=separate_channel if j<3 else ~separate_channel
        m=tab[j,0]@values
        same_base=m*m+(1-m)**2
        if case=='equal93':
            r=(.93-same_base)/(1-same_base)
            assert np.allclose(r+(1-r)*same_base,.93)
        else:r=less_reliable*(CASES.index(case)/4.)
        assert np.all((r>=0)&(r<=1))
        retain[j]=r
        # Integrate over the latent bit and the unused fresh readout.
        for x in range(8):
            fresh=tab[j,:,x]@tab[j]/2.
            transition=np.prod(r*(values==values[x])[None,:,:]+(1-r)*(values[:,None,:]==values[None,:,:]),axis=2)
            assert np.allclose(transition.sum(1),1)
            joint[j,x]=fresh@transition
        assert np.allclose(joint[j].sum(1),tab[j].mean(0))
    if case=='fresh':assert np.allclose(joint,np.einsum('iyj,iyk->ijk',tab,tab)/2.)
    return tab,joint,retain
def oracle(tab,joint,first,repeat):
    with np.errstate(divide='ignore'):
        ll=np.log(joint[:,first[:-1],repeat]).sum(1)
    assert np.isfinite(ll.max(0)).all()
    prob=np.einsum('in,iyn->ny',np.exp(ll-ll.max(0)),tab[:,:,first[-1]])
    return (prob[:,1]>=prob[:,0]).astype('uint8')
def intervention(i,out,rows,changes):
    g=seed(i)
    w=read(ROOT/f'artifacts/fit_{g}.zip')[0]
    d=read(ROOT/f'artifacts/test_{g}.zip')[0]
    v,x,c,maj,lone,q,split=unpack(d,'main')
    y=np.stack([v['truth_'+tag][-1] for tag in ('S','P')])
    first=v['first']
    u=np.random.default_rng(g+51).random((L,W,3),dtype='float32')
    out[f'{g}/random_hash']=np.frombuffer(hashlib.sha256(u.tobytes()).digest(),dtype='uint8')
    base={}
    for case in CASES:
        tab,joint,r=tables(case)
        allpred={};rep={}
        for j,tag in enumerate(('S','P')):
            key=f'{g}/{case}/{tag}/'
            copy=u<r[c+3*j][None,:,:]
            new=encode(np.where(copy,bits(first[:-1]),bits(v[tag])))
            out[key+'reuse']=encode(copy)
            same_read=bits(new)==bits(first[:-1])
            single=channel(c)
            rep[tag+'_C']=same_read[:,single].mean()
            rep[tag+'_AB']=same_read[:,~single].mean()
            pred={'majority':maj,'repeatability':separate(first,new),'bayes':oracle(tab,joint,first,new)}
            for arm in ARMS:
                model=restore(i,arm,w)
                z=model.predict(first,new)[0][-1]
                pred[arm]=(z>=0).astype('uint8')
                out[key+arm+'_raw']=z
                if case=='fresh':
                    assert np.array_equal(new,v[tag])
                    assert np.array_equal(z,v[arm+'/'+tag+'/logits'][-1])
                    assert np.array_equal(pred['bayes'],reference(tab,first,new))
            for method,b in pred.items():
                out[key+method]=b
                allpred.setdefault(method,[]).append(b)
        for method,b in allpred.items():
            val=scores(v,maj,lone,q,split,y,np.stack(b))
            if case=='fresh':base[method]=val['critical']
            loss=base[method]-val['critical']
            rows.append(dict(seed=g,case=case,method=method,**val,drop=loss,**rep))
            if case=='retain100' and method=='R':changes.append(dict(seed=g,drop=loss,fail=int(loss>=.20)))
def compute(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[];changes=[]
    for block in range(4):
        out={}
        for i in range(5+block*4,9+block*4):intervention(i,out,rows,changes)
        path=ROOT/f'artifacts/stress_{block}.zip'
        if path.exists():same(read(path)[0],out)
        else:dump(path,dict(offset=51,cases=CASES,history=L,n=W,block=block),out)
        print('block',block,'done',flush=True)
    export(dest/'scores.csv',rows)
    export(dest/'scores-summary.csv',list(summarize(rows,['case','method'])))
    export(dest/'loss.csv',changes)
    cnt=sum(x['fail'] for x in changes)
    status=dict(transfer_failure=wilson(cnt,16),substantial_loss=cnt>=12,drop=interval([r['drop'] for r in changes]))
    (dest/'decision.json').write_text(json.dumps(status,indent=2)+'\n')
    print(status)
if __name__=='__main__':compute(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'stability')
