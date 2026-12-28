"""21C. Identical diagnostic instrument, different spontaneous fault processes."""
import sys,hashlib
from pathlib import Path
import numpy as np
from study import N,K,S,ROOT,POOL,sub,read,save,same,path,choose,infer,vote
from metrics import key_for,ci,write
from repeats import output,view

NAT=32
SCENES=['common','joint_reset','single_reset']


def location(i):
    return ROOT/f"artifacts/coupling_{POOL[i]['seed']}.zip"


def simulate(seed,d,reader,q):
    rng=np.random.default_rng(seed+600000)
    ix=np.arange(N)
    p=d['p']
    selected=choose(q,p,d['lottery'])
    assert np.array_equal(selected,d['ports'][0])
    line=d['line']
    links=line[:,None,:]==np.arange(K)[None,:,None]
    actual=links[ix,links.sum(2).argmax(1)]
    reset=(line==selected[:,None])
    restricted=np.zeros_like(reset)
    priority=np.where(reset,d['sensor_lottery'],-1.)
    restricted[ix,priority.argmax(1)]=reset.any(1)
    probe=p[ix,selected]
    triple=probe.argsort(1,kind='stable')[:,-3:]
    y=rng.random((N,NAT))<.5
    faults=rng.random((N,NAT,S))<.5
    common=np.where(actual[:,None,:],faults[ix,:,actual.argmax(1)][:,:,None],faults)
    noise=rng.random(faults.shape)<.20
    random=rng.random(faults.shape)<.5
    base=y[:,:,None]^noise
    coin=rng.random(N)<.5
    before,after,answer=[],[],[]
    for bias,remove in [(common,reset),(faults,reset),(faults,restricted)]:
        pre=np.where(line[:,None,:]<0,random,base^bias)
        post=np.where(line[:,None,:]<0,random,base^(bias&~remove[:,None,:]))
        before.append(pre)
        after.append(post)
        answer.append(vote(infer(reader,probe,post),coin))
    assert np.array_equal(before[1],before[2])
    return dict(chosen=selected.astype('i1'),triple=triple.astype('i1'),actual=actual,
                alarm=((p>.70).sum(2)>1).any(1),y=y,faults=faults,noise=noise,
                before=np.array(before),after=np.array(after),answer=np.array(answer),coin=coin)


def run(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file=location(i)
    if mode=='fit':
        assert not file.exists()
    a=read(path(i))[1]
    d=view(read(output(i))[1],'common',2)
    info=POOL[i]
    arrays=simulate(info['seed'],d,sub(a,'reader'),sub(a,'choice'))
    source=hashlib.sha256(output(i).read_bytes()).hexdigest()
    m=dict(**info,models=SCENES,source=source,subjects=NAT)
    if mode=='fit':
        save(file,m,arrays)
    z,y=read(file)
    assert m==z
    same(arrays,y)
    print(i,info['seed'],mode,'OK',source,hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)


def derive(root):
    rows=[]
    for i,info in enumerate(POOL):
        m,a=read(location(i))
        result=key_for(info)
        for k,label in enumerate(SCENES):
            x=a['before'][k]
            wrong=np.all((x!=a['y'][:,:,None])|~a['actual'][:,None,:],axis=2)
            v=np.take_along_axis(x,a['triple'][:,None,:],axis=2)
            agreement=(v==np.roll(v,1,axis=-1)).mean((1,2))
            result.update({label+'_wrong':wrong.mean(),label+'_accuracy':(a['answer'][k]==a['y']).mean(),
                           label+'_agreement':agreement.mean(),label+'_rule':(agreement>.6).mean()})
        result['alarm']=a['alarm'].mean()
        result['network_balanced']=(a['alarm'].mean()+(~a['alarm']).mean())/2
        result['rule_balanced']=(result['common_rule']+1-result['joint_reset_rule'])/2
        result['accuracy_gap']=result['common_accuracy']-result['joint_reset_accuracy']
        result['restricted_gap']=result['joint_reset_accuracy']-result['single_reset_accuracy']
        rows.append(result)
    summary=[]
    for group in ('main16','main16F','pilot16','pilot16F'):
        for k in list(rows[0])[2:]:
            summary.append(dict(group=group,metric=k,**ci([r[k] for r in rows if r['group']==group])))
    write(root/'coupling.csv',rows)
    write(root/'coupling_means.csv',summary)

if __name__=='__main__':
    if sys.argv[1]=='tables':
        derive(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        run(int(sys.argv[1]),sys.argv[2])
