"""Two unfinished sources. Equal visits, and in the strict condition equal symbol counts."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from score import *
B=1024
def make_panel(seed,case):
    rng=np.random.default_rng(seed+{'single':41,'strict':42,'complete':43}[case])
    start=rng.integers(4,size=(B,4))
    next_=(start+1)%4
    first=rng.integers(2,size=(B,4))
    second=rng.integers(2,size=(B,4))
    if case=='strict':second[:,2]=1-first[:,2]
    base=start+4*first;fresh=next_+4*second
    opposite=(start+2)%4+4*(1-first)
    v=np.repeat(base[None,:,:],8,axis=0)
    v[4:]=fresh
    if case!='complete':
        v[4:,:,:2]=base[:,:2] if case=='single' else opposite[:,:2]
        v[:,:,3]=np.where(np.arange(8)[:,None]<4,start[:,3],next_[:,3])+4*(np.arange(8)[:,None]%2)
    order=rng.random(v.shape).argsort(0)
    v=np.take_along_axis(v,order,0)
    if case=='strict':
        assert np.all((v//4).sum(0)==4)
        counts=((v[:,:,:,None]%4)==np.arange(4)).sum(0)
        assert np.all((counts==4).sum(2)==2)
    place=rng.random((B,4)).argsort(1)
    addr=place.argsort(1)
    tape=np.take_along_axis(v,addr[None],2)
    return dict(tape=tape.astype('uint8'),place=place.astype('uint8'),fresh=fresh[:,:2].astype('uint8'),
           opposite=opposite[:,:2].astype('uint8'),rank=rng.random((2,B,4)).argsort(2).astype('uint8'))

def contrast(mem,net,d,case):
    tape=d['tape'];dest=d['place'];i=np.arange(B)
    h=mem.gru(visible(tape.reshape(8,-1)))[0].reshape(B,4,D)
    s=net.score(h);a=pick(s,d['rank'][0])
    data=dict(first=a.astype('int8'),start_score=s)
    by_address=np.mean(a[:,None]==dest,axis=0)
    out=dict(first_a=by_address[0],first_b=by_address[1],first_c=by_address[2],first_d=by_address[3],skip=np.mean(a<0))
    if case=='complete':return out,data
    use=(a==dest[:,0])|(a==dest[:,1])
    other=np.where(a==dest[:,0],dest[:,1],dest[:,0])
    k=i[use];u=a[use]
    which=(u==dest[k,1]).astype(int)
    out.update(eligible=len(k),first_partial=use.mean())
    data['eligible']=use
    for branch in ['fresh','repeat']+(['opposite'] if case=='single' else []):
        r=tape[7,k,u] if branch=='repeat' else d[branch][k,which]
        h2=h[k].copy()
        h2[np.arange(len(k)),u]=mem.update(h[k,u],r)
        score=net.score(h2)
        b=pick(score,d['rank'][1,k])
        data[branch+'_reading']=r
        data[branch+'_choice']=b.astype('int8')
        data[branch+'_score']=score
        changed=(b==other[k])
        out[branch]=changed.mean() if len(k) else None
        out[branch+'_all']=changed.sum()/B
        out[branch+'_stay']=(b==u).mean() if len(k) else None
        out[branch+'_skip']=(b<0).mean() if len(k) else None
    out['effect']=out['fresh']-out['repeat'] if len(k) else None
    out['effect_all']=out['fresh_all']-out['repeat_all']
    if case=='single':out['vs_opposite']=out['fresh']-out['opposite'] if len(k) else None
    return out,data

def tie_test(mem,network,env,init):
    # Instead of a zero-score skip on a tie, prefer observing for the untrained selector.
    h=np.zeros((W,A,D),mem.dtype)
    cnt=np.zeros((W,A),int)
    records=[]
    for j in range(T):
        score=network.score(h)
        best=score.max(1,keepdims=True)
        a=np.where(score>=best-1.e-6,env['rank'][j],A+1).argmin(1)
        a=np.where((best[:,0]<0 if init else best[:,0]<=0),-1,a)
        k=np.flatnonzero(a>=0);u=a[k]
        v=np.full(W,255,'uint8')
        v[k]=env['tape'][k,u,cnt[k,u]]
        h[k,u]=mem.update(h[k,u],v[k]);cnt[k,u]+=1
        records.append(np.stack([a+1,v],1).astype('uint8'))
    log=np.stack(records)
    return evaluate(mem,h,env,log),log

def run(dest=Path('artifacts'),results=Path('results')):
    rows={c:[] for c in ('single','strict','complete','ties')}
    summary=[]
    for i in range(16):
        seed=7100000+101*i
        mem,initial,active=models(ROOT/'artifacts'/f'train_{seed}.zip',seed)
        env=physical(seed)
        info={}
        for case in ('single','strict','complete'):
            d=make_panel(seed,case)
            info.update({case+'/'+k:v for k,v in d.items()})
            for name,net in [('active',active),('initial',initial)]:
                q,a=contrast(mem,net,d,case)
                rows[case].append(dict(index=i,method=name,**q))
                info.update({case+'/'+name+'/'+k:v for k,v in a.items()})
        for name,net in [('active',active),('initial',initial)]:
            q,log=tie_test(mem,net,env,name=='initial')
            info['ties/'+name]=log
            rows['ties'].append(dict(index=i,method=name,**q))
        path=dest/f'paired_{seed}.zip'
        if path.exists():
            with zipfile.ZipFile(path) as z:
                assert len(z.namelist())==1+len(info)
                for k,v in info.items():assert np.array_equal(v,array(z,k)),k
        else:
            save(path,dict(index=i,seed=seed,panels=[seed+41,seed+42,seed+43],size=B,external_reward=0,status='complete'),info)
    for case,data in rows.items():
        table(results,case,data)
        table(results,case+'-means',aggregate(data))
        if case in ('single','strict'):
            for method in ('active','initial'):
                for measure in (['effect','effect_all','vs_opposite'] if case=='single' else ['effect','effect_all']):
                    vals=[x[measure] for x in data if x['method']==method and x[measure] is not None]
                    if len(vals)==16:
                        summary.append(dict(case=case,method=method,metric=measure,**ci(vals),above_threshold=sum(x>=.25 for x in vals)))
                    else:print('undefined denominator',case,method,len(vals))
    table(results,'contrasts',summary)
    print('16 networks, 3 panels and two tie checks archived')
if __name__=='__main__':run()
