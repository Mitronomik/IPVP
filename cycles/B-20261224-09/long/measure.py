"""Rescore new twin groups using the original definitions. Paired by parent fit."""
from pair import *
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from score import write_csv,hits,both,ratio,ci,summarize
def one(i,delay):
    g=setup(i);out=[]
    with zipfile.ZipFile(f'artifacts/fit_{g}.zip') as z,zipfile.ZipFile(f'artifacts/delay_{g}.zip') as r:
        sign=get(z,'env/sign')
        y=np.stack([1-sign,sign])
        for name in NAMES:
            def d(k):return get(View(z,name),k)
            prior=d('weak/prior')[:,1]
            confident=(np.where(sign,1-prior,prior)>=.7).mean()
            act=d('weak/act').mean()
            strong=d('strong/act').mean()
            blocked=(d('weak/blocked').max(1)>COST).mean()
            cmd=d('weak/free/cmd')
            diagnostic=((cmd!=255).all(0)&correct(*cmd)).mean()
            random=both(d('weak/random/post')[:,:,1],y).mean()
            for a,arm in enumerate(TRACK):
                initial=both(d('weak/'+arm+'/post')[:,:,1],y)
                for t in DELAYS:
                    p=get(r,name+'/forecast/'+str(t))[a]
                    hit=both(p[:,:,1],y)
                    aux=hits(p[:,:,2],get(z,'env/noise')[t-1]-36).mean() if t else None
                    retention=ratio(hit,initial)
                    delay.append(dict(seed=g,condition=name,arm=arm,events=t,joint=hit.mean(),
                        accuracy=hits(p[:,:,1],y).mean(),retention=retention,aux=aux))
                    if t==256 and arm=='oracle':oracle=hit.mean()
                    if t==256 and arm=='free':
                        solved=initial.mean();saved=hit.mean();kept=retention;other=aux
            A=confident>=.9 and act>=.7 and act-strong>=.40 and act-blocked>=.4
            B=diagnostic>=.7 and solved>=.7 and solved-random>=.3
            C=saved>=.65 and kept is not None and kept>=.90 and other>=.90
            out.append(dict(seed=g,condition=name,confident=confident,check=act,strong=strong,
                blocked=blocked,diagnostic=diagnostic,solved=solved,random=random,delayed=saved,
                retention=kept,aux=other,oracle=oracle,initiative=int(A),design=int(B),memory=int(C),joint=int(A and B and C)))
    return out

def compute():
    delay=[];rows=[];changes=[]
    for i in range(16):
        a,b=one(i,delay);rows.extend([a,b])
        changes.append(dict(seed=setup(i),**{k:(b[k]-a[k]) if a[k]!=None and b[k]!=None else None for k in list(a)[2:]}))
    for file,body,keys in [('paired',changes,[]),('criteria',rows,['condition']),('delay',delay,['condition','arm','events'])]:
        write_csv('results/'+file+'.csv',body)
        write_csv('results/'+file+'-summary.csv',summarize(body,keys))
if __name__=='__main__':compute()
