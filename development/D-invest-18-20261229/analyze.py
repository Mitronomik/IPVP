"""Post-freeze exact scoring, approximation cross-checks, paired decisions."""
from search import *
from values17 import objective,events,ratio,UNIT,P,B as DEN,ALL,Q
import ctypes as ct,gzip,json
from statistics import median
from math import comb
lib=ct.CDLL('/tmp/ipvp18.so')
lib.score.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
lib.score.restype=None
def evaluate(x):
    g=np.ascontiguousarray(x,dtype='u1').reshape(-1,200)
    assert np.all(((g>0)&(g<=33))|(g==129))
    pmf=np.array(P,dtype=float)/DEN
    out=np.empty((len(g),3))
    lib.score(g.ctypes.data,len(g),pmf.ctypes.data,out.ctypes.data)
    assert np.isfinite(out).all()
    for i in np.flatnonzero(abs(out[:,0])<1e-9):
        if g[i,99]==129 and g[i,199]==129:assert (out[i]==0).all()
        else:out[i]=list(map(float,objective(g[i].reshape(2,100))))
    return out.reshape(*x.shape[:2],3)
def profile(key,g,bydate,proof):
    pay=[];exact={}
    for t in [128,*ALL]:
        m,w=events(g[0].tolist(),t)
        h=int(g[1,99]);cl=Q(sum(3 if j>=t else -1 for j in range(h-1,H,h)),10)
        op=Q(w,10*UNIT)
        exact[t]=[ratio(op),ratio(cl)]
        pay.append((op,cl))
        bydate.append(dict(key=key,date=t,open=float(op),sealed=float(cl),before=sum(m[:t])/UNIT,after=sum(m[t:])/UNIT))
    avg=[(4*col[0]+sum(col[1:])/81)/5 for col in zip(*pay)]
    assert tuple(avg)==objective(g)[1:]
    proof[key]['by_date']=exact
def main():
    proof={};finals=[];bydate=[];generation=[];pool=[];stats={};maxerr=0.
    for s in SEEDS:
        for a in METHODS:
            key=a+str(s);data=read(key)
            gains=evaluate(data['gaps'])
            save('values'+key,values=gains)
            winner=int(data['selected']);p=data['cup_gaps']
            obj=[objective(g) for g in p]
            proof[key]=dict(cup=[[ratio(x) for x in r] for r in obj],selected=winner)
            profile(key,p[winner],bydate,proof)
            seen=set();counts=[];new=[]
            for n in range(15):
                i=int(data['rank'][n,0]);val=obj[n+1]
                err=max(abs(gains[n,i]-np.array(list(map(float,val)))))
                maxerr=max(err,maxerr)
                assert err<1e-9
                pos=gains[n,:,0]>0
                scope=np.ones(64,bool) if a in 'CR' else (np.arange(64)>=8)&(np.arange(64)<56)
                nov=[]
                for gene in data.get('genes',data['params'])[n]:
                    fingerprint=gene.tobytes()
                    nov.append(fingerprint not in seen);seen.add(fingerprint)
                fresh=scope & nov
                counts.append(int(sum(pos & scope)))
                new.append([int(sum(pos & fresh)),int(sum(fresh))])
                generation.append(dict(key=key,gen=n+1,best=i,champ_J=float(val[0]),
                    champ_sample=data['reward'][n,i].sum()/3200,validation=data['cup_reward'][n+1].sum()/12800,
                    all_profitable=int(sum(pos)),scope=int(sum(scope)),profitable=counts[-1],fresh=new[-1][1],
                    fresh_profitable=new[-1][0],avg_J=gains[n,:,0].mean(),max_J=gains[n,:,0].max(),selected=n+1==winner))
            def group(start):
                ok,n=np.sum(new[start:start+5],axis=0)
                return Q(sum(counts[start:start+5]),5*int(sum(scope))),int(ok),int(n)
            e,xe,ne=group(1);l,xl,nl=group(10)
            score,op,cl=obj[winner]
            stats[key]=(score,e,l)
            finals.append(dict(key=key,gen=winner,validation=data['cup_reward'][winner].sum()/12800,
                J=float(score),open=float(op),sealed=float(cl),positive=score>0,early=float(e),late=float(l),growth=float(l-e),
                early_new_positive=xe,early_new=ne,late_new_positive=xl,late_new=nl,archive_max=gains[:,:,0].max(),
                starts=int(sum(gains[0,:,0]>0)),all_profitable=int(sum(gains[:,:,0].flatten()>0))))
            print(key,'ok',flush=True)
    paired=[];report=[]
    for a,b in ('CR','BU'):
        differences=[];scores=[];grows=[]
        for s in SEEDS:
            v,e,l=stats[a+str(s)];c,f,m=stats[b+str(s)]
            d=v-c;inc=(l-e)>(m-f) and l>e
            differences.append(d);scores.append(v);grows.append(inc)
            paired.append(dict(pair=a+b,seed=s,adaptive=float(v),random=float(c),delta=float(d),win=d>0,tie=d==0,
                early=float(e),late=float(l),control_early=float(f),control_late=float(m),growth=float(l-e),
                control_growth=float(m-f),excess=float(l-e-m+f),accumulation=inc))
        win=sum(d>0 for d in differences);tie=differences.count(0)
        final=win>=10 and sum(differences)>0 and sum(scores)>0
        freq=sum(grows)>=10
        report.append(dict(pair=a+b,win=win,tie=tie,loss=12-win-tie,adaptive_J=float(sum(scores)/12),
          random_J=float((sum(scores)-sum(differences))/12),delta=float(sum(differences)/12),
          median_delta=float(median(differences)),growth=sum(grows),advantage=final,accumulation=freq,both=final and freq))
    with gzip.open('raw/exact.json.gz','xt') as f:json.dump(proof,f)
    for name,r in [('finals',finals),('dates',bydate),('generations',generation),('paired',paired),('criteria',report)]:write(name,r)
    print(maxerr,report)
if __name__=='__main__':main()
