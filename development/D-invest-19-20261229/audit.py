"""Recompute assignments, payoffs, selection and policy values from archives."""
from search import *
import json,gzip
from fractions import Fraction as Q
def check_round(k,acts,pay,rank):
    bits=np.unpackbits(acts,axis=-1).reshape(len(acts),2,len(k),H)
    reward=(bits*(5*k.astype(np.int16)-22)).sum(-1)
    assert np.array_equal(reward.reshape(len(acts),-1),pay)
    order=sorted(range(len(acts)),key=lambda i:(-int(pay[i].sum()),i))
    assert np.array_equal(order,rank)
    return bits.sum((2,3))
import ctypes as ct
from math import comb
LIB=ct.CDLL('/tmp/ipvp19.so')
LIB.score.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
LIB.score.restype=None
def numbers(cache):
    # Rebuild intervals directly from integers, transfer masses with a separate double implementation.
    x=np.array([list(map(int,k.split())) for k in cache])
    first,closed,one,r,b,lo,hi=x.T
    tab=np.empty((len(x),2,100),'u1')
    tab[:,1]=closed[:,None]
    for i in range(10):
        for j in range(10):
            tab[:,0,10*i+j]=first if i==9 else one if j==9 else np.where(r*i+(4-r)*j>=b,hi,lo)
    tab[tab==34]=129
    pmf=np.array([[comb(8,k)*v**k*(10-v)**(8-k)/1e8 for k in range(9)] for v in [5,7]])
    out=np.empty((len(x),3))
    LIB.score(tab.ctypes.data,len(x),pmf.ctypes.data,out.ctypes.data)
    err=np.max(abs(out-np.array([list(map(float,v)) for v in cache.values()])))
    assert err<1e-10
    return err
def string(x):return ' '.join(map(str,x))
def read_values(s):
    with gzip.open(f'raw/values{s}.json.gz','rt') as f:z=json.load(f)
    return {k:tuple(Q(*map(int,p)) for p in val) for k,val in z['genotypes'].items()}
def compare(x,y):return all(a>b for a,b in zip(x[:2],y[:2]))
def validate(s,cross,edits,final):
    w=read('world'+str(s))
    v=read_values(s);err=numbers(v)
    data={a:read(a+str(s)) for a in METHODS}
    for a,z in data.items():
        for k in ['params','reward','actions','rank','parent','genes']:
            assert np.array_equal(z[k][:5],data['S'][k][:5])
        check_round(w['valid'],z['cup_actions'],z['cup_reward'],z['cup_rank'])
        choice=int(z['selected'])
        assert choice==int(z['cup_rank'][0])
        assert np.array_equal(z['final'],z['cup_params'][choice])
        assert not z['cup_actions'][0].any()
        for t in range(15):
            check_round(w['k'][t],z['actions'][t],z['reward'][t],z['rank'][t])
            assert np.array_equal(z['params'][t,z['rank'][t,0]],z['cup_params'][t+1])
            if not t:continue
            if t<5:
                assert np.array_equal(z['parent'][t,:8],z['rank'][t-1,:8])
                assert set(z['parent'][t,8:56])<=set(z['rank'][t-1,:8])
                assert (z['parent'][t,56:]==-1).all()
            else:
                size={'S':64,'M':16,'X':12}[a]
                for h in range(1 if a=='S' else 4):
                    left=h*size
                    start,end=(0,64) if t==5 else (left,left+size)
                    leader=start+np.argmax(z['reward'][t-1,start:end].sum(1))
                    assert np.all(z['parent'][t,left:left+size]==leader)
                    assert z['place'][t,left]==-1
                    assert (z['place'][t,left+1:left+size]>=0).all()
            for i in range(48 if a=='X' and t>=5 else 64):
                j=z['parent'][t,i]
                if j<0:continue
                delta=np.flatnonzero(z['genes'][t,i]!=z['genes'][t-1,j])
                assert not len(delta) or delta.tolist()==[z['place'][t,i]]
        expected=Q(0) if not choice else v[string(z['genes'][choice-1,z['rank'][choice-1,0]])][0]
        assert float(expected)==float(final[a+str(s)]['final_J'])
    z=data['X'];g=z['genes'];root=g[4,z['rank'][4,0]]
    witness=0
    for t in range(5,15):
        for h in range(4):
            for m in range(1,12):
                indices=[(data[k],h*stride+m) for k,stride in [('X',12),('M',16),('S',15)]]
                assert len({(x['place'][t,i],x['genes'][t,i,x['place'][t,i]]) for x,i in indices})==1
        for i in range(48,64):
            p,q=z['parent'][t,i],z['other'][t,i]
            if t==5:assert p==q==z['rank'][4,0]
            else:
                assert 0<=p//12<q//12<4
                for j in [p,q]:assert z['parent'][t,j//12*12]==j
            y=g[t,i];ps=g[t-1,[p,q]]
            assert np.array_equal(y,np.where(z['mask'][t,i],*ps))
            score=v[string(y)];parents=[v[string(x)] for x in ps]
            simple=score[0]>max(Q(0),parents[0][0],parents[1][0])
            strong=simple and all(compare(score,u) for u in parents+[v[string(root)]])
            flags=[False,False]
            for k in range(7):
                if ps[0,k]==ps[1,k] or y[k]==root[k]:continue
                u=int(y[k]==ps[1,k]);j=[p,q][u];n=t-1
                while n>=5:
                    prev=z['parent'][n,j]
                    if g[n-1,prev,k]!=y[k]:break
                    n-=1;j=prev
                assert n>=5
                d=ps[u].copy();d[k]=root[k]
                back=y.copy();back[k]=root[k]
                swap=y.copy();swap[k]=ps[1-u,k]
                ok=compare(v[string(g[n,j])],v[string(g[n-1,prev])]) and compare(parents[u],v[string(d)]) and compare(score,v[string(back)]) and compare(score,v[string(swap)])
                row=edits[s,t+1,i,['first','closed','one','r','b','lo','hi'][k]]
                assert ok==(row['useful']=='True') and int(row['origin_gen'])==n+1
                flags[u]|=ok
            test=strong and all(flags)
            row=cross[s,t+1,i]
            assert [simple,strong,test]==[row[k]=='True' for k in ['simple','strong','witness']]
            witness+=int(test)
    return err,witness,len(v)
def main():
    cross={(int(r['seed']),int(r['gen']),int(r['row'])):r for r in rows('crosses')}
    edits={(int(r['seed']),int(r['gen']),int(r['row']),r['locus']):r for r in rows('edits')}
    final={r['key']:r for r in rows('finals')}
    info=[validate(s,cross,edits,final) for s in SEEDS]
    print('Archived search & cup rewards, rankings, matched mutations, lineage checks OK')
    print(len(cross),'crossovers,',sum(t[1] for t in info),'witnesses,',sum(t[2] for t in info),'values, max difference',max(t[0] for t in info))
    ep=read('episodes');scores={}
    for t in ep['dates'].tolist():
        k=np.column_stack([ep['noise'][:,:t],ep['restored'][:,t:]]).astype(int)
        pay=read('gain'+str(t))
        for key,p in read('actions'+str(t)).items():
            acts=np.unpackbits(p,axis=-1)
            y=(acts*(5*k-22)).sum(1)
            assert np.array_equal(pay[key],y)
            scores[key]=scores.get(key,0)+(12 if t==128 else 1)*int(y.sum())
    for r in rows('summary'):assert abs(float(r['weighted'])-scores[r['policy']]/(15*2048*20))<1e-11
    print('New episode payoffs OK')
if __name__=='__main__':main()
