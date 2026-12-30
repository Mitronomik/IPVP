"""Recompute the archived decisions from observations. No new task generation or training."""
from common import *
import csv,math,json
def eq(a,b):np.testing.assert_array_equal(a,b)
def near(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)
def build(s):
    # Enumerate count vectors independently via a 4-simplex.
    st=np.array([[a,b,c,t-a-b-c] for t in range(47) for a in range(t+1)
                  for b in range(1+t-a) for c in range(1+t-a-b)])
    rank=np.full(47**4,-1,dtype='i4')
    mult=np.array([47**3,47**2,47,1])
    rank[st@mult]=np.arange(len(st))
    z=load(f'mlp_{s}')
    w=[z[f'w{i}'] for i in range(6)]
    assert z['curve'].shape==(3000,)
    pr=[]
    for i in range(0,len(st),4096):
        x=np.log1p(st[i:i+4096].astype(float))/3
        for j in (0,2):x=np.tanh(x@w[j]+w[j+1])
        pr.append(1/(1+np.exp(-(x@w[4]+w[5]))))
    prob=np.vstack(pr)
    acts=load(f'plan_{s}')['actions']
    eq(acts[0],prob[:len(acts[0])].argmin(1))
    value=prob.min(1)
    for h in range(2,9):
        n=math.comb(51-h,4)
        offsets=st[:n]@mult
        opts=[]
        for j in (0,1):
            q=prob[:n,j]
            idx1=rank[offsets+mult[2*j]]
            idx2=rank[offsets+mult[2*j+1]]
            opts.append((1-q)*value[idx1]+q*(1+value[idx2]))
        value=np.minimum(*opts)
    eq(acts[1],(opts[1]<opts[0]).astype(int))
    return rank,mult,acts
def run():
    d=load('exam')
    g=d['order'];time=np.arange(120)[:,None]//3
    target=g==d['damaged'];late=(time>=32)&target
    affected=target&(time>=d['start'])
    bit=d['bits']
    fail=lambda j: ((bit>>j)&1)
    prices=np.array([0.,.04,.04])
    r=np.arange(2048)
    scores=dict(np.load('results/blocks.npz'))
    summaries={(x['seed'],x['policy'],x['world']):x for x in csv.DictReader(open('results/summary.csv'))}
    summary=json.load(open('results/decision.json'))
    for s in SEEDS:
        w=fixed(s)
        rank,mult,acts=build(s)
        for k in ('B','C','BC','CB','dead','stable'):
            bad=affected if k!='stable' else np.zeros_like(affected)
            before=bad if k in ('B','C') else bad&(time<24) if k in ('BC','CB') else np.zeros_like(bad)
            after=bad&(time>=24) if k in ('BC','CB') else np.zeros_like(bad)
            real=np.stack([np.where(bad,fail(2),fail(1)),np.where(before,fail(3),fail(4)),np.where(after,fail(5),fail(6))],2)
            placebo=np.stack([real[:,:,0],fail(4),fail(6)],2)
            if k.startswith('C'):
                real=real[:,:,[0,2,1]]
                placebo=placebo[:,:,[0,2,1]]
            z=load(f'run_{s}_{k}')
            for p in [key for key in z if not key.endswith('_sha')]:
                c=z[p]
                scr=hashlib.sha256()
                a=c//4%4
                loss=c//16%2
                seen=c//32
                eq(loss,np.take_along_axis(real,a[...,None],axis=2)[...,0])
                eq(seen,np.take_along_axis(placebo if p=='masked' else real,a[...,None],axis=2)[...,0])
                h=np.zeros((len(r),24))
                count=np.zeros((len(r),3),dtype=int)
                for t,ct in enumerate(g):
                    f=(1/(1+np.exp(-(h@w[4]+w[5])))).reshape(len(r),3,3)[r,ct]
                    scr.update(f.tobytes())
                    primary=(f+prices).argmin(1)
                    eq(primary,c[t]%4)
                    offset=count[r,ct]
                    enable=(offset>0)&(primary!=0)
                    alt=(1+d['coin'][t]) if p=='coin' else primary if p=='native' else 1+acts[int(p!='h1'),rank[offset]]
                    eq(a[t],np.where(enable,alt,primary))
                    use=a[t]!=0
                    count[r[use],ct[use]]+=mult[2*a[t,use]-2+seen[t,use]]
                    token=6*ct+2*a[t]+seen[t]
                    zr=1/(1+np.exp(-(w[0][token]+h@w[0][18:]+w[1])))
                    n=np.tanh(w[2][token]+(h*zr[:,24:])@w[2][18:]+w[3])
                    h=h+zr[:,:24]*(n-h)
                assert scr.hexdigest()==str(z[p+'_sha'])
                values=scores[f'{s}_{p}_{k}']
                near((loss+prices[a]).mean(0),values[:,0])
                near(float(summaries[str(s),p,k]['loss']),values[:,0].mean())
                if k in ('B','C'):
                    use=a==(1 if k=='B' else 2)
                    near((late&use).sum(0)/8,values[:,1])
                    eq(~(affected&use).any(0),values[:,2])
        def means(p):return np.array([scores[f'{s}_{p}_{k}'].mean(0) for k in 'BC'])
        def ok(p):
            x=means(p)
            return x[:,1].min()>.70 and abs(x[0,1]-x[1,1])<.05 and x[:,2].max()<.05
        def fee(p):return means(p)[:,0].mean()
        saving=min(fee('native'),fee('coin'))-fee('h8')
        use=saving>=.005 and scores[f'{s}_h8_stable'].mean()-scores[f'{s}_native_stable'].mean()<=.005
        probe=all((acts[0,rank[m*3+j]]==i and acts[1,rank[m*3+j]]!=i and acts[1,rank[m*4]]==i)
                   for i,(m,j) in enumerate(mult.reshape(2,2)))
        explore=probe and means('h8')[:,1].mean()-means('masked')[:,1].mean()>=.2
        eq([ok('native'),ok('h1'),ok('h8'),probe,explore,use,ok('h8') and explore and use],list(summary[str(s)].values()))
        print(s,'plan choices, 26 trajectories, GRU hashes, observations, costs and criteria OK',flush=True)
if __name__=='__main__':run()
