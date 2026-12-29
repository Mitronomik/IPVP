"""Independent NumPy replay of the archived draws, policy scores, threshold fit and verdicts."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


SEEDS = range(50001,50014)
PANELS = dict(base=(11,2048,[0,1,3,7]),new=(12,2048,[0,2,4,6]),held=(13,4096,[2,4,5,6]),
              source=(11,4096,[0,1,3,7]),local=(13,4096,[2,4,5,6]))
ARMS = ('adaptive','global','split','joint','flat','rule','teacher','O','local','local_global','permuted')
T = np.array([.005,.030,.080])
PRICES = ('low','mid','high','all')


def equal(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0)


def source(v,key,digest):
    root = Path(__file__).resolve().parents[1]
    sub = root/f'B-depth-0{v}-20261229'
    if not sub.exists():
        sub = root/('depth' if v==1 else f'depth{v}')
    name = sub/'results'/f'line{key}.npz'
    assert hashlib.sha256(name.read_bytes()).hexdigest()==digest
    with np.load(name,allow_pickle=False) as z:
        return {k:z[k] for k in z if k.endswith(('weight','bias','params'))}


def original_draw(seed,panel):
    stage,n,support = PANELS[panel] if isinstance(panel,str) else (panel,65536,[0,1,3,7])
    r = np.random.default_rng([seed,stage])
    counts = r.choice(support,(n,4),p=[.30,.30,.25,.15])
    y = r.integers(2,size=n,dtype=np.int8)
    links = 2*r.integers(2,size=(n,3),dtype=np.int8)-1
    polarities = np.cumprod(np.column_stack((2*y-1,links)),axis=1)
    sums = (2*r.binomial(counts,.8)-counts)*polarities
    x = np.column_stack((counts,sums,links))
    offered = r.choice([1,3],size=n)
    fresh = np.where(r.random((n,3)) < .80,1,-1)*(2*y[:,None]-1)
    return x,y,offered,fresh


def forecasts(core,x,k,fresh):
    cell,head = core['core.cell.weight'].astype(float),core['core.head.weight'].astype(float)
    def both(local):
        h0 = local[:,0,None]/3*cell[:,0]
        msg = np.tanh(local[:,1,None]/3*cell[:,0])*x[:,8,None]
        h1 = h0+msg@cell[:,1:].T
        return [1/(1+np.exp(-(np.tanh(v)@head.T))) for v in (h0,h1)]
    raw = x[:,4:8].copy()
    augmented = raw.copy()
    augmented[:,0] += np.sum(fresh*(np.arange(3) < k[:,None]),axis=1)
    return np.column_stack((*both(raw),*both(augmented)))




def values(data,stage,features):
    w,b,v,c = [data[stage+'_'+k] for k in ('0.weight','0.bias','2.weight','2.bias')]
    return np.tanh(features.astype('float32')@w.T+b)@v.T+c


def probe_checks(seed,record,panel,core,mentor,part):
    near = 0
    x,y,k,fresh,p,s,a,forced = [record[panel+'_'+label] for label in
                               ('x','y','offer','fresh','p','score','proposal','forced')]
    for actual,expected in zip((x,y,k,fresh),original_draw(seed,panel)):
        np.testing.assert_array_equal(actual,expected)
    np.testing.assert_allclose(forecasts(core,x,k,fresh),p,rtol=0,atol=2e-6)
    assert np.isin(a,(1,2)).all()
    assert ((forced==a)|(forced==3)).all()
    n = len(y)
    idx = np.arange(n)
    test = panel not in ('source','local')
    if test:
        choices = record[panel+'_choices']
        assert choices.shape==(n,3,13)
        assert np.isin(choices,range(4)).all()
        equal(choices[:,:,7],0)
    for j,t in enumerate(T):
        f = np.column_stack((abs(x[:,:8])/7,abs(p[:,0]-.5)*2,k/3,np.full(n,t*10)))
        for arm in (('split','joint','teacher','flat') if test else ('split',)):
            net = mentor if arm=='teacher' else part
            tag = '' if arm=='teacher' else arm+'_'
            gain = values(net,tag+'first',f)
            if arm=='split':
                willingness,preference = gain.T
                np.testing.assert_allclose(willingness,s[:,j],rtol=0,atol=2e-6)
            else:
                willingness = gain.max(1)
                preference = gain[:,0]-gain[:,1]
            first = np.where(preference>=0,1,2)
            if arm=='split':
                wrong = a[:,j]!=first
                assert (abs(preference[wrong])<=2e-6).all()
                near += int(wrong.sum())
                first = a[:,j]
            obs = p[idx,first]
            inp = np.column_stack((f,first==2,2*abs(obs-.5),abs(obs-p[:,0])))
            second = values(net,tag+'second',inp)[:,0]
            action = np.where(second>0,3,first)
            if arm=='split':
                wrong = action!=forced[:,j]
                assert (abs(second[wrong])<=2e-6).all()
            else:
                wrong = choices[:,j,ARMS.index(arm)]!=action*(willingness>0)
                assert ((abs(second)<=2e-6)|(abs(preference)<=2e-6)|(abs(willingness)<=2e-6)|~wrong).all()
            near += int(wrong.sum())
        if test:
            b,c1,c3,b1,b3 = mentor['params'][j]
            first = np.where(abs(x[:,5])>=np.where(k==1,c1,c3),1,2)
            both = abs(p[idx,first]-.5)<=np.where(first==1,b1,b3)
            rule = np.where(abs(p[:,0]-.5)>b,0,np.where(both,3,first))
            equal(rule,choices[:,j,5])
    if test:
        by_price,common,local,lc = record['bias']
        for i,b in [(0,by_price),(1,common),(2,0.),(8,local),(9,lc),
                    (10,by_price[0]),(11,by_price[1]),(12,by_price[2])]:
            equal(choices[:,:,i],(s.astype(float)>b)*forced)
    return near


def calibrate(z,panel):
    y,p,s,a = [z[panel+'_'+v] for v in ('y','p','score','forced')]
    gain = (y[:,None]-p[:,:1].astype(float))**2
    p1 = p[np.arange(len(y))[:,None],a].astype(float)
    v = gain - (y[:,None]-p1)**2 - T*(1+(a==3).astype(int)) - 1/480
    grid = sorted(np.arange(-50,51)/500,key=lambda b:(abs(b),-b))
    equal(z['grid'],grid)
    # Sort once and compute the objective by suffix sums, unlike the training code.
    curves = []
    for j in range(3):
        ii = s[:,j].argsort()
        above = np.r_[np.cumsum(v[ii,j][::-1])[::-1],0.]
        cut = np.searchsorted(s[ii,j].astype(float),grid,side='right')
        curves.append(above[cut]/len(y))
    curves = np.array(curves)
    equal(curves.T,z[panel+'_curve'])
    best = np.asarray(grid)[curves.argmax(1)]
    common = np.full(3,grid[curves.sum(0).argmax()])
    return np.vstack((best,common))


def stats(panel,line,table,rows):
    p,y,a = [line[panel+'_'+k] for k in ('p','y','choices')]
    q = (a>0).astype(int)+(a==3)
    cost = T[None,:,None]*q
    pred = p[np.arange(len(y))[:,None,None],a].astype(float)
    err = np.abs(pred-y[:,None,None])
    reward = .24-err**2-cost
    extra = np.maximum(0,q-q[:,:,6:7])
    management = np.where(a>0,28,13)*np.array([4,4,4,4,4,0,24,0,4,4,4,4,4])/28800
    fields = dict(mse=err**2,accuracy=(err<.5)+.5*(err==.5),pay=(a>0),
                  quota=q,cost=cost,reward=reward,management=management,
                  charged=reward-management,excess=extra)
    seed = int(line['seed'])
    for j,price in enumerate(PRICES):
        sl = slice(j,j+1) if j<3 else slice(None)
        g = {}
        for i,arm in enumerate(ARMS):
            r = table[(seed,price,arm)]
            assert r['panel']==panel
            view = i if i<10 else slice(10,13)
            g[arm] = {k:v[:,sl,view].mean() for k,v in fields.items()}
            for k,v in g[arm].items():
                equal(v,float(r[k]))
        m = g['adaptive']
        r = rows[(seed,panel,price)]
        computed = {'vs_'+k:m['charged']-g[k]['charged'] for k in ARMS[1:]}
        for k in ('global','split'):
            for v in ('mse','cost','management','quota','excess','pay'):
                computed[v+'_change_'+k] = m[v]-g[k][v]
            change = (a[:,sl,0]>0).astype(int)-(a[:,sl,ARMS.index(k)]>0)
            computed['added_'+k] = (change==1).mean()
            computed['removed_'+k] = (change==-1).mean()
        computed['local_vs_global_local'] = g['local']['charged']-g['local_global']['charged']
        computed['local_vs_split'] = g['local']['charged']-g['split']['charged']
        computed['different'] = int(len(set(line['bias'][0]))>=2 and
                                    (computed['added_global']+computed['removed_global'])>0)
        assert set(computed)==set(r)-{'seed','panel','price'}
        for k,v in computed.items():
            equal(v,float(r[k]))


def verify_results(summary,rows):
    for panel in ('held','base','new'):
        for price in PRICES:
            group = [rows[(seed,panel,price)] for seed in SEEDS]
            s = summary['panels'][panel][price]
            assert s['wins']==sum(float(r['vs_split'])>0 for r in group)
            assert s['different']==sum(int(r['different']) for r in group)
            assert set(s['estimates'])==set(group[0])-{'seed','panel','price','different'}
            for k,ci in s['estimates'].items():
                x = np.array([float(r[k]) for r in group])
                mean = x.mean()
                half = 2.178813*np.sqrt(np.sum((x-mean)**2)/156)
                equal(ci,[mean,mean-half,mean+half])
    h = summary['panels']['held']
    hi = h['high']['estimates']
    all_prices = h['all']['estimates']
    calibration = (hi['vs_split'][1]>0 and h['high']['wins']>=10 and hi['mse_change_split'][2]<.002
        and all_prices['vs_split'][1]>0 and summary['panels']['base']['all']['estimates']['vs_split'][1]>-.002
        and min(h[k]['estimates']['vs_split'][1] for k in ('low','mid'))>-.002)
    tariff = (hi['vs_global'][1]>0 and all_prices['vs_global'][1]>0
              and all_prices['vs_permuted'][1]>0 and h['all']['different']>=10)
    peers = min(g['vs_'+k][1] for g in (hi,all_prices) for k in ('joint','flat','rule'))>0
    assert (calibration,tariff,peers)==tuple(all(summary['checks'][k].values())
                                            for k in ('calibration','tariff','competitors'))
    assert (calibration,calibration and tariff,calibration and tariff and peers)==tuple(
        summary[k] for k in ('calibration','primary','practical'))


def read(folder,name,keys):
    with (folder/(name+'.csv')).open() as f:
        rows = list(csv.DictReader(f))
    out = {tuple([int(r['seed'])]+[r[k] for k in keys]):r for r in rows}
    assert len(out)==len(rows)
    return out


def audit(folder):
    assert __debug__
    summary = json.loads((folder/'summary.json').read_text())
    rows = read(folder,'lines',['panel','price'])
    frozen = read(folder,'frozen',['arm'])
    tables = {k:read(folder,'policies_'+k,['price','arm']) for k in ('held','base','new')}
    assert len(rows)==156 and len(frozen)==52 and all(len(t)==572 for t in tables.values())
    fp = hashlib.sha256((folder/'frozen.csv').read_bytes()).hexdigest()
    near,count = 0,0
    for seed in SEEDS:
        with np.load(folder/f'cal{seed}.npz',allow_pickle=False) as z:
            calibration = {k:z[k] for k in z}
        with np.load(folder/f'line{seed}.npz',allow_pickle=False) as z:
            line = {k:z[k] for k in z}
        assert str(line['frozen'])==fp
        for data in (calibration,line):
            assert int(data['seed'])==seed and int(data['key'])==seed-1000
            equal(data['tariffs'],T)
            count += len(data)
        core = source(1,seed-9000,calibration['core_digest'])
        teacher = source(5,seed-5000,calibration['teacher_digest'])
        part = source(9,seed-1000,calibration['model_digest'])
        equal(calibration['params'],teacher['params'])
        for k,v in part.items():
            if k.startswith(('split_','flat_','joint_')) and k.endswith(('.weight','.bias')):
                np.testing.assert_array_equal(v,calibration[k],strict=True)
        for k in ('source','local'):
            near += probe_checks(seed+100000,calibration,k,core,teacher,part)
        params = np.vstack([calibrate(calibration,k) for k in ('source','local')])
        equal(calibration['bias'],params)
        equal(line['bias'],params)
        for bias,name in zip(params,('adaptive','global','local','local_global')):
            equal(bias,[float(frozen[seed,name][j]) for j in PRICES[:3]])
        for panel,t in tables.items():
            near += probe_checks(seed,line,panel,core,teacher,part)
            stats(panel,line,t,rows)
    verify_results(summary,rows)
    print('Verified 13 lines,',count,'arrays, 106496 calibration cases and 106496 test cases.')
    print('All 52 threshold vectors reproduced from independent cumulative curves.',fp)
    print('All 1716 policy rows, 156 paired rows, intervals and decisions agree.')
    print('Near-boundary differences in NumPy replay of neural outputs (tolerance 2e-6):',near)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
