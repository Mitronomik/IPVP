"""B56A stage 1: fix the policies and all queries before auditing them."""
from run56 import ROOT,B55,read,save,same,hidden,profile,ag,a,csv,sys,np,hashlib

A = ROOT/'A'
SEEDS_A = [int(row['seed']) for row in csv.DictReader((A/'audit/cohort.csv').open())]
METHODS = ('self','linear','binary','small')
SIZES = tuple(m for m in ag.OPEN if m!=8)


def panel(pool):
    seen = set()
    for i,theta in enumerate(pool):
        masks = [a.masks(theta,m) for m in ag.OLD+(8,)]
        if any(not z.any(1).all() or z.all(0).any() for z in masks):
            continue
        key = b''.join(z.tobytes() for z in masks[:3])
        if key in seen:
            continue
        seen.add(key)
        yield i
        if len(seen)==24:
            break


def propose(seed,theta):
    obs = profile(theta)
    out = dict(profile=obs)
    for arm in METHODS:
        cases = np.full((ag.LIMIT,2),-1,dtype=int)
        if arm=='small':
            cases[:] = [[m,0] for m in SIZES[:ag.LIMIT]]
        else:
            x = np.where(obs>0,1.,-1.) if arm=='binary' else obs
            forecast,beta,scale = ag.propose(x,hidden(seed),linear=arm=='linear')
            used = [8]
            for i in range(ag.LIMIT):
                pair = ag.choose(forecast,used)
                if pair is None:
                    break
                cases[i] = pair
                used.append(pair[0])
            out[arm+'_forecast'] = forecast[forecast[:,0]!=8]
            if beta is not None:
                out[arm+'_beta'] = beta
                out[arm+'_scale'] = scale
        out[arm+'_cases'] = cases
    return out


def job(seed,mode):
    path = B55/f'artifacts/recovery_{seed}.zip'
    _,d = read(path)
    ids = np.array(list(panel(d['pool'])),dtype=int)
    logs = [propose(seed,d['pool'][i]) for i in ids]
    result = dict(indices=ids,hidden=hidden(seed),theta=d['pool'][ids])
    if logs:
        result.update({k:np.stack([r[k] for r in logs]) for k in logs[0]})
    meta = dict(seed=seed,count=len(ids),base=hashlib.sha256(path.read_bytes()).hexdigest())
    out = A/f'artifacts/panel_{seed}.zip'
    if mode=='fit':
        save(out,meta,result)
    h,r = read(out)
    assert h==meta
    same(r,result)
    print(seed,mode,'OK',len(ids),'cases',len(result),'arrays',hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay')
    for s in SEEDS_A:
        job(s,sys.argv[1])
