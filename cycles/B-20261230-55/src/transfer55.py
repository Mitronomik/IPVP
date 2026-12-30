"""Frozen new tape comparison after B55A. No per-line method selection."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from extend55 import A,MAIN,SIZES,ROOT,read,hashlib,a,ProcessPoolExecutor
from score55 import deploy,sources,roles,KNOWN,PRICE,prior,TOL

OUT = A/'results'
EXTRA = (12,20,28,40,64)


def evaluate(row):
    seed = int(row['seed'])
    parent = ROOT/f'artifacts/recovery_{seed}.zip'
    _,d = read(parent)
    h,r = read(A/f'artifacts/transfer_{seed}.zip')
    assert h['base']==hashlib.sha256(parent.read_bytes()).hexdigest()
    nets,g,act,_,_ = prior(seed)
    src,weights = sources(seed,d)
    for k in ('free','manual'):
        del src[k],weights[k]
    for k in ('deep','multi'):
        weights[k] = r[k]
        src[k] = (r,k+'_gate') if r[k+'_chosen'][0]>=0 else src['current']
    state = np.array([(n,k,1,0) for n in KNOWN for k in range(n+1)])
    tasks = a.Tasks(state,nets[0],g)
    def intact(z):
        return min(z['d'],z['v'])>0 and z['shared']==0 and z['flips']==0
    before = roles(d['current'],tasks)
    group = 'lost32' if not intact(before[-1]) else ('intact' if all(map(intact,before)) else 'prefix')
    ident = dict(seed=seed,group=group)
    line = dict(**ident,alarm=int(r['alarms'].any()),screens=sum(h['screens']),
                deep_tried=len(r['deep_visited']),multi_tried=len(r['multi_visited']))
    tests = deploy(seed,ident,nets,g,act,src,weights,stream=555)
    mask_records = []
    for k,theta in weights.items():
        rec = roles(theta,tasks)
        line[k+'_separated'] = int(all(map(intact,rec)))
        line[k+'_clean32'] = int(intact(rec[-1]))
        mask_records.extend(dict(**ident,method=k,**z) for z in rec)
        for m in EXTRA:
            pair = a.masks(theta,m)
            n,v,both = a.counts(pair)
            mask_records.append(dict(**ident,method=k,m=m,d=n,v=v,shared=both,unused=m-n-v+both,
                         route=''.join('XDV*'[u+2*w] for u,w in pair.T.astype(int))))
        selected = [z for z in tests if z['method']==k and z['price']==PRICE]
        for field in ('gain','blocks','observed'):
            line[k+'_'+field] = np.mean([z[field] for z in selected])
    gap = line['current_gain']-line['past_gain']
    for k in ('final','deep','multi'):
        delta = line[k+'_gain']-line['current_gain']
        line[k+'_delta'] = delta
        line[k+'_strict'] = int(line[k+'_separated'] and delta>=-TOL and gap+delta>TOL)
        line[k+'_soft'] = int(line[k+'_separated'] and gap>TOL and delta>=-.05*gap-TOL)
        line[k+'_strict32'] = int(line[k+'_clean32'] and delta>=-TOL and gap+delta>TOL)
    if group=='intact':
        assert np.array_equal(d['current'],r['multi'])
    return line,mask_records,tests


def main():
    with ProcessPoolExecutor(4) as pool:
        batch = list(pool.map(evaluate,MAIN))
    frame = pd.DataFrame([b[0] for b in batch])
    masks = pd.DataFrame([m for b in batch for m in b[1]])
    raw = pd.DataFrame([m for b in batch for m in b[2]])
    masks.to_csv(OUT/'roles.csv',index=False)
    raw.to_csv(OUT/'test.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    frame.to_csv(OUT/'lines.csv',index=False)
    ci = []
    for label,lines in [('lost_any',frame[frame.group!='intact']),('lost32',frame[frame.group=='lost32'])]:
        for key in ('final','deep','multi'):
            x = lines[key+'_delta']
            w = x.sem()*student.ppf(.975,len(x)-1)
            ci.append(dict(group=label,method=key,n=len(lines),mean=x.mean(),lower=x.mean()-w,
               upper=x.mean()+w,separated=lines[key+'_separated'].sum(),strict=lines[key+'_strict'].sum(),
               soft=lines[key+'_soft'].sum(),strict32=lines[key+'_strict32'].sum()))
    result = pd.DataFrame(ci)
    result.to_csv(OUT/'intervals.csv',index=False)
    print(result.to_string(index=False))
    z = result.query("group=='lost_any' and method=='multi'").iloc[0]
    assert z.n==10 and (frame.group=='intact').sum()==3
    print('strict pass',bool(z.strict>=9 and z.lower>=0))


if __name__=='__main__':
    main()
