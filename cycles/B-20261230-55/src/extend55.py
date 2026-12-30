"""B55A. Reuse the frozen mutation pool. Keep each visited prediction model."""
from run55 import ROOT,COHORT,parents,read,save,same,spending,a,mon,sys,hashlib,ProcessPoolExecutor,np

A = ROOT/'A'
MAIN = [r for r in COHORT if r['group']=='main' and r['origin']=='16']
SIZES = (16,24,32)


def job(args):
    row,mode = args
    seed = int(row['seed'])
    path = ROOT/f'artifacts/recovery_{seed}.zip'
    h,d = read(path)
    base,_,train,valid = parents(seed)
    assert h['base']==base
    saved,banks = {},{}
    ref,alarms = {},{}
    for m in SIZES:
        x = mon.probe(seed,0,m)
        for tag in ('past','current'):
            y = mon.observe(x,a.masks(d[tag],m),d['order'])
            fitted = mon.fit(y,d['hidden'])
            saved.update({f'{tag}_{m}_{k}':v for k,v in fitted.items()})
        ref[m] = saved[f'past_{m}_score']
        alarms[m] = mon.detect(ref[m],saved[f'current_{m}_score'])
        banks[m] = mon.probe(seed,2,m)
    assert alarms[32]==bool(d['alarm'][0])
    pool = d['pool']
    order = np.argsort(-d['scores'],kind='stable')
    order = order[d['scores'][order]>-1.e4]
    mem = {m:{} for m in SIZES}
    records = {m:[] for m in SIZES}
    def screen(j,m):
        pair = a.masks(pool[j],m)
        code = np.packbits(pair).tobytes()
        if code not in mem[m]:
            x = mon.observe(banks[m],pair,d['order'])
            fit = mon.fit(x,d['hidden'])
            records[m].append(dict(index=j,**fit))
            mem[m][code] = mon.detect(ref[m],fit['score'])
        return mem[m][code]
    saved['alarms'] = np.array(list(alarms.values()))
    for name,lengths in [('deep',(32,)),('multi',SIZES)]:
        chosen,visited = -1,[]
        if any(alarms[m] for m in lengths):
            for j in order:
                visited.append(j)
                if not any(screen(j,m) for m in lengths):
                    chosen = int(j)
                    break
        if name=='deep' and d['chosen'][0]>=0:
            assert chosen==d['chosen'][0]
        saved[name+'_chosen'] = np.array([chosen])
        saved[name+'_visited'] = np.array(visited,dtype=int)
        saved[name] = pool[chosen] if chosen>=0 else d['current']
        if chosen>=0:
            gate = spending(seed,pool[chosen],train,valid)
            assert gate
            saved.update({name+'_gate_'+k:v for k,v in gate.items()})
    for m,batch in records.items():
        if batch:
            for k in batch[0]:
                saved[f'test_{m}_{k}'] = np.stack([r[k] for r in batch])
    meta = dict(row=row,base=hashlib.sha256(path.read_bytes()).hexdigest(),
                sizes=list(SIZES),screens=[len(records[m]) for m in SIZES])
    out = A/f'artifacts/transfer_{seed}.zip'
    if mode=='fit':
        save(out,meta,saved)
    header,arrays = read(out)
    assert meta==header
    same(saved,arrays)
    return f'{seed} {mode} OK {len(saved)} arrays {hashlib.sha256(out.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in MAIN]):
            print(report,flush=True)
