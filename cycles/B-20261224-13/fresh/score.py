from learn import *
def compute(dest):
    dest.mkdir(exist_ok=True,parents=True)
    stats=[];contrast=[];weights=[]
    for i in range(16):
        g=newseed(i)
        with zipfile.ZipFile(ROOT/f'artifacts/fit_{g}.zip') as z:
            for name in sorted(k for k in z.namelist() if '/' in k):
                if '/0/' in name:assert z.read(name)==z.read('E'+name[1:])
                weights.append(dict(seed=g,member=name,sha256=hashlib.sha256(z.read(name)).hexdigest()))
        d,_=read(ROOT/f'artifacts/test_{g}.zip')
        x=bits(d['first'][-1]);c=d['c'];maj=(x.sum(1)>=2).astype('uint8')
        lone=x[np.arange(len(x)),c];q=lone!=maj
        split=x.min(1)!=x.max(1)
        ys=np.stack([d['truth_'+tag][-1] for tag in ('S','P')])
        count=int((ys[:,q]!=maj[q]).sum())
        minimum=min(int(((c==j)&q).sum()) for j in range(3))
        coverage=minimum>=150 and min(count,2*q.sum()-count)>=300
        for mode in ('echo','clean'):
            pair={}
            for arm in 'EF':
                pred=np.stack([d[arm+'/'+mode+'/'+tag+'/answer'] for tag in ('S','P')])
                pair[arm]=scores(d,maj,lone,q,split,ys,pred)
                stats.append(dict(seed=g,arm=arm,mode=mode,**pair[arm]))
            f=pair['F']
            gain=f['critical']-pair['E']['critical']
            passed=coverage and f['critical']>=.75 and min(f['pair_recall'],f['single_recall'])>=.65 and gain>=.15
            contrast.append(dict(seed=g,mode=mode,n=int(q.sum()),pair=count,min_role=minimum,coverage=int(coverage),gain=gain,joint=int(passed)))
    for fn,data,keys in [('methods',stats,['arm','mode']),('pairs',contrast,['mode'])]:
        export(dest/(fn+'.csv'),data)
        export(dest/(fn+'-summary.csv'),list(summarize(data,keys)))
    export(dest/'weights.csv',weights)
    rows=[r for r in contrast if r['mode']=='echo']
    gain=interval([r['gain'] for r in rows])
    count=sum(r['joint'] for r in rows)
    status=dict(joint=wilson(count,16),gain=gain,passed=bool(count>=12 and gain['low']>0))
    (dest/'decision.json').write_text(json.dumps(status,indent=2)+'\n')
    print(status)
if __name__=='__main__':compute(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'fresh')
