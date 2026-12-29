"""Paired training with additional receipt coverage, same payout histories."""
from run48a import (ROOT,PANEL,previous,read,save,same,simulate,ag,np,
                    ProcessPoolExecutor,hashlib,sys)
from run48 import PATHS

ARMS = ('control','coverage')


def job(args):
    row,mode = args
    seed = int(row['seed'])
    base = ROOT/f'artifacts/resume_{seed}.zip'
    path = ROOT/f'artifacts/coverage_{seed}.zip'
    h,d = read(base)
    table,sha = previous(seed)
    assert h['base']==sha
    meta = dict(row=row,base=hashlib.sha256(base.read_bytes()).hexdigest(),
                arms=list(ARMS),training=483,test=484)
    data = {}
    for arm in ARMS:
        rates = d['delivery']/128.
        if arm=='coverage':
            rates = np.vstack([rates,[[0,.5],[.5,.5],[.5,1.]]])
        rng = np.random.default_rng([seed,483])
        net,weights = ag.train(rng,d['gain'],d['counts']/PATHS,rates)
        records = simulate(net,seed,table,tag=484)
        data[arm+'_rates'] = rates
        data.update({arm+'_'+k:v for k,v in weights.items()})
        data[arm+'_trace'] = records.pop('trace')
        if arm=='control':
            data.update(records)
        else:
            same(records,{k:data[k] for k in records})
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    return f'{seed} {mode} OK {len(r)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay') and len(PANEL)==13
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in PANEL]):
            print(report,flush=True)
