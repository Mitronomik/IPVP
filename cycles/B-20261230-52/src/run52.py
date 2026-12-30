"""Independent episodes. Only proposed and paid purchases create learning records."""
import csv,sys,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B51 = ROOT.parent/'B-20261229-51'
sys.path.insert(0,str(B51/'src'))
from run51 import ai,restore,read,save,same,digest
import agent52 as learn

COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
KNOWN = (4,8,16,24,32,48)
NOVEL = (6,12,20,28,40,56)
TRAIN,VALID,TEST = 8192,4096,4096
TAGS = ('learned','shuffle')


def parent(seed):
    file = B51/f'artifacts/audit_{seed}.zip'
    h,d = read(file)
    assert int(h['row']['seed'])==seed
    return restore(d),d['g'],d['actions'],hashlib.sha256(file.read_bytes()).hexdigest()


def generate(seed,stream,n,size):
    rng = np.random.default_rng([seed,stream,n])
    ids = rng.random((size,12)).argsort(1)//4
    q = rng.random(ids.shape)
    k = rng.binomial(n,q)
    return ids,k,rng.binomial(ai.M,q),rng.binomial(learn.H,q)


def dictionary(n,nets,g,actions):
    ids,k = np.indices((3,n+1)).reshape(2,-1)
    old,new = actions[:,ids]
    table = learn.inputs(nets,g,old,new,k,np.full_like(k,n))
    return table.reshape(3,n+1,-1)


def issue(n,nets,g,actions,ids,k,price):
    table = dictionary(n,nets,g,actions)
    x = table[ids,k]
    gross = x[:,:,4]
    order = np.argsort(-gross,axis=1,kind='stable')
    rank = np.argsort(order,axis=1)
    return x,(rank<ai.BUDGET)&(gross>price)


def feedback(n,nets,g,actions,ids,k,paid,read_paid):
    # No access to outcomes at sites outside the paid mask.
    answer,future = read_paid(paid)
    old,new = actions[:,ids[paid]]
    hits = k[paid]
    def decision(t,m):
        back = ai.rollback(nets[0],g,old,new,t,np.full_like(t,m))
        return np.where(back,old,new)
    before = decision(hits,n)
    after = decision(hits+answer,n+ai.M)
    return (after-before)*(learn.H*g[0]+future*(g[1]-g[0]))


def log(seed,stream,sizes,count,nets,g,actions):
    records,hashes = [],[]
    for i,n in enumerate(sizes):
        ids,k,ans,fut = generate(seed,stream,n,count)
        x,paid = issue(n,nets,g,actions,ids,k,learn.PRICE)
        cash = feedback(n,nets,g,actions,ids,k,paid,lambda mask:(ans[mask],fut[mask]))
        ep = np.nonzero(paid)[0]+count*i
        records.append((x[paid],cash,ep))
        hashes.append(digest(ids,k,paid,ans[paid],fut[paid],cash))
    return (*[np.concatenate(a) for a in zip(*records)],np.stack(hashes))


def unpack(d,tag):
    return {p:d[tag+'_'+p] for p in 'ubvdwe'}


def job(args):
    row,mode = args
    seed = int(row['seed'])
    nets,g,actions,base = parent(seed)
    def logs(s,sizes,count):
        return log(seed,s,sizes,count,nets,g,actions)
    x,y,ix,sig = logs(520,KNOWN,TRAIN)
    val = logs(521,KNOWN,VALID)
    control = logs(521,(0,),VALID)
    d = dict(train_hash=sig,valid_hash=val[-1],control_hash=control[-1],g=g,
             records=np.array([len(y),len(val[1]),len(control[1])]))
    limits = np.array([learn.cutoff(x[:,j],y-learn.PRICE) for j in (1,3)])
    d['cutoffs'] = limits
    d['simple_scores'] = ((val[0][:,[1,3]]<=limits)*(val[1]-learn.PRICE)[:,None]).sum(0)/(len(KNOWN)*VALID)
    for tag in TAGS:
        model,trace = learn.fit(seed,x,y,tag=='shuffle')
        d.update({tag+'_'+key:a for key,a in dict(**model,**trace).items()})
        d[tag+'_validation'] = learn.evidence(model,*val[:3],len(KNOWN)*VALID)
        d[tag+'_control'] = learn.evidence(model,*control[:3],VALID)
    h = dict(row=row,base=base,train=TRAIN,validation=VALID,sizes=KNOWN,price=learn.PRICE,
             evidence=['bias','se_bias','net_gain','se_gain','adopt'],cutoffs=['log_n','abs_margin'])
    h['sizes'] = list(KNOWN)
    file = ROOT/f'artifacts/spending_{seed}.zip'
    if mode=='fit':
        save(file,h,d)
    meta,r = read(file)
    assert meta==h
    same(d,r)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(file.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
