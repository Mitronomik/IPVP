"""Descriptive transfer to archived D19 without parameter updates."""
from analysis import *
from screen import slots
from review import decide
def original(s):
    with np.load(OLD/f'raw/X{s}.npz') as u:
        g=u['genes'][5:];w=u['params'][5:];gap=u['gaps'][5:]
        bits=u['actions'][5:].reshape(10,64,2,80,16)
        with np.load(OLD/f'raw/world{s}.npz') as d:k=d['k'][5:]
        obs=gather(k,bits)
        assert np.array_equal(obs[...,0].sum(-1).reshape(10,64,160),u['reward'][5:])
        return g,w,gap,obs
def main():
    for s in range(421,433):
        g,w,gap,obs=original(s)
        p=slots(s,w,obs)
        save(f'history_plan{s}',**p)
    for s in range(421,433):
        g,w,gap,obs=original(s)
        p=read(f'history_plan{s}')
        ar,after=sample(s,7,40,gap)
        d=decide(s,obs,after,w,p)
        save(f'history_test{s}',**ar,**d)
    with open(OLD/'results/selection_diagnostics.csv') as f:
        cases=[r for r in csv.DictReader(f) if r['champion']=='False']
    assert len(cases)==62
    rr=[];trace=[]
    for s in range(421,433):
        g,w,gap,obs=original(s)
        p=read(f'history_plan{s}');d=read(f'history_test{s}')
        with gzip.open(OLD/f'raw/values{s}.json.gz','rt') as f:raw=json.load(f)['genotypes']
        obs0=rawtotal(obs)
        for t in range(10):
            val=[Q(*map(int,raw[' '.join(map(str,x))][0])) for x in g[t]]
            for j,seed in enumerate(SEEDS):
                row,_=summarize(p,d,s,t,seed,j,val,obs0[t])
                row['generation']=t+6
                rr.append(row)
                for c in cases:
                    if int(c['seed'])!=s or int(c['gen'])!=t+6:continue
                    i=int(c['row']);l=row['leader_id']
                    assert float(val[i])==float(c['J']) and i!=l
                    assert (val[i]>val[l])==(c['above_champ']=='True')
                    pref=row['challenger_id']==i
                    trace.append(dict(block=s,generation=t+6,row=i,seed=seed,strict=bool(p['strict'][j,t,i]),
                        superior=val[i]>val[l],chosen=pref,saved=pref and bool(row['asked']),
                        adopted=i==row['N_id'],rescued=pref and bool(row['rescued']),
                        equivalent_challenger=np.array_equal(gap[t,i],gap[t,row['challenger_id']]),
                        candidate_J=float(val[i]),leader_J=float(val[l])))
    assert len(trace)==310 and sum(r['superior'] for r in trace)==225
    write('transfer',rr);write('historical62',trace)
    write('transfer_policies',aggregate(rr));write('transfer_funnel',funnel(rr))
    print('D19 X, frozen 80 -> 120, new 40, all historical rows')
    for upper in (False,True):
        q=[r for r in trace if r['superior'] or not upper]
        print('only superior:',upper)
        for col in ('strict','chosen','saved','adopted','rescued','equivalent_challenger'):
            print(col,sum(r[col] for r in q),len({(r['block'],r['generation'],r['row']) for r in q if r[col]}))
if __name__=='__main__':main()
