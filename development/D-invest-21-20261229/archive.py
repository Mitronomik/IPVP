"""Known transfer task, observed active and passive leaders taken as-is."""
from analyze import *
import csv
def main():
    with (PRE/'results'/'transfer.csv').open() as f:
        legacy={(int(r['block']),int(r['panel']),int(r['seed'])):r for r in csv.DictReader(f)}
    rr=[]
    for b in range(421,433):
        with np.load(OLD/f'raw/X{b}.npz') as u:
            g=u['genes'][5:];gap=u['gaps'][5:];bits=u['actions'][5:].reshape(10,64,2,80,16)
        with np.load(OLD/f'raw/world{b}.npz') as d:a=gather(d['k'][5:],bits)
        post=prior(f'history_test{b}');v=gather(post['k'],post['bits'])
        with gzip.open(OLD/f'raw/values{b}.json.gz','rt') as f:raw=json.load(f)['genotypes']
        vals=[[Q(*map(int,raw[' '.join(map(str,x))][0])) for x in group] for group in g]
        store={}
        for s in SEEDS:
            z=offer(a,*model(s));l=z['lead']
            y=decide(a,v,l,z,model(s)[0])
            for name,dic in [('pre',z),('decision',y)]:store.update({str(s)+'_'+name+'_'+k:val for k,val in dic.items()})
            for t,ix in enumerate(l):
                j=vals[t];old=legacy[b,t,s]
                assert ix==int(old['leader_id']) and float(j[ix])==float(old['leader_J'])
                silent=int((gap[t,ix,:,99]>128).all())
                pick=y['N'][t]
                rr.append(dict(start=b,generation=t+6,seed=s,silent=silent,leader=ix,best=max(j),chosen=pick,chall=z['chall'][t],
                    ask=int(z['ask'][t]),gain=z['gain'][t],zero_score=z['pred'][t,ix] if silent else '',
                    leader_J=j[ix],D20_net=j[int(old['N_id'])]-int(old['asked'])*PRICE,
                    gross=j[pick],net=j[pick]-int(z['ask'][t])*PRICE,immediate=j[y['immediate'][t]],negative=int(j[pick]<0)))
        save('transfer'+str(b),**store)
    write('archive',[clean(r) for r in rr])
    tab=[]
    for s in [*SEEDS,'all']:
        for k in [1,0,'all']:
            z=[r for r in rr if (s=='all' or r['seed']==s) and (k=='all' or r['silent']==k)]
            tab.append(dict(seed=s,silent=k,n=len(z),neg=sum(r['negative'] for r in z),asked=sum(r['ask'] for r in z),
                **{f:float(avg([r[f] for r in z])) for f in ['leader_J','D20_net','gross','net','immediate']}))
    write('archive_summary',tab)
    print('Archived D19',len(rr),'decisions',flush=True)
if __name__=='__main__':main()
