"""Summaries retain dependence: average within block, then across 12 blocks."""
from confirm import *
def average(a):return float(np.mean(a,dtype=np.float64))
def block(b):
    h=read(f'lock{b}');t=read(f'tape{b}')
    who=h['who'];bud=h['budget']
    j=np.asarray([float(x[0]) for x in truth(b)])[who]
    cost=np.maximum(-j[:,None],0)*PRICES[None,:,None,:]
    gain=np.maximum(j[:,None],0)
    # [seed,method,contract,row,repeat,finalist]
    p=np.stack([np.moveaxis(t['a'][i],1,-1)[bud[i]//10-1,np.searchsorted(t['idx'],who[i])].swapaxes(-1,-2) for i in range(len(SEEDS))])
    use=(bud[...,None,:]>0)
    take=use&(p>0)
    lost=cost[:,None,:,:,None,:]*take
    earned=gain[:,None,:,:,None,:]*take
    loss=lost.mean(-1)
    net=(earned-lost).mean(-1)-COST*use.any(-1)
    save(f'out{b}',j=j,cost=cost,take=take,lost=lost,earned=earned,net=net)
    records=[];preds=[];counts=[];paired=[]
    for si,s in enumerate(SEEDS):
        severe=(j[si]<0).all(-1)&(j[si,:,0]!=j[si,:,1])
        sign=np.sign(j[si,:,1]-j[si,:,0])
        assert severe.any()
        for k,name in enumerate(['41','14','11','44']):
            L=h['loss'][si,k];M=h['mean'][si,k];y=cost[si,k]
            preds.append(dict(block=b,seed=s,world=name,mse=average((L-y)**2),base=average((M-y)**2),
                mae=average(abs(L-y)),predicted=average(L),actual=average(y),bad_pairs=int(severe.sum()),
                risk_order=average(((L[:,0]-L[:,1])*sign)[severe]>0)))
            for mi,m in enumerate(MODES):
                budget=bud[si,mi,k];z=take[si,mi,k]
                delta=budget[:,0]-budget[:,1]
                records.append(dict(block=b,seed=s,world=name,policy=m,
                    net=average(net[si,mi,k]),loss=average(loss[si,mi,k]),gain=average(earned[si,mi,k]),
                    missed_gain=average(gain[si,0])-average(earned[si,mi,k]),
                    wrong_per_pair=average((z&(j[si,:,None,:]<0)).sum(-1)),
                    good_per_pair=average((z&(j[si,:,None,:]>0)).sum(-1)),
                    first=average(budget[:,0]),second=average(budget[:,1]),
                    price_gap=average(delta)*(1 if k==0 else -1) if k<2 else 0.,
                    severity_gap=average((delta*sign)[severe]) if k>=2 else 0.))
                counts.append(dict(block=b,seed=s,world=name,policy=m,n=len(delta),
                     ten=int((delta<0).sum()),equal=int((delta==0).sum()),thirty=int((delta>0).sum()),
                     more_severe=int((delta[severe]*sign[severe]>0).sum()),less_severe=int((delta[severe]*sign[severe]<0).sum()),
                     bad_pairs=int(severe.sum())))
        for mi,m in enumerate(MODES):
            d=bud[si,mi,0,:,0]-bud[si,mi,1,:,0]
            paired.append(dict(block=b,seed=s,policy=m,n=len(d),increased=int((d>0).sum()),
                same=int((d==0).sum()),decreased=int((d<0).sum()),change=average(d)))
    return records,preds,counts,paired
def agg(src,cols,keys):
    groups={}
    for row in src:
        k=tuple(row[f] for f in keys)
        groups.setdefault(k,[]).append(row)
    return [dict(**dict(zip(keys,k)),**{f:average([r[f] for r in v]) for f in cols}) for k,v in groups.items()]
def main():
    check_lock()
    full=[];pred=[];counts=[];pairs=[]
    for b in BLOCK:
        for out,new in zip([full,pred,counts,pairs],block(b)):out.extend(new)
    for name,v in zip(['profile','estimates','counts','paired'],[full,pred,counts,pairs]):write(name,v)
    for r in full:r['cost_group']='mixed' if r['world'] in ('41','14') else 'same'
    fields=list(full[0])[4:-1]
    stats=agg(full,fields,['block','policy','cost_group'])
    write('blocks',stats);write('summary',agg(full,fields,['policy','cost_group']))
    write('seeds',agg(full,fields,['seed','policy','cost_group']))
    write('worlds',agg(full,fields,['world','policy']))
    perf=agg(pred,list(pred[0])[3:],['block'])
    write('forecast',perf)
    tests=[];deltas=[]
    def test(name,x):
        wins=sum(d>0 for d in x);mean=average(x)
        tests.append(dict(test=name,delta=mean,wins=wins,ties=x.count(0),losses=sum(d<0 for d in x),
                          met=int(wins>=10 and mean>0)))
        deltas.extend(dict(block=b,test=name,delta=v) for b,v in zip(BLOCK,x))
    def profile(m,k,g='mixed'):return [r[k] for r in stats if r['policy']==m and r['cost_group']==g]
    test('base_mse_minus_L_mse',[r['base']-r['mse'] for r in perf])
    test('extra_pairs_for_high_cost',profile('Net','price_gap'))
    test('extra_pairs_for_worse_if_both_bad',profile('Net','severity_gap','same'))
    test('Equal_loss_minus_Net_loss',[y-x for x,y in zip(profile('Net','loss'),profile('Equal','loss'))])
    for m in ['Equal','Price','Mean','Blind','Flip','Risk','Zero']:
        test('Net_net_minus_'+m,[x-y for x,y in zip(profile('Net','net'),profile(m,'net'))])
    write('tests',tests);write('deltas',deltas)
    result=dict(targeting=all(t['met'] for t in tests[:3]),utility=all(t['met'] for t in tests[3:]),full=all(t['met'] for t in tests))
    with open('results/decision.json','x') as h:json.dump(result,h,indent=2)
    print(result)
if __name__=='__main__':main()
