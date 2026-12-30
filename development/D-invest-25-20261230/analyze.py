from decide import *
def avg(x):return float(np.mean(x,dtype=np.float64))
def group(records,keys):
    parts={}
    for r in records:parts.setdefault(tuple(r[k] for k in keys),[]).append(r)
    return [dict(**dict(zip(keys,key)),**{v:avg([x[v] for x in p]) for v in records[0]
                 if v not in ('block','seed','world','method','group','kind','fee')}) for key,p in parts.items()]
def grid():
    g=np.arange(-1000,1001)*.001
    out=[];profiles=[]
    for s in SEEDS:
        z=read(f'B{s}')
        for k in (1,2,3):
            for c in (1,4):
                v=score(z,final_x(g,k,np.array(c)))
                mask=v>0
                start=np.where(mask&~np.r_[False,mask[:-1]])[0]
                end=np.where(mask&~np.r_[mask[1:],False])[0]
                profiles.append(v)
                out.append(dict(seed=s,length=k*10,c=c,runs=len(start),
                    accepted_grid=' '.join(f'{g[i]:.3f}..{g[j]:.3f}' for i,j in zip(start,end))))
    save('grid',a=g,B=np.stack(profiles).reshape(5,3,2,-1))
    write('grid',out)
def main():
    check_lock()
    full=[];refused=[];curves=[];swaps=[]
    for b in BLOCK:
        h=read(f'lock{b}');o=read(f'out{b}')
        for i,s in enumerate(SEEDS):
            for k,world in enumerate(('41','14','11','44')):
                common=dict(block=b,seed=s,world=world,group='mixed' if k<2 else 'same')
                lo,hi=o['bb'][i,:,k]>0
                swaps.append(dict(**common,low=avg(lo),high=avg(hi),tighten=avg(lo&~hi),relax=avg(~lo&hi),diff=avg(lo)-avg(hi)))
                for m,name in enumerate(METHODS):
                    buy=o['buy'][i,m,k]
                    take=o['take'][i,m,k]
                    full.append(dict(**common,method=name,buy=avg(buy),spent=40*avg(buy),net=avg(o['net'][i,m,k]),
                            gain=avg(o['earned'][i,m,k]),loss=avg(o['lost'][i,m,k]),accepted=avg(take),
                            hit=avg((take&(o['j'][i,:,None,:]>0)).sum(-1)),wrong=avg((take&(o['j'][i,:,None,:]<0)).sum(-1))))
                for d,kind in enumerate('AB'):
                    allowed=o['buy'][i,2*d+1,k]
                    y=o['net'][i,2*d,k].mean(-1)
                    paid=o['net'][i,2*d+1,k].mean(-1)
                    assert np.array_equal(allowed*y,paid)
                    rate=avg(allowed)
                    refused.append(dict(**common,kind=kind,n=len(y),buy=rate,force=avg(y),gate=avg(paid),
                        mix=rate*avg(y),profitable=int((y>0).sum()),lossmaking=int((y<0).sum()),zero=int((y==0).sum()),
                        skip_profit=int(((y>0)&~allowed).sum()),skip_loss=int(((y<0)&~allowed).sum()),
                        skip_zero=int(((y==0)&~allowed).sum()),saved=avg(np.maximum(-y,0)*~allowed),
                        missed=avg(np.maximum(y,0)*~allowed)))
                gross=o['net'][i,2,k].mean(-1)+COST
                pred=h['predicted'][i,1,k].mean(-1)
                for fee in (0,COST,.02,.08):
                    use=pred>fee
                    curves.append(dict(**common,fee=fee,buy=avg(use),net=avg(use*(gross-fee)),
                                       force=avg(gross-fee),mix=avg(use)*avg(gross-fee)))
    grid()
    for name,rows0 in [('profile',full),('refusals',refused),('swaps',swaps),('fees',curves)]:write(name,rows0)
    for name,keys in [('summary',['group','method']),('blocks',['block','group','method']),
                      ('seeds',['seed','group','method']),('worlds',['world','method'])]:write(name,group(full,keys))
    write('fee_summary',group(curves,['group','fee']))
    write('swaps_summary',group(swaps,['group']))
    report=[]
    for typ in 'AB':
        for mode in ('mixed','same'):
            sub=[r for r in refused if r['kind']==typ and r['group']==mode]
            tot=lambda k:sum(r[k] for r in sub)
            share=lambda k,n:tot(k)/tot(n) if tot(n) else None
            report.append(dict(group=mode,kind=typ,**{k:tot(k) for k in ['n','profitable','lossmaking','zero','skip_profit','skip_loss','skip_zero']},
                               skip_if_loss=share('skip_loss','lossmaking'),skip_if_profit=share('skip_profit','profitable'),
                               skip_if_zero=share('skip_zero','zero'),**{k:avg([r[k] for r in sub]) for k in ['saved','missed','force','gate','mix','buy']}))
    write('selection',report)
    tests=[];parts=[]
    def test(name,z,scope):
        w=sum(v>0 for v in z);d=avg(z)
        tests.append(dict(scope=scope,name=name,delta=d,wins=w,ties=z.count(0),losses=sum(v<0 for v in z),met=int(d>0 and w>=10)))
        parts.extend(dict(block=b,name=name,delta=v) for b,v in zip(BLOCK,z))
    def seq(data,fun):
        return [avg([fun(r) for r in data if r['block']==b and r['group']=='mixed']) for b in BLOCK]
    for typ in 'BA':
        subset=[r for r in refused if r['kind']==typ]
        for ctrl in ['force','zero_pay','mix']:
            test('Gate'+typ+'-minus-'+ctrl,seq(subset,lambda r:r['gate']-r.get(ctrl,0)),'refusal' if typ=='B' else 'secondary')
    test('low-minus-high',seq(swaps,lambda r:r['diff']),'criterion')
    def pair(a,v,scope):
        d=[x for x in full if x['method']==a];e=[x for x in full if x['method']==v]
        test(a+'-minus-'+v,seq([dict(**x,diff=x['net']-y['net']) for x,y in zip(d,e)],lambda r:r['diff']),scope)
    for v in ['ForceA','BlindB','HighB','FlipB']:pair('ForceB',v,'criterion')
    pair('GateB','GateA','combined')
    write('tests',tests);write('deltas',parts)
    flags={k:all(r['met'] for r in tests if r['scope']==k) for k in ['refusal','criterion','combined']}
    flags.update(full=all(flags.values()))
    with open('results/decision.json','x') as out:json.dump(flags,out,indent=2)
    print(flags)
if __name__=='__main__':main()
