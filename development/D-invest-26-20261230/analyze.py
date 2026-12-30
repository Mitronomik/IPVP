from decide import *
def avg(x):return float(np.mean(x,dtype=np.float64))
def group(records,keys):
    parts={}
    for r in records:parts.setdefault(tuple(r[k] for k in keys),[]).append(r)
    return [dict(**dict(zip(keys,key)),**{v:avg([x[v] for x in p]) for v in records[0]
                 if v not in ('block','seed','world','method','group','epoch')}) for key,p in parts.items()]
def metrics(y,mask,pred,constant):
    n=len(y);buy=avg(mask)
    out=dict(net=avg(mask*y),buy=buy,spent=buy*40,mix=buy*avg(y),force=avg(y),
             saved=avg(np.maximum(-y,0)*~mask),missed=avg(np.maximum(y,0)*~mask),
             skip_loss=int(((y<0)&~mask).sum()),skip_profit=int(((y>0)&~mask).sum()),
             skip_zero=int(((y==0)&~mask).sum()),wins=int((y>0).sum()),losses=int((y<0).sum()),n=n)
    if pred is not None:
        out.update(mse=avg((pred-y)**2),base=avg((constant-y)**2),constant=float(constant),
                   mae=avg(abs(pred-y)),forecast=avg(pred))
    return out
def main():
    check_lock()
    full=[];forecasts=[];train=[];curves=[];sample=[];ref={}
    for i,s in enumerate(SEEDS):
        for method in ARMS:
            z=read(method+str(s))
            ref[s,method]=avg(z['label'][np.isfinite(z['label'])]) if np.isfinite(z['label']).any() else 0.
            for e in range(8):
                ix=slice(e*576,(e+1)*576)
                buy=z['buy'][ix];label=z['label'][ix];pred=z['pred'][ix]
                train.append(dict(seed=s,method=method,epoch=e+1,proposed=int((pred>0).sum()),
                            bought=int(buy.sum()),revealed=int(np.isfinite(label).sum()),extra=int((buy&(pred<=0)).sum()),
                            reward=avg(np.where(buy,label,0)),forecast=avg(pred)))
    for b in BLOCK:
        h=read(f'lock{b}');o=read(f'out{b}')
        for i,s in enumerate(SEEDS):
            for k,world in enumerate(('41','14','11','44')):
                common=dict(block=b,seed=s,world=world,group='mixed' if k<2 else 'same')
                y=o['potential'][i,k].mean(-1)
                for m,method in enumerate(NAMES):
                    buy=h['buy'][i,m,k]
                    assert np.array_equal(buy*y,o['net'][i,m,k].mean(-1))
                    full.append(dict(**common,method=method,**metrics(y,buy,None,0)))
                    if m<4 or m==6:
                        pred=h['score'][i,m,k] if m<4 else h['legacy'][i,k]
                        val=metrics(y,buy,pred,ref.get((s,method),0.))
                        forecasts.append(dict(**common,method=method,**val))
                        if k<2:
                            sample.extend((method,u,v) for u,v in zip(pred,y))
                for ai,method in enumerate(ARMS):
                    for e in range(8):
                        pred=h['curves'][i,ai,e,k]
                        curves.append(dict(**common,epoch=e+1,method=method,
                            net=avg((pred>0)*y),buy=avg(pred>0),mse=avg((pred-y)**2)))
    write('profile',full);write('forecast',forecasts);write('training',train);write('curve',curves)
    write('progress',group(curves,['group','method','epoch']))
    write('training_mean',group(train,['method','epoch']))
    for name,keys in [('summary',['group','method']),('blocks',['block','group','method']),
                      ('seeds',['seed','group','method']),('worlds',['world','method'])]:write(name,group(full,keys))
    write('mse',group(forecasts,['group','method']))
    counts=[];cal=[]
    for method in NAMES:
        a=[r for r in full if r['method']==method and r['group']=='mixed']
        counts.append(dict(method=method,**{k:sum(r[k] for r in a) for k in ('n','wins','losses','skip_loss','skip_profit','skip_zero')},
              purchases=round(sum(r['n']*r['buy'] for r in a))))
        t=[(p,y) for m,p,y in sample if m==method]
        if not t:continue
        p,y=np.array(t).T
        edges=[-np.inf,-.02,-.005,0,.005,.02,.05,np.inf]
        for lo,hi in [*zip(edges,edges[1:]),(-np.inf,0),(0,np.inf)]:
            use=(p>lo)&(p<=hi)
            def sel(x):return avg(x[use]) if use.any() else None
            cal.append(dict(method=method,above=lo,through=hi,n=int(use.sum()),prediction=sel(p),actual=sel(y),
                            mse=sel((p-y)**2),mae=sel(abs(p-y)),profitable=sel(y>0)))
    write('counts',counts);write('calibration',cal)
    tests=[];deltas=[];flags={}
    def test(m,k,a,b):
        values=[x-y for x,y in zip(a,b)]
        w=sum(v>0 for v in values);good=w>=10 and avg(values)>0
        tests.append(dict(method=m,test=k,delta=avg(values),wins=w,ties=values.count(0),losses=sum(v<0 for v in values),met=int(good)))
        deltas.extend(dict(block=b0,method=m,test=k,delta=v) for b0,v in zip(BLOCK,values))
        return good
    def seq(m,k='net'):
        source=forecasts if k in ('base','mse') else full
        return [avg([v[k] for v in source if v['block']==b and v['group']=='mixed' and v['method']==m]) for b in BLOCK]
    for m in ARMS:
        sel=[test(m,'net_minus_'+k,seq(m),seq(k)) for k in ['Init','ForceB','Zero']]
        sel.append(test(m,'net_minus_Mix',seq(m),seq(m,'mix')))
        val=[test(m,'MSE_Init_minus_model',seq('Init','mse'),seq(m,'mse')),
             test(m,'MSE_constant_minus_model',seq(m,'base'),seq(m,'mse'))]
        flags[m]=dict(selection=all(sel),valuation=all(val),joint=all(sel+val))
    for k in ('Probe','Full','GateB25'):
        test(k,'net_minus_Own',seq(k),seq('Own'))
        test(k,'MSE_Own_minus_model',seq('Own','mse'),seq(k,'mse'))
    write('tests',tests);write('deltas',deltas)
    with open('results/decision.json','x') as out:json.dump(flags,out,indent=2)
    print(flags)
if __name__=='__main__':main()
