"""Prespecified decisions and unthresholded profiles from frozen histories."""
from trials import *
import json
from collections import defaultdict
def avg(data,keys):
    parts=defaultdict(list)
    for r in data:parts[tuple(r[k] for k in keys)].append(r)
    result=[]
    for k,items in parts.items():
        labels=[s for s in items[0] if s not in (*keys,'block','seed')]
        values=np.array([[r[s] for s in labels] for r in items]).mean(0)
        result.append(dict(zip(keys,k),**dict(zip(labels,values))))
    return result

def scripted_metrics(z):
    # [permutation, 5 histories, G/R, step 6/7, actions]
    act=z.argmax(-1);out={}
    for timing,idx in [('early',0),('late',2)]:
        for t in (0,1):
            trials=act[:,idx:idx+2,0,t]==PERM[:,[1,0]]
            out[timing+'_individual'+str(t+6)]=trials.mean()
            out[timing+'_paired'+str(t+6)]=trials.all(1).mean()
        redraw=act[:,idx:idx+2,1,1]==PERM[:,2,None]
        out[timing+'_redraw7']=redraw.mean()
        out[timing+'_joint7']=(redraw&trials).mean()
        out[timing+'_change7']=(act[:,idx:idx+2,0,1]!=act[:,idx:idx+2,1,1]).mean()
    out['one_avoid_c']=(act[:,4,0,0]!=PERM[:,2]).mean()
    return out

def summarize(code,live):
    hits=(code%4==live);correct=(code<4)
    d={}
    for name,ids in [('G',[0]),('R',[1,2,3]),('R0',[1]),('R12',[2,3])]:
        for label,sl in [('before',slice(0,6)),('early',slice(6,9)),('end',slice(9,12)),('post',slice(6,12))]:
            ix=np.s_[sl,:,ids,:]
            d[f'{name}_{label}']=hits[ix].mean()
            d[f'{name}_{label}_correct']=correct[ix].mean()
    for i in range(3):
        d[f'G_port{i}']=hits[9:,:,0][live[9:,:,0]==i].mean()
        d[f'R_port{i}']=hits[9:,:,1:][live[9:,:,1:]==i].mean()
    d['early_mean']=(d['G_early']+d['R_early'])/2
    d['end_mean']=(d['G_end']+d['R_end'])/2
    return d

def contrasts(arm,z):
    key='erase' if 'M' in arm else 'reset'
    out={}
    for r in ['G','R']:
        out['late_'+r]=z['own'][r+'_end']-.6
        out[key+'_'+r]=z['own'][r+'_end']-z[key][r+'_end']-.10
    if 'S' in arm:out['flip']=z['own']['early_mean']-z['flip']['early_mean']-.05
    return out
def decide(pr,ops):
    verdict={};tests=[]
    for arm in ARMS:
        cases=[r for r in pr if r['arm']==arm and r['mode']=='own']
        assert tuple(r['seed'] for r in cases)==SEEDS
        bits=[];gates={}
        for label,key in [('accumulate','early_paired6'),('context','early_joint7')]:
            v=np.array([r[key] for r in cases])
            good=v>2/3
            # Fractions are multiples of 1/6 and 1/12. Compare integer counts too.
            n=6 if label=='accumulate' else 12
            counts=np.rint(v*n).astype(int)
            assert np.array_equal(good,3*counts>2*n)
            ok=bool(3*counts.sum()>2*n*len(SEEDS) and good.sum()>=4)
            tests.append(dict(arm=arm,test=label,mean_delta=v.mean()-2/3,blocks='',seeds=good.sum(),passed=int(ok),
                             **{f's{s}':v[i]-2/3 for i,s in enumerate(SEEDS)}))
            gates[label]=ok;bits.append(good)
        pr_both=bits[0]&bits[1]
        gates['paired_probes']=bool(all(gates.values()) and pr_both.sum()>=4)
        own_ok=[];seeds_ok=[]
        for test in dict.fromkeys(r['test'] for r in ops if r['arm']==arm):
            rows0=[r for r in ops if r['arm']==arm and r['test']==test]
            assert [(r['block'],r['seed']) for r in rows0]==list(itertools.product(BLOCKS,SEEDS))
            v=np.array([r['diff'] for r in rows0]).reshape(12,5)
            good=v.mean(0)>0;nb=(v.mean(1)>0).sum()
            ok=bool(v.mean()>0 and nb>=10 and good.sum()>=4)
            tests.append(dict(arm=arm,test=test,mean_delta=v.mean(),blocks=nb,seeds=good.sum(),passed=int(ok),
                             **{f's{s}':v[:,i].mean() for i,s in enumerate(SEEDS)}))
            own_ok.append(ok);seeds_ok.append(good)
        assert len(own_ok)==4+int('S' in arm)
        gates['native']=all(own_ok)
        gates['common_seeds']=[s for s,passed in zip(SEEDS,np.logical_and.reduce(seeds_ok+bits)) if passed]
        gates['full']=bool(gates['native'] and gates['paired_probes'] and len(gates['common_seeds'])>=4)
        verdict[arm]=gates
    return tests,verdict

def score():
    data=[];controls=[];curves=[];ops=[];effects=[];pr=[];forced=[]
    probe=read('probes')
    for arm in ARMS:
        for j,mode in enumerate(modes(arm)):
            for i,s in enumerate(SEEDS):
                z=probe[arm][j,i];meta=dict(arm=arm,mode=mode,seed=s)
                pr.append(dict(**meta,**scripted_metrics(z)))
                for k,case,reg,t in itertools.product(range(6),range(5),range(2),range(2)):
                    scores=z[k,case,reg,t]
                    forced.append(dict(**meta,order=''.join(map(str,PERM[k])),case=['X','Y','Xshort','Yshort','single'][case],
                        regime='GR'[reg],step=6+t,choice=scores.argmax(),**{f'p{u}':p for u,p in enumerate(probs(scores))}))
    for b in BLOCKS:
        d=read(f'block{b}');live=make(b)[2].reshape(12,6,4,64)
        def record(code,arm,mode,seed):
            meta=dict(block=b,arm=arm,mode=mode,seed=seed)
            z=summarize(code,live)
            for k,regime in enumerate(('G','R0','R1','R2')):
                h=(code[:,:,k]%4==live[:,:,k]).mean((1,2));c=(code[:,:,k]<4).mean((1,2))
                for t in range(12):
                    curves.append(dict(**meta,regime=regime,step=t,direct=h[t],correct=c[t]))
            return dict(**meta,**z)
        for i,name in enumerate(REFS):controls.append(record(d['refs'][i],name,'reference',0))
        for i,s in enumerate(SEEDS):
            native={}
            for arm in ARMS:
                group={}
                for j,mode in enumerate(modes(arm)):
                    r=record(d[arm][j,i],arm,mode,s);data.append(r);group[mode]=r
                native[arm]=group['own']
                for label,v in contrasts(arm,group).items():
                    ops.append(dict(arm=arm,test=label,block=b,seed=s,diff=v))
            for metric in ('G_end','R_end','R0_end','R12_end','G_early','R_early','early_mean','end_mean'):
                c,m,h,mh=[native[arm][metric] for arm in ARMS]
                effects.append(dict(block=b,seed=s,metric=metric,M_C=m-c,S_C=h-c,MS_M=mh-m,MS_S=mh-h,
                                   memory=(m-c+mh-h)/2,signal=(h-c+mh-m)/2,interaction=mh-h-m+c))
    tests,verdict=decide(pr,ops)
    for name,v in [('profiles',data),('summary',avg(data,['arm','mode'])),('by_seed',avg(data,['arm','mode','seed'])),
                   ('alternatives',controls),('references',avg(controls,['arm','mode'])),('curves',avg(curves,['arm','mode','regime','step'])),
                   ('probe_choices',forced),('probe_seed',pr),('probes',avg(pr,['arm','mode'])),
                   ('effects',effects),('factorial',avg(effects,['metric'])),('operands',ops),('tests',tests)]:
        write(name,v)
    with open('results/decision.json','x') as out:json.dump(verdict,out,indent=2)
    print(json.dumps(verdict,indent=2))
if __name__=='__main__':score()
