"""Descriptive recovery diagnostics. All checkpoint scores use a common informative world."""
import json
from restore import *
from evaluate import restore as model,simulate,L,write
from learn import unpack
from scipy.special import softmax
from scipy.stats import t,binomtest
def prob(net):
    # At zero free information, every no-test prefix consists only of waits.
    h=None;pr=1.;none=np.zeros(1,int)
    for j in range(8):
        h,v,_=net.advance(h,none,none,np.array([LOW]))
        pr*=float(softmax(v.astype(float),axis=1)[0,0])
    return 1-pr

def inspect_tape(tape):
    a,y,g,s,d,w=unpack(tape.ravel())
    tested=(a>0).any(0)
    signal=y.any(0)
    first=lambda event:int(np.flatnonzero(event)[0]+1) if event.any() else ''
    return dict(episodes=len(w),probed_episodes=int(tested.sum()),probes=int((a>0).sum()),
                empty_probes=int(((a>0)&(y==0)).sum()),answered_episodes=int(signal.sum()),
                realized_net=float(w.mean()-LOW*(a>0).sum(0).mean()),
                first_test=first(tested),first_reply=first(signal))
def analyze():
    snapshots=[];logs=[];cases=[];starts=[]
    for f in sorted((root/'secondary'/'artifacts').glob('*.zip')):
        with zipfile.ZipFile(f) as z:
            meta=json.loads(z.read('metadata.json'))
            i=meta['index'];seed=meta['seed']
            line=dict(index=i,seed=seed,seconds=meta['seconds'])
            def add(net,stage,step):
                r=simulate(net,L);p=prob(net)
                snapshots.append(dict(index=i,stage=stage,step=step,stochastic_probe=p,**r))
                return r,p
            with zipfile.ZipFile(root/'artifacts'/f'search_{seed}.zip') as src:
                for q in [0,100,400,900,1800]:
                    net=model(src,'active',q)
                    starts.append(dict(index=i,step=q,stochastic_probe=prob(net),**simulate(net,L)))
                r,p=add(net,'start',1800)
                line['start']=r['path'];line['start_n']=r['silent_count'];line['start_value']=r['utility']
            for stage,checkpoints in SHOTS.items():
                tape=array(z,stage+'/log')
                metrics=inspect_tape(tape)
                logs.append(dict(index=i,stage=stage,**metrics))
                for q in checkpoints:
                    net=model(z,stage,q)
                    r,p=add(net,stage,q)
                line[stage]=r['path'];line[stage+'_n']=r['silent_count'];line[stage+'_value']=r['utility']
                line[stage+'_stochastic']=p
                line[stage+'_real_probes']=metrics['probes']
                if stage=='back':
                    line['first_test']=metrics['first_test'];line['first_reply']=metrics['first_reply']
            line['eligible']=int(line['start_n']>=4 and line['outage_n']==0)
            for k in ['back','off']:
                line[k+'_resumed']=int(line[k+'_n']>=4 and line[k+'_value']>.5)
            line['gain']=line['back_value']-line['off_value']
            cases.append(line)
    assert len(cases)==12
    write('recovery',cases);write('recovery-events',logs);write('recovery-scores',snapshots)
    write('acquisition',starts)
    means=[]
    for stage,q in dict.fromkeys((r['stage'],r['step']) for r in snapshots):
        rs=[r for r in snapshots if r['stage']==stage and r['step']==q]
        means.append(dict(stage=stage,step=q,**{k:np.mean([r[k] for r in rs]) for k in ('stochastic_probe','silent_count','persisted','accuracy','mean_tests','utility')}))
    write('recovery-averages',means)
    diff=np.array([r['gain'] for r in cases])
    pos=int((diff>1e-10).sum());neg=int((diff< -1e-10).sum())
    rad=t.ppf(.975,11)*diff.std(ddof=1)/(12**.5)
    results=dict(gain=diff.mean(),lo=diff.mean()-rad,hi=diff.mean()+rad,positive=pos,negative=neg,
        sign_p=binomtest(pos,pos+neg).pvalue if pos+neg else None,threshold=bool(diff.mean()>.05 and pos>=9),
        eligible=sum(x['eligible'] for x in cases),back=sum(x['eligible']*x['back_resumed'] for x in cases),
        off=sum(x['eligible']*x['off_resumed'] for x in cases))
    Path('results/recovery.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)
if __name__=='__main__':analyze()
