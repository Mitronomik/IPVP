"""Mechanism transfer after the primary readout, keeping all 53 fixed contexts."""
from extend import *
from evaluate import analyze_net,seq,oracle,strict,string,write,decisions,reward
from scipy.stats import t
def extra():
    out=[];examples=[];runs=[]
    files=[*Path('artifacts').glob('*.zip'),*Path('secondary/artifacts').glob('*.zip')]
    c=seq(6);c=c[:,strict(c)];ideal=oracle(c,2)
    assert c.shape==(6,53)
    for f in sorted(files):
        with zipfile.ZipFile(f) as z:
            m=json.loads(z.read('metadata.json'));stage=m['stage']
            logs=arr(z,'log')
            probe=((logs>>6)&3)==2
            lengths=arr(z,'lengths')
            runs.append(dict(file=str(f),**m,actual_purchases=probe.sum(),total_pulses=probe.sum(1)@lengths,
                 actual_cost=probe.sum()*.04,elapsed_episodes=probe.size))
            splits=range(1,6) if 'longer' in stage else [3]
            block=np.array([(np.concatenate([oracle(c[:j],2),oracle(c[j:],2)])==ideal).all(0) for j in splits])
            for role in ['agent','observer']:
                for step in (['final'] if stage=='initial' else ['120','400','1200','final']):
                    key=dict(stage=stage,base=m['base'],role=role,step=m['steps'] if step=='final' else int(step),final=int(step=='final'))
                    net=load(z,step,role,Agent(1))
                    a=net.pulses(c)[0]
                    good=(a==ideal).all(0)
                    prefix=np.cumprod(a==ideal,axis=0).mean(1)
                    x=dict(quality=good.mean(),best_chunk=block.mean(1).max(),any_chunk=block.any(0).mean(),
                         beyond_two=(good&~block.any(0)).mean(),beats_best=good.mean()-block.mean(1).max())
                    for j,v in enumerate(prefix):
                        x['survive'+str(j+1)]=v
                        x['first_error'+str(j+1)]=(prefix[j-1] if j else 1)-v
                    x['short']=np.mean([(net.pulses(seq(j))[0]==oracle(seq(j),2)).all(0).mean() for j in [1,2,3]])
                    data=decisions(net)
                    for policy in ['gate','never','always']:
                        res=np.mean([reward(data[s],mode,good.mean(),policy) for s in ['0011','1100'] for mode in [0,1]],axis=0)
                        x['joint_'+policy]=res[0]
                        if policy=='gate':x.update(probe=res[1],inferred=res[2])
                    x['gain']=x['joint_gate']-x['joint_never']
                    out.append({**key,**x})
                    if step=='final':
                        for j in range(53):
                            examples.append(dict(**key,cue=string(c[:,j]),emitted=string(a[:,j]),needed=string(ideal[:,j]),
                                valid=int(good[j]),possible_in_two=int(block[:,j].any())))
    write('extra-runs',runs);write('extra-models',out);write('extra-programs',examples)
    traj=[]
    for stage,role,step in dict.fromkeys((r['stage'],r['role'],r['step']) for r in out):
        rows=[r for r in out if (r['stage'],r['role'],r['step'])==(stage,role,step)]
        assert len(rows)==10
        traj.append(dict(stage=stage,role=role,step=step,**{k:np.mean([r[k] for r in rows]) for k in x}))
    write('extra-trajectory',traj)
    diffs=[]
    def final(stage,k):return np.array([r[k] for r in out if r['stage']==stage and r['role']=='agent' and r['final']])
    for u,v in [('greedy','changed'),('longer','changed'),('longer_greedy','greedy'),('longer_greedy','longer')]:
        for k in ['quality','probe','gain','short']:
            delta=final(u,k)-final(v,k)
            rad=t.ppf(.975,9)*delta.std(ddof=1)/np.sqrt(10)
            count=int((delta*np.sign(delta.mean())>1e-10).sum())
            diffs.append(dict(pair=u+' minus '+v,metric=k,difference=delta.mean(),lo=delta.mean()-rad,hi=delta.mean()+rad,
                           same_sign=count,threshold=int(abs(delta.mean())>=.10 and count>=8)))
    write('extra-contrasts',diffs)
    print('stages',len(out),'examples',len(examples))
    for r in traj:
        if r['role']=='agent' and r['step']>=2100:
            print(r['stage'],' '.join('%s=%.4f'%(k,r[k]) for k in ['quality','best_chunk','beyond_two','short','probe','gain','survive1','survive2','survive3','survive4','survive5']))
if __name__=='__main__':extra()
