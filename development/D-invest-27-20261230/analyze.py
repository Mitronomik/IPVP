from play import *
import json
def avg(v):return float(np.mean(v))
def group(data,keys):
    out={}
    for d in data:
        k=tuple(d[j] for j in keys)
        out.setdefault(k,[]).append(d)
    return [dict(zip(keys,k),**{j:avg([x[j] for x in v]) for j in v[0] if j not in keys and j not in ('block','seed','contract','side','rep','T','method','round')}) for k,v in out.items()]
def analyze():
    profiles=[];stages=[]
    for b in BLOCK:
        d=read(f'play{b}')
        for i,s in enumerate(SEEDS):
            pri,coin,y,ref=bundle(b,i)
            for T in (2,4):
                for name in METHODS:
                    get=lambda k:d[f'{s}_{T}_{name}_{k}']
                    pick=get('pick');rewards=get('reward')
                    assert (pick.sum(2)==8).all() and np.array_equal(np.isfinite(rewards),pick)
                    assert np.array_equal(y[:,:T][pick],rewards[pick])
                    for j in range(len(pri)):
                        tag=dict(block=b,seed=s,contract=['41','14'][j//6],side=j%6//3,rep=j%3,T=T,method=name)
                        h=pick[j];u=ref[j];net=rewards[j]
                        seen=h.any(0);declined=~h[0];neg=declined&(pri[j]<=0);win=declined&(u>0)
                        first=declined&h[1];back=declined&seen
                        stats=dict(net=avg(net[h]),last=avg(net[-1,h[-1]]),net_ref=avg(u[np.nonzero(h)[1]]),
                            early=int(first.sum()),early_neg=int((first&neg).sum()),neg=int(neg.sum()),
                            revisited=int(back.sum()),revisited_neg=int((back&neg).sum()),
                            opportunities=int(win.sum()),found=int((win&seen).sum()),
                            strict_opportunities=int((neg&win).sum()),strict_found=int((neg&win&seen).sum()),
                            last_found=int((win&h[-1]).sum()),return_again=int((declined&(h.sum(0)>=2)).sum()),
                            captured=int((declined&(h.sum(0)>=2)&win).sum()))
                        if name in ('Native','Init'):
                            stats['fake']=int((get('fake')[j]&declined).sum())
                            stats['margin']=avg((get('rank')[j,1]-get('fakez')[j])[declined])
                        else:stats.update(fake=np.nan,margin=np.nan)
                        profiles.append(dict(**tag,**stats))
                        for t in range(T):
                            fresh=h[t]&~h[:t].any(0)
                            stages.append(dict(**tag,round=t+1,net=avg(net[t,h[t]]),new=int(fresh.sum()),
                                         fresh_neg=int((fresh&neg).sum()),repeat_win=int((h[t]&~fresh&win).sum())))
    def emit(n,data):
        write(n,[{k:('' if isinstance(v,float) and np.isnan(v) else v) for k,v in r.items()} for r in data])
    emit('episodes',profiles);emit('stages',stages)
    for n,key in [('profile',['block','seed','contract']),('seeds',['seed']),('blocks',['block']),('summary',[])]:
        out=group(profiles,key+['T','method'])
        emit(n,out)
        if n=='blocks':table={(d['block'],d['T'],d['method']):d for d in out}
    emit('rounds',group(stages,['T','method','round']))
    tests=[];deltas=[]
    def test(name,fun):
        diff=[]
        for b in BLOCK:
            a=fun(lambda m='Native',T=4:table[b,T,m])
            diff.append(a)
            deltas.append(dict(test=name,block=b,difference=a))
        w=sum(q>0 for q in diff)
        tests.append(dict(test=name,delta=avg(diff),wins=w,ties=diff.count(0),met=int(w>=10 and avg(diff)>0)))
    test('Horizon',lambda row:row()['early']-row(T=2)['early'])
    test('History',lambda row:row()['early']-row()['fake'])
    for name in METHODS[1:]:test('Net_vs_'+name,lambda row:row()['net']-row(name)['net'])
    met={d['test']:bool(d['met']) for d in tests}
    detect=met['History'] and met['Horizon']
    benefit=all(met['Net_vs_'+m] for m in ['Init','Closed','Greedy','Random','Border','ShortClock','Shuffle'])
    targeting=met['Net_vs_YokeRandom'] and met['Net_vs_YokeBorder']
    emit('tests',tests);emit('deltas',deltas)
    decision=dict(detect=detect,benefit=benefit,joint=detect and benefit,yoke=targeting,
                  joint_with_targeting=detect and benefit and targeting)
    with open('results/decision.json','x') as f:json.dump(decision,f,indent=2)
    print(decision)
if __name__=='__main__':analyze()
