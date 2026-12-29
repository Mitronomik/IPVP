"""Scoring only, after both gates have closed."""
import json,gzip,csv
from fractions import Fraction as Q
from world import *
from values17 import objective,ratio
POL=('N','leader','immediate','runner','random','shuffle','always','repeat','classic')
COMPARE=('recognize_runner','recognize_random','net_leader','net_immediate','net_runner','net_shuffle','gross_repeat')
PRICE=Q(1,200)
def summarize(pl,d,b,t,s,j,values,observed):
    lead=int(pl['lead'][j,t]);c=int(pl['chall'][j,t]);r=int(pl['runner'][j,t]);random=int(pl['random'][j,t])
    eligible=pl['strict'][j,t]
    available=int(eligible.any())
    ask=int(pl['ask'][j,t]);im=int(d['immediate'][j,t]);a=int(d['N'][j,t]);dup=int(d['repeat'][j,t])
    assert lead==observed.argmax() and im==pl['immediate'][j,t]
    assert not ask or (available and eligible[c] and pl['slot'][j,t]==c)
    assert a in (lead,c) and (ask or a==im)
    def viable(i):return int(eligible[i] and values[i]>max(0,values[lead]))
    def quality(policy):
        return values[int(d[policy][j,t])]
    expense=dict(N=ask,leader=0,immediate=0,runner=ask,random=ask,repeat=ask,classic=available,always=available,
                 shuffle=int(pl['shuffled'][j,t]))
    net={k:quality(k)-expense[k]*PRICE for k in POL}
    improved=values[a]>values[im]
    hurt=values[a]<values[im]
    nsave=int(ask and im==lead and a==c and viable(c) and dup==lead)
    rec=dict(block=b,panel=t,seed=s,leader_id=lead,challenger_id=c,runner_candidate_id=r,random_candidate_id=random,
        initial_leader=observed[lead],initial_challenger=observed[c],predict_leader=pl['pred'][j,t,lead],
        predict_challenger=pl['pred'][j,t,c],predicted_gain=pl['gain'][j,t],candidate_J=float(values[c]),
        leader_J=float(values[lead]),post_leader=d['post'][j,t,0],post_challenger=d['post'][j,t,1],
        available=available,opportunity=int(any(viable(i) for i in range(len(values)))),
        recognize=viable(c),nearest_good=viable(r),random_good=viable(random),
        asked=ask,kept_good=ask*viable(c),switch=int(a!=im),help=int(improved),harm=int(hurt),
        rescued=nsave,wrong_reversal=int(ask and im==lead and a==c and hurt),
        blocked_bad=int(ask and im==c and a==lead and improved),
        retained_gain=int(a==c and viable(c)),rank_challenger=1+int(sum(observed>observed[c])))
    for k in POL:
        rec.update({k+'_id':int(d[k][j,t]),k+'_pay':float(quality(k)),k+'_net':float(net[k]),k+'_budget':expense[k]})
    dif=[viable(c)-viable(r),viable(c)-viable(random),
         *[net['N']-net[k] for k in ('leader','immediate','runner','shuffle')],quality('N')-quality('repeat')]
    return rec,dif
def dumpgz(name,rr):
    with gzip.open('results/'+name+'.csv.gz','xt') as f:
        writer=csv.DictWriter(f,fieldnames=rr[0]);writer.writeheader();writer.writerows(rr)
def aggregate(rr):
    out=[]
    for s in [*SEEDS,'all']:
        cases=[v for v in rr if s=='all' or v['seed']==s]
        for k in POL:
            out.append(dict(seed=s,policy=k,n=len(cases),duels=sum(v[k+'_budget'] for v in cases),
                gross=np.mean([v[k+'_pay'] for v in cases]),net=np.mean([v[k+'_net'] for v in cases]),
                above_leader=sum(v[k+'_pay']>v['leader_J'] for v in cases),
                below_leader=sum(v[k+'_pay']<v['leader_J'] for v in cases)))
    return out
def funnel(rr):
    result=[]
    for s in [*SEEDS,'all']:
        cases=[v for v in rr if s=='all' or v['seed']==s]
        rec=dict(seed=s,n=len(cases))
        for k in ['available','opportunity','recognize','nearest_good','random_good','asked','kept_good','switch',
                'help','harm','rescued','wrong_reversal','blocked_bad','retained_gain']:
            rec[k]=sum(v[k] for v in cases)
            rec[k+'_panels']=len({(v['block'],v['panel']) for v in cases if v[k]})
        result.append(rec)
    return result
def main():
    rr=[];blocks=[];differences=[];panels=[]
    for b in TEST:
        init=read('screen'+str(b));pl=read('plan'+str(b));d=read('duel'+str(b))
        observed=rawtotal(gather(init['k'],init['bits']))
        obj=[[objective(g) for g in panel] for panel in init['gaps']]
        with gzip.open(f'raw/values{b}.json.gz','xt') as f:
            json.dump([[[ratio(v) for v in item] for item in row] for row in obj],f)
        for t,row in enumerate(obj):
            for i,(j,o,z) in enumerate(row):
                panels.append(dict(block=b,panel=t,position=i,genes=' '.join(map(str,init['genes'][t,i])),
                                screen=observed[t,i]/400,J=float(j),O=float(o),Z=float(z)))
        terms=[]
        for si,s in enumerate(SEEDS):
            assert pl['ask'][si].sum()==pl['shuffled'][si].sum()
            for t,row in enumerate(obj):
                v,e=summarize(pl,d,b,t,s,si,[j[0] for j in row],observed[t])
                rr.append(v);terms.append(e)
        diff=[sum(col,Q(0))/len(terms) for col in zip(*terms)]
        differences.append(diff)
        blocks.append(dict(block=b,**dict(zip(COMPARE,map(float,diff)))))
        print('Finished',b,flush=True)
    tests=[]
    for k,col in zip(COMPARE,zip(*differences)):
        wins=sum(d>0 for d in col);tie=sum(d==0 for d in col);mean=sum(col)/12
        tests.append(dict(contrast=k,win=wins,tie=tie,loss=12-wins-tie,mean=float(mean),met=wins>=10 and mean>0))
    write('criteria',tests);write('blocks',blocks);write('decisions',rr)
    write('panels',panels);write('policies',aggregate(rr));write('funnel',funnel(rr))
    print('Joint',all(t['met'] for t in tests[:6]) and any(r['rescued'] for r in rr))
if __name__=='__main__':main()
