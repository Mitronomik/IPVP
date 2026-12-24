"""Between-object transfer. Each training seed contributes one mean over a matched pair."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from score import table,average,get,ci,acc,wilson,confidence
from paired import *
def compute(dest=Path('results')):
    by=[];pooled=[];tests=[];cost=[]
    for i in range(16):
        seed=8200000+101*i
        with zipfile.ZipFile(f'artifacts/paired_{seed}.zip') as z:
            meta=json.loads(z.read('metadata.json'))
            cost.append(dict(index=i,seed=seed,seconds=meta['seconds'],status=meta['status']))
            q=get(z,'env/available')^1
            old=1-q%2
            stored={};ok_pairs=[]
            for s,tag in enumerate(MEMBERS):
                part=1+s;other=2-s
                for c in CASES:
                    p=np.take_along_axis(get(z,f'{tag}/{c}/pred'),q[None],axis=2).astype(float)
                    initial=(p[0]>.5);end=p[-1]
                    true=response(law_of(s,c),q)
                    swapped=response(law_of(1-s,c),q)
                    assert np.array_equal(true,old^np.array([c in ('novel','familiar','fixed_new'),
                        s==0 and c in ('novel','familiar','fixed_new'),s==1 and c in ('novel','familiar','fixed_new'),
                        c=='familiar'],dtype='uint8'))
                    act=get(z,f'{tag}/{c}/actions')
                    hit=acc(end,true);hit_swap=acc(end,swapped)
                    paired=(hit[:,1:3]==1).all(1);wrong_pair=(hit_swap[:,1:3]==1).all(1)
                    row=dict(index=i,member=tag,case=c,
                        pre=acc(p[0],old)[:,1:3].mean(),a=hit[:,0].mean(),d=hit[:,3].mean(),
                        partner=hit[:,part].mean(),other=hit[:,other].mean(),joint=paired.mean(),
                        wrong_joint=wrong_pair.mean(),inverted_partner=hit_swap[:,part].mean(),
                        both_wrong=(hit[:,1:3]==0).all(1).mean(),
                        new_partner_conf=confidence(end[:,part],1-old[:,part]).mean(),
                        new_other_conf=confidence(end[:,other],1-old[:,other]).mean(),
                        first_A=(act[0]==1).mean(),checks=(act!=0).sum(0).mean(),
                        reads_A=(act==1).sum(0).mean())
                    stored[tag,c]=row
                    by.append(row)
                n=stored[tag,'novel'];f=stored[tag,'fault']
                ok_pairs.append(n['pre']>=.90 and n['joint']>=.80 and n['partner']>=.90 and f['joint']>=.90)
            for c in CASES:
                sub=[stored[tag,c] for tag in MEMBERS]
                pooled.append(dict(index=i,case=c,**{k:np.mean([s[k] for s in sub]) for k in sub[0] if k not in ('index','member','case')}))
            tests.append(dict(index=i,AB=int(ok_pairs[0]),AC=int(ok_pairs[1]),pair=int(all(ok_pairs))))
    contrasts=[]
    for c in CASES:
        rows=[r for r in pooled if r['case']==c]
        if c in ('novel','familiar','fixed_new'):
            for key,vals in [('correct_pair_minus_swapped',[r['joint']-r['wrong_joint'] for r in rows]),
                    ('partner_minus_other_switch',[r['new_partner_conf']-r['new_other_conf'] for r in rows])]:
                contrasts.append(dict(case=c,contrast=key,**ci(vals)))
    for fn,data in [('individual',by),('pairs',pooled),('means',average(pooled,['case'])),('by-member',average(by,['member','case'])),
              ('criteria',tests),('contrasts',contrasts),('runs',cost)]:table(dest,fn,data)
    result={k:wilson(sum(x[k] for x in tests)) for k in ['AB','AC','pair']}
    result['pass']=result['pair']['count']>=12
    (dest/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':compute()
