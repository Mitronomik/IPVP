"""Descriptive saved-only data reduction, no changes to decision rules."""
from core import *
check()
table=[];times=[];loss=[];roll=[];rare=[]
for a in ARMS:
    group=[]
    for s in SEEDS:
        z=read(f'state{a}{s}');r=read(f'paths{a}{s}')
        m=z['eligible'];n=int(m.sum())
        G=r['tree'][r['index']][:,:,m]
        advantage=(2*z['B'][m]-1)*G
        op=advantage>0
        plus=op[:,[2**(j+1)-2 for j in range(1,6)]].any(1)
        item=dict(arm=a,seed=s,n=n)
        for k in ['hidden','null','input','logit','inert']:
            item[k]=int(((z[k+'7'][:,m]>=0)==(z['label'][:,m]>0)).sum())
        item['flipAB']=int((op[0]!=op[1]).any(0).sum())
        item['flipAN']=int((op[0]!=op[2]).any(0).sum())
        item['nullAB']=int((op[0]!=op[3]).any(0).sum())
        item['nullBA']=int((op[1]!=op[4]).any(0).sum())
        item['plusA'],item['plusB'],item['plusN']=map(int,plus[:3].sum(1))
        item['selective']=int((plus[0]&~plus[1]&~plus[2]).sum())
        item['mirror']=int((plus[1]&~plus[0]&~plus[2]).sum())
        for ci in np.where(plus[0]&~plus[1]&~plus[2])[0]:
            ii=np.flatnonzero(m)[ci]
            rare.append(dict(arm=a,seed=s,index=ii,order=''.join(map(str,z['orders'][:,ii])),
               ptr=''.join(map(str,z['p'][:,ii])),
               **{'path'+name:''.join('BA'[int(o)] for o in op[u,[0,2,6,14,30,62],ci]) for u,name in enumerate('ABN')}))
        group.append(item)
        for j in range(6):
            score=advantage[:,2**(j+1)-2]
            pa=1/(1+np.exp(-score))
            times.append(dict(arm=a,seed=s,step=j+7,n=n,mean_A=pa[0].mean(),mean_B=pa[1].mean(),mean_N=pa[2].mean(),
                            mean_abs_gap_diff=abs(score[0]-score[1]).mean(),A_gt_B=(score[0]>score[1]).mean()))
        if a=='Rel':
            x=read('exact'+str(s));o=x['op'];w=x['win']
            count=miss=0
            for i in range(2048):
                ah=bh=1
                for j in range(1,9):
                    val=19 if o[j-1,i]!=o[0,i] else 11
                    ah*=val if w[j-1,i] else 20-val
                    bh*=30-val if w[j-1,i] else val-10
                    if ah>=9*bh and o[j-1,i]!=o[0,i] and w[j-1,i] and o[j,i]==o[0,i]:
                        count+=1
                        first_a=next((k+1 for k in range(3) if o[j+1+k,i]!=o[0,i]),0)
                        first_loss=next((k+1 for k in range(3) if not w[j+k,i]),0)
                        miss+=int(first_a!=first_loss)
                        break
            loss.append(dict(seed=s,eligible_words=count,first_loss_rule_mismatches=miss))
    table.extend(group)
    table.append(dict(arm=a,seed='pooled',**{k:sum(r[k] for r in group) for k in list(group[0])[2:]}))
    table.append(dict(arm=a,seed='mean_rate',n='',**{k:np.mean([r[k]/r['n']/(2 if k in ['hidden','null','input','logit','inert'] else 1) for r in group]) for k in list(group[0])[3:]}))
    for world in ('A','B','noise'):
        rr=[r for r in rows('curves') if r['arm']==a and r['world']==world]
        roll.append(dict(arm=a,world=world,address=np.mean([float(r['address']) for r in rr]),
         success=np.mean([float(r['success']) for r in rr]),**{k:np.mean([float(r[k]) for r in rows('natural') if r['arm']==a and r['world']==world and r['seed']!='all']) for k in ['rate','after_loss','unconditional']}))
write('returned',table);write('success_path',times);write('rel_loss_rule',loss);write('rollup',roll)
if rare:write('selective_cases',rare)
