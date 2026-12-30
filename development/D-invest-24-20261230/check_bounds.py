"""Recompute both hindsight envelopes from rational objectives and fresh sign tests."""
from risk import *
def main():
    report=rows('bounds');full=[];fixed=[];bad=0;number=0
    for b in BLOCK:
        j=[x[0] for x in truth(b)]
        u=read(f'lock{b}');q=read(f'tape{b}');lookup={v:i for i,v in enumerate(q['idx'])}
        post=[];prior=[]
        for i,s in enumerate(SEEDS):
            for ci,world in enumerate(('41','14')):
                local=[];pre=[]
                for left,right in u['who'][i]:
                    cand=[left,right]
                    signs=[q['a'][i,:,:,lookup[v]]>0 for v in cand]
                    val=[j[v]*(int(world[k]) if j[v]<0 else 1) for k,v in enumerate(cand)]
                    # All achievable outcomes on this pair fit in four exact payoffs.
                    options=[((val[0] if a&1 else 0)+(val[1] if a&2 else 0))/Q(2)-Q(1,200) for a in range(4)]
                    indices=signs[0].astype(int)+2*signs[1][::-1].astype(int)
                    menu=[[options[z] for z in arm] for arm in indices]
                    for col in zip(*menu):
                        v=max(col);local.append(v);bad+=int(v<0);number+=1
                    pre.append(max(sum(arm) for arm in menu)/8)
                row=next(r for r in report if int(r['block'])==b and int(r['seed'])==s and r['world']==world)
                x=sum(local)/len(local);y=sum(pre)/len(pre)
                assert abs(float(x)-float(row['hindsight_even_after_draw']))<1e-14
                assert abs(float(y)-float(row['hindsight_fixed_per_row']))<1e-14
                post.append(x);prior.append(y)
        full.append(sum(post)/len(post));fixed.append(sum(prior)/len(prior))
    x=sum(full)/len(full);y=sum(fixed)/len(fixed)
    print(number,bad,float(x),float(y),sum(a>0 for a in full))
    with open('results/exact-bounds.json','x') as out:
        json.dump(dict(post_draw=[str(a) for a in full],pre_draw=[str(a) for a in fixed],
                       overall_post=str(x),overall_pre=str(y),strictly_negative=bad,total=number),out)
if __name__=='__main__':main()
