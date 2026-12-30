"""After registered analysis. In-sample upper envelopes, not deployable policies."""
from analyze import *
def main():
    report=[];alloc=[]
    for b in BLOCK:
        o=read(f'out{b}');h=read(f'lock{b}')
        j=o['j']
        # Equal, First, Second span the entire feasible menu.
        v=o['net'][:,[4,5,6]]
        for k in range(9):assert (o['net'][:,k]<=v.max(1)).all()
        for si,s in enumerate(SEEDS):
            for ci,world in enumerate(('41','14','11','44')):
                q=v[si,:,ci]
                bad=(j[si]<0).all(-1)&(j[si,:,0]!=j[si,:,1])
                severe=np.sign(j[si,:,1]-j[si,:,0])
                l=h['loss'][si,ci]
                budget=h['budget'][si,0,ci]
                diff=(budget[:,0]-budget[:,1])*severe
                report.append(dict(block=b,seed=s,world=world,net=average(o['net'][si,0,ci]),
                    hindsight_fixed_per_row=average(q.mean(-1).max(0)),hindsight_even_after_draw=average(q.max(0)),
                    all_splits_negative=average(q.max(0)<0),
                    accept_only_profits_with_perfect_truth=average(np.maximum(0,j[si]))-COST,
                    pairs_with_gain=average((j[si]>0).any(-1)),both_loss=int(bad.sum()),
                    ordered=int((((l[:,0]-l[:,1])*severe)>0)[bad].sum()),
                    more=int((diff[bad]>0).sum()),less=int((diff[bad]<0).sum()),same=int((diff[bad]==0).sum())))
                if ci<2:
                    for side,slot in [('high',ci),('low',1-ci)]:
                        for m in ['Net','Price','Risk','Equal','Blind']:
                            mi=MODES.index(m)
                            alloc.append(dict(block=b,seed=s,world=world,policy=m,side=side,
                                allocated=average(h['budget'][si,mi,ci,:,slot]),
                                loss=average(o['lost'][si,mi,ci,:,:,slot])/2,
                                gain=average(o['earned'][si,mi,ci,:,:,slot])/2))
    write('bounds',report);write('exposure',alloc)
    mixed=[r for r in report if r['world'] in ('41','14')]
    same=[r for r in report if r['world'] in ('11','44')]
    for k in list(report[0])[3:9]:print(k,average([r[k] for r in mixed]))
    for k in ('both_loss','ordered','more','less','same'):print(k,sum(r[k] for r in same))
    print('positive upper blocks',sum(average([r['hindsight_even_after_draw'] for r in mixed if r['block']==b])>0 for b in BLOCK))
    for k in ('increased','same','decreased'):print(k,sum(int(r[k]) for r in rows('paired') if r['policy']=='Net'))
    for k in ('mse','base'):print(k,average([float(r[k]) for r in rows('forecast')]))
    print(agg(alloc,['allocated','loss','gain'],['policy','side']))
if __name__=='__main__':main()
