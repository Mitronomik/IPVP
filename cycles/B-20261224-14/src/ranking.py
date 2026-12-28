"""Post hoc discrimination, never used to change a rule, threshold, or policy."""
from report import *
from scipy.stats import rankdata
def auc(yes,no):
    n=len(yes)
    return (rankdata(np.r_[yes,no])[:n].sum()-n*(n+1)/2)/(n*len(no))
def run(group,dest):
    rows=[]
    for name in ['.', 'control-both','value-both']:
        seeds=[int(r['seed']) for r in csv.DictReader(open(Path(name)/'results'/group/'criteria.csv'))]
        for g in seeds:
            d,_=read(Path(name)/'artifacts'/f'test_{g}.zip')
            for k in ('4','6'):
                def scores(label):
                    p=label+k+'/'
                    x,z,t=d[p+'hist_XZT'].transpose(2,0,1)
                    a=d[p+'gate'].astype(float)
                    return {'network':a[:,1]-a[:,0],'proxy_disagreement':(((x+z)/2-t)**2).mean(1),
                            't_energy':-(t*t).mean(1),'two_readings_only':((x-z)**2).mean(1)}
                f=scores('bad');b=scores('ok')
                for rule in f:
                    yes=f[rule];no=b[rule]
                    rows.append(dict(model=name,seed=g,case='bad'+k,score=rule,auc=auc(yes,no),
                                 pair_win=(yes>no).mean(),pair_tie=(yes==no).mean(),
                                 bad_mean=yes.mean(),ok_mean=no.mean()))
                    if rule=='two_readings_only':
                        assert np.array_equal(yes,no) and rows[-1]['auc']==.5
    folder=dest/group;folder.mkdir(parents=True,exist_ok=True)
    export(folder/'ranking.csv',rows)
    summary=[]
    for key in sorted({(x['model'],x['case'],x['score']) for x in rows}):
        rr=[v for v in rows if (v['model'],v['case'],v['score'])==key]
        for k in ['auc','pair_win','pair_tie','bad_mean','ok_mean']:
            summary.append(dict(model=key[0],case=key[1],score=key[2],metric=k,**interval([x[k] for x in rr])))
            if group=='main' and k=='auc':print(*key,round(summary[-1]['mean'],6))
    export(folder/'ranking-summary.csv',summary)
if __name__=='__main__':
    for group in ('pilot','main'):run(group,Path(sys.argv[1]) if len(sys.argv)>1 else Path('results/comparison'))
