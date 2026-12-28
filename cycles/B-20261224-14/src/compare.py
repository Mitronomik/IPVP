"""Contrasts across paired datasets, plus the test of contaminated late measurements."""
from report import *
def load_table(dir,group):
    temp={}
    with (Path(dir)/'results'/group/'conditions.csv').open() as f:
        for r in csv.DictReader(f):
            temp.setdefault(int(r['seed']),{})[r['case']]={k:float(v) for k,v in r.items() if k not in ('case','seed')}
    return temp
def contrasts(group,out):
    tab={k:load_table(k,group) for k in ['.','contrast','practice','both','control-both','value-both']}
    rows=[]
    for label,signs in [('coordinates',{'contrast':1,'.':-1}),('practice',{'practice':1,'.':-1}),
               ('both',{'both':1,'.':-1}),('both_minus_practice',{'both':1,'practice':-1}),
               ('both_minus_contrast',{'both':1,'contrast':-1}),
               ('interaction',{'both':1,'practice':-1,'contrast':-1,'.':1}),
               ('value_minus_control',{'value-both':1,'control-both':-1})]:
        keys=sorted(tab[next(iter(signs))])
        for series in signs:assert sorted(tab[series])==keys
        for c in CASES+['mixed','detect4','detect6']:
            for stat in (['exact'] if c=='mixed' else ['probe'] if c.startswith('detect') else ['probe','moved','worked','exact','mse','cost','accuracy']):
                def value(k,g):
                    u=tab[k][g]
                    if c=='mixed':return .5*(u['mixA'][stat]+u['mixB'][stat])
                    if c.startswith('detect'):return u['bad'+c[-1]][stat]-u['ok'+c[-1]][stat]
                    return u[c][stat]
                vals=[sum(s*value(k,g) for k,s in signs.items()) for g in keys]
                rows.append(dict(contrast=label,case=c,metric=stat,**interval(vals)))
    export(out/'contrasts.csv',rows)
def compare(group,out):
    raw=[];effect=[]
    for name in ['control-both','value-both']:
        for g in load_table(name,group):
            d,_=read(Path(name)/'artifacts'/f'test_{g}.zip')
            other=read(Path('control-both/artifacts')/f'test_{g}.zip')[0] if name=='value-both' else None
            if other:
                for c in CASES:
                    for k in ['visible_stats','forced','hist_XZT','y','base','forced_mse','old_mse','short_mse']:
                        assert np.array_equal(d[c+'/'+k],other[c+'/'+k])
                unpriced=[]
                for c in CASES:
                    def v(key):return d[c+'/'+key]
                    unpriced.append(dict(seed=g,case=c,probe=v('unpriced_run').mean(),worked=v('unpriced_worked').mean(),
                                 mse=v('unpriced_mse').mean(),exact=(v('unpriced_q')==v('ideal')).all(1).mean(),
                                 old_mse=v('old_mse').mean(),short_mse=v('short_mse').mean(),random_mse=v('unpriced_random_mse').mean()))
                un=criteria(unpriced)
                assert un['joint']==int(d['unpriced_joint'])
                effect.append(dict(**un,**{r['case']:r['probe'] for r in unpriced}))
            for j in ('4','6'):
                bad='bad'+j+'/';ok='ok'+j+'/'
                t=d[bad+'run'].astype(bool);u=d[ok+'run'].astype(bool)
                assert np.array_equal(d[ok+'hist_XZT'][:,:,:2],d[bad+'hist_XZT'][:,:,:2])
                # Contaminating T by the shared perturbation reproduces the entire good-world input.
                # Score this decision on the original bad-world targets.
                y=d[bad+'y'];base=d[bad+'base'];misled=d[ok+'pred']
                assert np.array_equal(base,d[ok+'base'])
                assert np.array_equal(d[ok+'no_q'],d[bad+'no_q'])
                q=d[ok+'q']
                err=loss(y,misled);prior=loss(y,base)
                worked=((q!=0).sum(1)>=3)&(err<=.5*prior)&(err<=.8*d[bad+'short_mse'])
                for sl in (slice(64),slice(64,None)):worked&=loss(y[:,sl],misled[:,sl])<loss(y[:,sl],base[:,sl])
                raw.append(dict(model=name,seed=g,case='bad'+j,bad_only=(t&~u).mean(),ok_only=(~t&u).mean(),
                        both=(t&u).mean(),neither=(~t&~u).mean(),corrupt_mse=err.mean(),corrupt_worked=worked.mean(),
                        healthy_t_mse=d[bad+'mse'].mean(),missing_t_mse=d[bad+'no_mse'].mean(),
                        same_sign_error=((base>=0)!=(y>=0)).mean(),corrupt_sign_error=((misled>=0)!=(y>=0)).mean()))
    export(out/'late-measurement.csv',raw)
    export(out/'unpriced.csv',effect)
    summary=[]
    for n in ('control-both','value-both'):
        for c in ['bad4','bad6']:
            for k in list(raw[0])[3:]:
                summary.append(dict(model=n,case=c,metric=k,**interval([x[k] for x in raw if x['model']==n and x['case']==c])))
    export(out/'late-summary.csv',summary)
    print(group,'unpriced joint',sum(x['joint'] for x in effect),'of',len(effect))
    for j in summary:
        if j['model']=='value-both' and j['metric'] in ('bad_only','corrupt_worked','corrupt_mse','healthy_t_mse','missing_t_mse'):
            print(j['case'],j['metric'],round(j['mean'],6))
if __name__=='__main__':
    for g in ('pilot','main'):
        out=(Path(sys.argv[1]) if len(sys.argv)>1 else Path('results/comparison'))/g
        out.mkdir(parents=True,exist_ok=True)
        if 'contrasts' not in sys.argv:compare(g,out)
        if 'late' not in sys.argv:contrasts(g,out)
