from model import *
def run():
    verdict=[]
    for s in SEEDS:
        def table(name):
            return [{k:float(v) if k!='contrast' else v for k,v in a.items()}
                    for a in rows(name) if int(a['seed'])==s]
        b=table('native')
        f={(a['h'],a['c']):a for a in table('fixed') if a['world']==0}
        pair=table('pairs')
        e=table('early')[0]
        checks=[]
        for r in (0,1):
            z=read(f'B{s}_{r}')
            checks.append((z['checked']==np.isfinite(z['pause']).sum()) and
                          np.array_equal(z['own_switch_day'],z['own_constant_day']) and
                          not z['frozen_switch_take'].any() and np.all(z['baseline'][z['eligible']]<=0))
        v=dict(seed=s,noise=b[0]['share']>=.6,useful=b[1]['share']<=.25,integrity=all(checks),
               initial_refusal=all(f[h,.10]['stop']>=.7*512 for h in H),
               static=f[0,.1]['return_rate']<=.10,changing=f[.02,.1]['return_rate']>=.75,
               hazard=pair[0]['both']>=256 and pair[0]['earlier']>=.7,
               cost=pair[1]['both']>=256 and pair[1]['earlier']>=.7,
               expensive=f[.02,.24]['return_rate']<=.1,
               early_sign=e['negative0']<=0 and e['positive0']>0 and 1<=e['return_day']<=64,
               early_day=e['at_return_diff']>=.05,early_swap=e['n']>=256 and e['mean_change']>=.05)
        for key,fields in [('revision','noise useful integrity'),('selectivity','initial_refusal static changing hazard cost expensive'),('history','early_sign early_day early_swap')]:
            v[key]=all(v[f] for f in fields.split())
        verdict.append(v)
    write('verdict',verdict)
if __name__=='__main__':run()
