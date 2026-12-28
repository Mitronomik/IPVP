"""Audit decision logic, paired design, outcome logs and thresholds without any project imports."""
from pathlib import Path
import numpy as np
import csv,io,json,zipfile
root=Path(__file__).resolve().parents[1]
with (root/'results/systems.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(set(r['seed'] for r in rows))==24


def load(file):
    with zipfile.ZipFile(file) as z:
        meta=json.loads(z.read('metadata.json'))
        data={s[:-4]:np.load(io.BytesIO(z.read(s)),allow_pickle=False)
              for s in z.namelist() if s.endswith('.npy')}
    return meta,data


def check(r):
    m,data=load(root/'artifacts'/('world_'+r['seed']+'.zip'))
    assert m['seed']==int(r['seed']) and m['parent']==int(r['parent'])
    def subset(prefix):
        return {k[len(prefix)+1:]:v for k,v in data.items() if k.startswith(prefix+'_')}
    def gate(name,x):
        p=subset(name)
        h=np.tanh(np.dot((x-p['mean'])/p['sd'],p['w'])+p['b'])
        return 1/(1+np.exp(-h.dot(p['v'])-p['c'][0]))
    def test(k,v):
        assert abs(float(r[k])-v)<1.e-9,(m['seed'],k,v,r[k])
    d=subset('exam')
    for split,n in [('practice',30),('exam',12)]:
        src=subset(split)
        assert sorted((src['mode']*n+src['rep']).tolist())==list(range(n*5))
        assert np.all(src['side'].sum(1)==256)
        available=src['initial_bit'].mean(1)
        np.testing.assert_array_equal(src['notice'][:,0],available)
        avg=np.column_stack([(src['trial_bit']*(src['side']==k)).sum(1)/256 for k in [0,1]])
        np.testing.assert_array_equal(src['compare'],avg)
        assert np.array_equal((src['loss']+.001*np.arange(5)).argmin(1),src['width'])
        if split=='practice':
            assert np.all(src['pay_side'].sum(1)==512)
            pay=np.column_stack([(src['pay_bit']*(src['pay_side']==k)).sum(1)/512 for k in [0,1]])
            np.testing.assert_array_equal(pay,src['payout'])
    mn='SDRXT'
    ix={k:np.flatnonzero(d['mode']==mn.index(k)) for k in mn}
    for k,i in ix.items(): ix[k]=i[np.argsort(d['rep'][i])]
    for k in ['notice','request','initial_action','initial_bit','fit_action','fit_bit','width','gain','linear','orient','side']:
        np.testing.assert_array_equal(d[k][ix['R']],d[k][ix['T']])
    req=gate('request',d['notice'])
    sel=gate('select',d['compare'])
    inv=gate('select',d['compare'][:,::-1])
    for k,p in [('request',req),('select',sel),('swapped',inv)]:
        np.testing.assert_allclose(d[k],p,atol=1.e-13,rtol=0.)
    build=req>=.5
    use=build&(sel>=.5)
    np.testing.assert_array_equal(d['build'],build)
    np.testing.assert_array_equal(d['switched'],use)
    np.testing.assert_array_equal(d['executed'],np.where(use[:,None],d['new_action'],d['old_action']))
    truth=d['target']
    def rate(k): return (d[k]==truth).mean(1)
    old,new,shuf,live=map(rate,['old_action','new_action','shuf_action','executed'])
    swap=np.where(build&(inv>=.5),new,old)
    for k,i in ix.items():
        for key,z in [('policy',live),('old',old),('new',new),('refit',rate('refit_action')),('switch',use),('build',build)]:
            test(k+'_'+key,z[i].mean())
    detect=all(build[ix[k]].sum()>=9 for k in 'DRT') and build[ix['S']].sum()<=2
    transition=all(use[ix[k]].sum()>=9 for k in 'DR') and all(use[ix[k]].sum()<=1 for k in 'SXT')
    predict=True
    for k in 'DR':
        i=ix[k]
        reduction=((d['old_mse']-d['new_mse'])*use)[i].mean()
        test(k+'_drop',reduction)
        predict &= live[i].mean()>=.9 and (live[i]-old[i]).mean()>=.1 and reduction>=.025
    far=(d['far_executed'][ix['D']]==d['far_target'][ix['D']]).mean()
    test('far',far)
    signal=(new-shuf)[np.r_[ix['D'],ix['R']]].mean()
    effect=(live-swap)[np.r_[ix['R'],ix['T']]].mean()
    test('signal',signal)
    test('trial_effect',effect)
    pay=.1+.8*live-.04*build-.01*use
    vs_old=pay.mean()-(.1+.8*old.mean())
    vs_new=pay.mean()-(.05+.8*new.mean())
    test('all_gain_stay',vs_old)
    test('all_gain_replace',vs_new)
    flags=[detect,transition,predict,far>=.85,signal>=.2 and effect>=.2,min(vs_old,vs_new)>=.03]
    for k,v in zip(['notice','switch','prediction','transfer','ablation','utility'],flags):
        test(k+'_pass',int(v))
    test('pass',int(all(flags)))
    print(m['seed'],*[int(v) for v in flags],int(all(flags)),'OK')


for row in rows: check(row)
