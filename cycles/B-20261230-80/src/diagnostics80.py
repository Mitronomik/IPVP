"""Post hoc timing checks. Use frozen archives only. Keep the primary endpoint."""
from train80 import np,OUT,PANELS,STORE,read
import pandas as pd

events = pd.read_csv(OUT/'events.csv')
b = pd.read_csv(OUT/'bootstrap.csv')
criteria = pd.read_csv(OUT/'criteria.csv')
rows = []
for panel in PANELS:
    no = read(STORE/f'{panel}_none.zip')[1]
    for scene in ('source37','source45','price37','price45'):
        j = int(scene.startswith('price'))
        start = int(scene[-2:])-1
        data = read(STORE/f'{panel}_{scene}.zip')[1]
        on = data['on'][...,j]
        off = no['on'][...,j]
        def modal(arr,l):
            return arr[:,l:l+4].sum(1)>=3
        used = modal(on,12)
        stopped = (~on[:,start-4:start]).sum(1)>=3
        base = used&stopped
        reach = base&modal(on,start+4)
        control = base&modal(off,start+4)
        paired = reach&~control
        sub = events[(events.panel==panel)&(events.scene==scene)].sort_values(['run','series'])
        for key,z in [('active',used),('off',stopped),('eligible',base),('recover',reach),
                      ('false_open',control),('paired',paired)]:
            np.testing.assert_array_equal(sub[key].to_numpy(),z.ravel())
        def part(a):
            return (a>>(1-j))&1
        novel = part(data['a'][:8])!=part(data['recent'])
        initial = novel[:,12:16].any(1)
        complete = ~on[:,start-4:start].any(1)
        assert not (novel&~on).any()
        for end in range(4,21):
            l = start+end-4
            back = modal(on,l)
            false = modal(off,l)
            same = base&back&~false
            changed = novel[:,start:start+end].any(1)
            recent = part(data['recent'][:,l:l+4])
            net = part(data['a'][:8,l:l+4])
            alt = part(data['a'][24+j*8:32+j*8,l:l+4])
            best = part(data['a'][-1,l:l+4])
            d = (net==best).astype(float)-(alt==best)
            rows.append(dict(panel=panel,scene=scene,end=end,eligible=base.sum(),
                        strict_off=complete.mean(),restored=back[base].mean(),
                        false_open=false[base].mean(),paired=same.mean(),
                        paired_changed=(same&changed).mean(),both=(same&changed&initial).mean(),
                        direct_change=(recent!=net).mean(),benefit=d.mean(),
                        benefit_base=d.mean(1)[base].mean(),
                        primary_changed12=(paired&novel[:,start:start+12].any(1)).mean(),
                        primary_both12=(paired&initial&novel[:,start:start+12].any(1)).mean()))
            if end==8:
                np.testing.assert_array_equal(sub.changed.to_numpy(),
                    (paired&novel[:,start:start+12].any(1)).ravel())
                assert np.isclose(back[base].mean(),b[(b.panel==panel)&
                                  (b.metric=='recover_'+scene)]['mean'].item())
        for k in range(8):
            row = criteria[(criteria.panel==panel)&(criteria.run==k)].iloc[0]
            assert np.isclose(row['paired_'+scene],paired[k].mean())
            assert np.isclose(row['use_'+scene],sub[sub.run==k].use.mean())
            assert np.isclose(row['harm_'+scene],sub[sub.run==k].harm.mean())
d = pd.DataFrame(rows)
d.to_csv(OUT/'delays.csv',index=False)
print(d[d.end.isin((8,12,16))].round(5).to_string(index=False))
s = pd.read_csv(OUT/'summary.csv')
m = s[(s.window=='early')&s.scene.str.startswith(('price','source'))]
p = m.groupby(['panel','tag'])[['loss','correct']].mean()
p.to_csv(OUT/'mixture.csv')
print(p.round(6))
for panel in PANELS:
    a = p.loc[panel].loss
    ref = b[b.panel==panel].set_index('metric')['mean']
    for name in ('lock','recent','always','old79','random','oracle'):
        assert np.isclose(a.net-a[name],ref['vs_'+name])
    s = criteria[criteria.panel==panel]
    checks = pd.DataFrame({
      'off':s.filter(regex='^off_').min(axis=1)>=.7,
      'eligible':s.filter(regex='^eligible_').min(axis=1)>=.55,
      'recover':s.filter(regex='^recover_').min(axis=1)>=.60,
      'false_open':s.filter(regex='^false_open_').max(axis=1)<=.20,
      'paired':s.filter(regex='^paired_').min(axis=1)>=.40,
      'use':s.filter(regex='^use_').min(axis=1)>=.02,
      'harm':s.filter(regex='^harm_').max(axis=1)<=.03,
      'none':s.filter(regex='^none_').max(axis=1)<=.03,
      'end':s.filter(regex='^end_').min(axis=1)>=.65,
      'payoff':(s[['vs_lock','vs_recent','vs_always']].max(axis=1)<0)&(s.vs_old79<=.02)})
    for key in checks:
        assert (s[key]==checks[key]).all()
    assert (s.passed==checks.all(axis=1)).all()
print('Independent check of paired events, loss differences and thresholds OK.')
