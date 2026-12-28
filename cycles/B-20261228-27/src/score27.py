"""One row per parent system. Paired outcomes, no pooling of trials for intervals."""
import sys
from pathlib import Path
import numpy as np
from cohort27 import ROWS,HERE,archive,digest
from run27 import file,read,ARMS
from learn27 import EDIT,BYPASS,WAIT,NONE
from metrics import summarize

def measures(d,arm):
    n = len(d['fault'])
    k = np.arange(5*n)
    f = d['fault'][k//5]
    hit = d['candidate']==f
    alert = d['candidate']<5
    action = d[arm+'_action']
    query = d[arm+'_plan']>=0
    free = d[arm+'_free']
    assert (action[~alert]==NONE).all()
    assert not (query&~alert).any()
    assert not free[2::5].any() and not free[3::5].any()
    for tag in ('plan','answer','action'):
        v = d[arm+'_'+tag]
        assert np.array_equal(v[2::5],v[3::5])
    assert np.array_equal(query[0::5],query[1::5])
    # A correct edit or successful bypass uses exactly the unbroken 26R decoder.
    baseline = d['pre_future'][4::5]
    amp = d['amp'][:,:,9:].astype(int)
    ok = 5*(amp+baseline)**2<=amp**2
    valid = ok[np.arange(n),d['fault']].mean(1)>=.90
    intact = (d['pre_future'][0::5]==baseline).all(2)|(np.arange(5)==d['fault'][:,None])
    assert intact.all()
    good = hit & free
    restored = ((action==EDIT)&hit)[0::5]&valid
    internal = restored & good[0::5]
    common = ((action==BYPASS)&good)[1::5]&valid
    joint = internal & common
    if arm=='active':
        success = np.unpackbits(d['transfer'],axis=1).mean(1)>=.90
        exact = (d['post']==d['decoder']).all((1,2))
        keep = (d['pre_future']==d['post_future']).all(2)|(np.arange(5)==f[:,None])
        assert np.array_equal(internal,(exact&success&keep.all(1)&good)[0::5])
        assert np.array_equal(common,(exact&success&good&(action==BYPASS))[1::5])
    def given(mask,den):
        assert den.any()
        return mask[den].mean()
    out = dict(target=good[::5].mean(),repair=internal.mean(),bypass=common.mean(),
               paired=joint.mean(),restored=restored.mean(),
               conditional_pair=given(joint,alert[::5]),
               conditional_search=given(good[::5],alert[::5]),
               selected_free=free[::5].sum()/max(1,query[::5].sum()))
    for m,label in enumerate(('I','W','Im','Wm','N')):
        r = k[m::5]
        for name,mask in [('alert',alert),('test',query),('wait',action==WAIT),
                          ('edit',action==EDIT),('route',action==BYPASS),('miss',~alert)]:
            out[label+'_'+name] = mask[r].mean()
    return out

def score(d):
    rows = {a:measures(d,a) for a in ARMS}
    assert (d['active_plan']>=0).tolist()==(d['random_plan']>=0).tolist()
    assert (d['active_plan']>=0).tolist()==(d['oracle_plan']>=0).tolist()
    assert np.array_equal(d['active_plan'],d['swap_plan'])
    out = {a+'_'+k:v for a,r in rows.items() for k,v in r.items()}
    active = rows['active']
    for a in ARMS[1:]:
        out['gain_'+a] = active['paired']-rows[a]['paired']
    tests = dict(search=active['target']>=.8,repair=active['repair']>=.75,
                 diagnosis=active['bypass']>=.75,
                 safe=max(active[t+'_edit'] for t in ('W','Wm','N'))<=.05,
                 defer=min(active[t+'_wait'] for t in ('Im','Wm'))>=.85,
                 budget=max(active[t+'_test'] for t in ('Im','Wm'))<=.15,
                 stable=active['N_alert']<=.15,random=out['gain_random']>=.4,swap=out['gain_swap']>=.4)
    out.update({k+'_pass':int(v) for k,v in tests.items()})
    out['pass'] = int(all(tests.values()))
    out['direct_estimate'] = d['prior'][0]
    return out

def main(dest):
    rows = []
    for row in ROWS:
        info,d = read(file(row))
        assert all(info[k]==v for k,v in row.items())
        assert info['parent_sha']==digest(archive(row))
        r = score(d)
        rows.append(dict(row,**r))
        print(row['seed'],r['pass'],*[f"{r[k]:.6f}" for k in ('active_target','active_repair',
            'active_bypass','active_W_edit','active_Im_wait','active_Im_test','active_paired',
            'gain_random','gain_swap','hidden_W_edit')])
    summarize(rows,dest)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
