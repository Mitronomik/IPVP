"""Post-primary exploration triggered by B74. Rerun H22 with paired cue reliability."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

POLICY = ('full','short','legacy','paced','threshold')
WORLD = ('HLH','HHH','HLL')


def inputs(history,d,seed,lo,hi):
    h = history(128,seed,lo,hi,False)
    for k in ('cause','honest','high','bounds'):
        actual = d[k][:,0] if k=='cause' else d[k]
        np.testing.assert_array_equal(actual,h[k][:,0] if k in ('high','honest') else h[k])
    cue = (np.roll(d['witness'],1,1)[:,None]+h['rotate']*(~h['honest']))%3
    cue[:,:,0] = -1
    cue = cue[:,[0,2,1]]
    np.testing.assert_array_equal(cue[:,0],d['cue'][:,0])
    return cue


def windows(v,bounds):
    return v[np.arange(len(v))[:,None],bounds[:,None]+np.arange(6)]


def summarize(d):
    bounds = d['bounds']
    result = {}
    for j,key in enumerate(('failure','return')):
        a = bounds[:,j]
        i = j+1
        before = np.arange(48)<a[:,None]
        for name in ('route','action','J','cue'):
            np.testing.assert_array_equal(d[name][:,0][before],d[name][:,i][before])
        result[key] = {}
        for m,method in enumerate(POLICY):
            values = {}
            rows = {}
            for side,w in [('L',0 if not j else 2),('H',1 if not j else 0)]:
                q = d['route'][:,w,:,m]
                jcost = d['J'][:,w,:,m]
                bought = q>=2
                spent = (bought&before).sum(1)
                assert (bought.sum(1)<=16).all()
                values[side] = windows(bought,a).sum(1)
                rows[side] = dict(purchases=float(values[side].mean()),
                    reads=float(windows(q==1,a).sum(1).mean()),J=float(windows(jcost,a).mean()),
                    empty=int((spent==16).sum()),stock_mean=float((16-spent).mean()),
                    unused_after=int(((spent<16)&~(bought&~before).any(1)).sum()))
            v = values['L']-values['H']
            margin = float(t.ppf(.975,127)*v.std(ddof=1)/np.sqrt(128))
            result[key][method] = dict(**rows,delta=float(v.mean()),low=float(v.mean()-margin),
                                       high=float(v.mean()+margin),same=int((v==0).sum()))
    return result


def main(life,previous,out):
    sys.path[:0] = [str(life),str(previous)]
    import life22 as a
    import life21 as prev
    out.mkdir(exist_ok=False)
    m = a.read(life/'results/models.npz')
    models = [{k[3:]:v for k,v in m.items() if k.startswith(f'm{i}_')} for i in range(3)]
    old = {k[6:]:v for k,v in a.read(previous/'results/models.npz').items() if k.startswith('final_')}
    report = {}
    for part,params in a.PANEL.items():
        d = a.read(life/('results/'+part+'.npz'))
        cue = inputs(prev.history,d,*params)
        paths = []
        for j in range(3):
            case = a.one_world(d,0)
            obs = cue[:,j]
            case['cue'] = obs
            case['proposal'][:,:,1] = np.where(obs<0,-1,np.where(obs==0,case['loc']+1,obs+6))
            results = [a.path(case,old,mode,models if mode in ('full','short') else None,float(m['threshold']))
                       for mode in POLICY]
            paths.append({k:np.stack([r[k] for r in results],axis=-1) for k in ('route','action','J')})
        arrays = {k:np.stack([v[k] for v in paths],1) for k in paths[0]}
        for k,v in arrays.items():
            np.testing.assert_array_equal(v[:,0],d[k][:,0][:,:,[a.MODES.index(mode) for mode in POLICY]])
        arrays.update(bounds=d['bounds'],cue=cue,seeds=d['seeds'],modes=np.array(POLICY),worlds=np.array(WORLD))
        np.savez_compressed(out/(part+'.npz'),**arrays)
        report[part] = summarize(arrays)
        print(part,'all matched prefixes and original trajectories verified')
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B followup.py LIFE LIFE21 OUTPUT')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
