"""H23-S. New matched worlds with different paid sensor behavior; no retraining."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import numpy as np

PANEL = dict(test=(231301,4,11,18,30),confirm=(231401,2,7,29,40))
MODES = ['full','h22','calibrated']
WORLDS = ['empty8','empty9','reading8','reading9','advice8','advice9']


def construct(full,keys):
    d = {k:full[k] for k in ('seeds','width','switch')}
    for k in keys:
        d[k] = full[k][:,[8,9,8,9,8,9]]
    d['diag'][:,2:] = full['diag'][:,:1]
    d['proposal'][:,4:,:,2:] = full['proposal'][:,:1,:,2:]
    return d


def play(a,d,nets,cut,price):
    flat = dict(width=np.repeat(d['width'],6),**{
        k:d[k].reshape((-1,)+d[k].shape[2:]) for k in a.A.TRAJECTORY})
    paths = [a.play(flat,name,nets if name=='full' else (),cut,price) for name in MODES]
    for k in ('route','action','J'):
        d[k] = np.stack([r[k].reshape(128,6,48) for r in paths],axis=-1)
    d.update(modes=np.array(MODES),worlds=np.array(WORLDS))
    mask = np.arange(48)<=d['switch'][:,None]
    for w in (0,2,4):
        np.testing.assert_array_equal(d['route'][:,w][mask],d['route'][:,w+1][mask])
    assert ((d['route']>=2).sum(2)<=16).all()


def summarize(family,d):
    delta = np.arange(48)[None,None,:,None]-d['switch'][:,None,None,None]
    q = d['route']>=2
    before = (q&(delta<0)).sum(2)
    after = (q&(delta>0)&(delta<=5)).sum(2)
    r = after[:,1::2]-after[:,::2]
    base,reading,advice = r[...,0].T
    tests = family(dict(empty=base,reading=reading,advice=advice,
                        drop_reading=base-reading,drop_advice=base-advice))
    def rows(x):
        return {k:x[:,i].tolist() for i,k in enumerate(MODES)}
    return dict(reaction=rows(r.mean(0)),J=rows(d['J'].mean((0,2))),before=rows(before.mean(0)),
                empty_stock=rows((before==16).sum(0)),tests=tests,
                transfer=tests['reading']['passed'] and tests['advice']['passed'],
                weaker=tests['drop_reading']['passed'] and tests['drop_advice']['passed'])


def main(choice,past,prior,life,out):
    sys.path.insert(0,str(life))
    import life23 as a
    prev,ds,w = a.setup(choice,past,prior)
    m = a.A.read(life/'results/models.npz')
    nets = [{k[3:]:v for k,v in m.items() if k.startswith(f'm{i}_')} for i in range(3)]
    out.mkdir(exist_ok=False)
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for part,settings in PANEL.items():
            items = [(past,ds.H20,s,i,None) for s in range(settings[0],settings[0]+4) for i in range(32)]
            raw,full = a.simulate(pool,prev,ds,w,past,items,settings)
            d = construct(full,a.A.TRAJECTORY)
            play(a,d,nets,float(m['cut']),float(m['price']))
            np.savez_compressed(out/(part+'.npz'),**d,start=raw['start'])
            report[part] = summarize(ds.diagnosis.h.family,d)
            print(part,'128 new starts, 6 matched conditions, 3 frozen policies',flush=True)
    report['passed'] = all(r['transfer'] for r in report.values())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=6 or not __debug__:
        raise SystemExit('python3 -B shift.py CHOICE_DIR LIFE21 LIFE22 LIFE23 NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
