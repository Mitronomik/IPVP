"""Descriptive decomposition only. All revisited windows share the network's observed past."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import numpy as np


def phase_table(folder):
    tab = defaultdict(Counter)
    seq = defaultdict(Counter)
    for k in range(1201301,1201314):
        with np.load(folder/f'line_{k}.npz',allow_pickle=False) as file:
            z = dict(file)
        t = np.arange(224)
        lag = t-z['G'][...,None]
        keep = (lag>=-32)&(lag<0)
        restart = (lag>=0)&(lag<48)
        pay = z['buy']
        active = pay&(z['confidence']<.75)
        for m,mode in enumerate(('return_stable','return_switch','noise_stable','noise_switch')):
            w = z['width'][:,0,m]
            a = z['action'][:,0,m].swapaxes(0,1)
            role = z['start'][...,None]^((lag>=0)&(m%2==1))
            right = np.where(a==role,z['A'][:,0],z['B'][:,0])==z['phase']
            good = np.where(active,right,z['L']==z['phase'])
            own,short,medium,long = good[[0,6,7,8]]
            conflict = active & (a[6]!=a[8]) & (a[7]!=a[8])
            moved = active & (a[0]!=a[8])
            err = ~own & (short|medium|long)
            # Width from another trajectory, applied to this history.
            perm = np.zeros_like(w)
            paid = pay.swapaxes(-1,-2)
            v = w.swapaxes(-1,-2)[paid].reshape(-1,8)
            perm.swapaxes(-1,-2)[paid] = v[:,[4,5,6,7,0,1,2,3]].ravel()
            equivalent = np.where(perm==32,long,np.where(perm==4,short,medium))
            for name,all_rows in (('both',True),(mode.split('_')[0],True),
                                  *((f'd{d}',z['d']==d) for d in (4,12,24))):
                use = np.broadcast_to(all_rows,w.shape[:2])
                if m%2:
                    first = active&keep&long&~short&~medium
                    last = active&restart&~long
                    possible = first.any(2)&(last&(short|medium)).any(2)
                    chosen = (first&(w==32)).any(2)&(last&own).any(2)
                    other = (first&(perm==32)).any(2)&(last&equivalent).any(2)
                    assert not (chosen&~possible).any() and not (other&~possible).any()
                    seq[name].update(n=int(use.sum()),possible=int((possible&use).sum()),
                        net=int((chosen&use).sum()),shift=int((other&use).sum()),
                        net_only=int((chosen&~other&use).sum()),shift_only=int((other&~chosen&use).sum()))
                for when,period in [('hold',keep),('new' if m%2 else 'stable',restart)]:
                    if when=='hold' and not m%2:
                        continue
                    for part,window in (('all',period),('early',period&(lag<(-16 if when=='hold' else 16))),
                                        ('late',period&(lag>=(-16 if when=='hold' else 16)))):
                        mask = use[...,None]&window
                        def n(event):
                            return int(np.count_nonzero(mask&event))
                        tab['_'.join((name,when,part))].update(
                            steps=int(mask.sum()),paid=n(pay),usable=n(active),long_pay=n(w==32),
                            conflict=n(conflict),held_conflict=n(conflict&(w==32)),potential_errors=n(err),
                            switched=n(moved),fixed=n(own&~long),spoiled=n(~own&long),
                            gain32=n(own)-n(long),gain4=n(own)-n(short),gain12=n(own)-n(medium),
                            gain_shift=n(own)-n(equivalent))
    for k,r in tab.items():
        assert r['fixed']-r['spoiled']==r['gain32']
    estimates=json.loads((folder/'summary.json').read_text())['worlds']['strong']['estimates']
    for key,tag,field in (('keep_net_vs_4','hold','gain4'),('keep_net_vs_12','hold','gain12'),
                          ('resume','new','gain32'),('stable','stable','gain32')):
        row=tab['both_'+tag+'_all']
        assert abs(row[field]/row['steps']-estimates[key]['mean'])<1e-14
    r=seq['both']
    assert abs((r['net']-r['shift'])/r['n']-estimates['sequence']['mean'])<1e-14
    return {'sequence':dict(seq),'windows':dict(tab)}


if __name__=='__main__':
    print(json.dumps(phase_table(Path(sys.argv[1])),indent=2,allow_nan=False))
