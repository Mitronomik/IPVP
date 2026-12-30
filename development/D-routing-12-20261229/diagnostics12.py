"""Exploratory accounting for observed choices and confidence costs. No fitting."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from route12 import read, MODES, SERIES, LIVES, take, RATE, EPS, domains, difference, OVER


def describe(z,mask):
    delta = difference(z)[mask]
    changed = np.abs(delta)>EPS
    harm = delta[changed]>EPS
    q = z['q'][mask][changed]
    offsets = q-.5
    positive = -delta[delta< -EPS].sum()
    negative = delta[delta>EPS].sum()
    rec = dict(n=int(mask.sum()),changed=int(changed.sum()),
               better=int((delta< -EPS).sum()),worse=int((delta>EPS).sum()),
               gross_benefit=float(positive),gross_harm=float(negative))
    if len(q):
        # Brier(Q) - Brier(.5) = E[(Q-.5)^2] - 2 E[(Q-.5)(Y-.5)].
        spread = float(np.mean(offsets**2))
        alignment = float(2*np.mean(offsets*(harm-.5)))
        error = float(((q-harm)**2).mean())
        assert abs(.25+spread-alignment-error)<1.e-14
        rec.update(mean_q=float(q.mean()),rate=float(harm.mean()),spread=spread,
                   alignment=alignment,brier=error,excess=error-.25)
    else:
        rec.update(mean_q=None,rate=None,spread=None,alignment=None,brier=None,excess=None)
    return rec


def analyze(folder,write):
    z = read(folder)
    pair = z['kind']==1
    selected = z['decision'][...,0]
    h = z['decision'][...,4]
    x = z['decision'][...,-1]
    add = x!=selected
    veto = h!=selected
    areas = dict(domains(z),revived=pair&add,vetoed=pair&veto)
    assert not (add & veto).any()
    assert not (add & z['allowed']).any()
    assert np.array_equal(pair&veto,areas['accepted']&(selected==z['base']))
    n = int(pair.sum())
    summary = json.loads((folder/'summary.json').read_text())
    output = io.StringIO()
    table = csv.writer(output,lineterminator='\n')
    for s,mask in zip(('all',*SERIES),(np.ones_like(pair),*[
                      np.repeat(np.arange(3)==j,LIVES)[:,None,None] for j in range(3)])):
        for name,subset in areas.items():
            row = describe(z,mask&subset)
            if output.tell()==0:
                table.writerow(['series','subset',*row])
            table.writerow([s,name,*row.values()])
            if s=='all' and name in summary['scores']:
                source = summary['scores'][name]
                assert row['n']==source['n'] and row['changed']==source['changed']
                assert row['brier']==source['brier']['model']
    ledger = {}
    for trial,reference,estimate in [('A','H',summary['gains']['H']),
                                     ('X','A',summary['extra']['bypass_vs_A'])]:
        ai,bi = MODES.index(trial),MODES.index(reference)
        current,target = z['decision'][...,ai],z['decision'][...,bi]
        diff = (take(z['mse'],target)-take(z['mse'],current))[pair]
        saved = (take(z['cost'],target)-take(z['cost'],current))[pair]
        paid = float(saved.mean()*RATE/1.e6)
        overhead = float((OVER[bi]-OVER[ai])*RATE/1.e6)
        net = float(diff.mean())+paid+overhead
        assert abs(net-estimate['mean'])<1.e-13
        ledger[trial+'_vs_'+reference] = dict(
            windows=n,changes=int((current[pair]!=target[pair]).sum()),
            improvements=int((diff>EPS).sum()),harms=int((diff< -EPS).sum()),
            gross_benefit=float(np.maximum(diff,0).sum()/n),
            gross_harm=float(np.maximum(-diff,0).sum()/n),
            mse_gain=float(diff.mean()),search_fee_saved=paid,
            overhead_saved=overhead,net=net)
    ledger['X_all_types'] = dict(additional=int(add.sum()),
                                    full_quota_libraries=int((add.sum(-1)==3).sum()),
                                    libraries=int(add.shape[0]*add.shape[1]))
    for name,body in [('selection.csv',output.getvalue()),
                      ('ledger.json',json.dumps(ledger,indent=2,allow_nan=False)+'\n')]:
        p = folder.parent/name
        if write:
            with p.open('x') as out:
                out.write(body)
        assert p.read_text()==body
    print('Selection and Brier decomposition verified. Price ledger matches all pair-window gains.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    analyze(args.folder,args.write)
