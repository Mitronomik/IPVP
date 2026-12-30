"""Descriptive risk decomposition conditional on the old filter. No retraining."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from route13 import read, MODES, OVER, RATE, take, EPS, archive


def table(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def analyze(folder,write):
    z = read(folder)
    summary = json.loads((folder/'summary.json').read_text())
    pair = z['kind']==1
    n = int(pair.sum())
    selected = z['decision'][...,0]
    financial = []
    extremes = []
    for j,key in enumerate(MODES[1:],1):
        ref = z['decision'][...,j]
        delta = (take(z['mse'],ref)-take(z['mse'],selected))[pair]
        saved = (take(z['cost'],ref)-take(z['cost'],selected))[pair]
        diff = int(((ref!=selected)&pair).sum())
        gross = float(np.maximum(delta,0).sum()/n)
        harm = float(np.maximum(-delta,0).sum()/n)
        overhead = float((OVER[j]-OVER[0])*RATE/1.e6)
        price = float(saved.mean()*RATE/1.e6)
        net = gross-harm+overhead+price
        assert abs(summary['gains'][key]['mean']-net)<1.e-13
        assert summary['effects'][key]['different']==diff
        assert summary['effects'][key]['effective']==int((abs(delta)>EPS).sum())
        large = abs(delta)>.1
        extremes.append(dict(method=key,prevented=int((delta>.1).sum()),introduced=int((delta< -.1).sum()),
            mse_gain_large=float(delta[large].sum()/n),mse_gain_rest=float(delta[~large].sum()/n)))
        financial.append(dict(method=key,windows=n,changed=diff,better=int((delta>EPS).sum()),
            worse=int((delta< -EPS).sum()),benefit=gross,harm=harm,overhead_saved=overhead,
            search_saved=price,net=net))
    delta = archive.difference(z)
    admitted = z['allowed']
    action = selected!=z['base']
    accounting = []
    for key,mask in archive.domains(z).items():
        for subset,flag in [('total',np.ones_like(mask)),('taken',action),('declined',~action)]:
            region = mask&flag
            d = delta[region]
            stats = summary['domains'][key][subset]
            assert len(d)==stats['n'] and abs(d.sum()-stats['harm']+stats['benefit'])<1.e-8
            predicted = z['forecast'][region]
            p,q,h,b = predicted.T
            costs = RATE*(take(z['cost'],z['candidate'])-take(z['cost'],z['base']))[region]/1.e6
            expected = p*((1.-q)*b-q*h)-costs
            assert np.array_equal(expected>.00025,action[region])
            bad = d>.1
            rare_loss = float(d[bad].sum())
            assert abs(rare_loss-stats['severe_harm'])<1.e-12
            accounting.append(dict(filter=key,status=subset,**stats,search_price=float(costs.sum()),
                predicted_net=float(expected.sum()),actual_net=float(-d.sum()-costs.sum()),
                mean_q_on_changed=float(q[abs(d)>EPS].mean()) if (abs(d)>EPS).any() else None))
    ledger = []
    for key in zip(*np.where(pair&(delta>.1))):
        s,t,u = map(int,key)
        a,b = int(z['base'][key]),int(z['candidate'][key])
        p,q,d,g = z['forecast'][key]
        ledger.append(dict(seed=int(z['seeds'][s,t+5]),window=u,base='RJS'[a],candidate='RJS'[b],
                           allowed=int(admitted[key]),switched=int(action[key]),extra_mse=delta[key],
                           P=p,Q=q,D=d,B=g))
    outputs = {'ledger.csv':table(financial),'selection.csv':table(accounting),'extremes.csv':table(extremes)}
    if ledger:
        outputs['severe.csv']=table(ledger)
    for name,value in outputs.items():
        path = folder.parent/name
        if write and not path.exists():
            with path.open('x') as out:
                out.write(value)
        assert path.read_text()==value
    print('Executed and rejected action ledger checked.')
    print('Severe cases:',len(ledger),'of which',sum(row['switched'] for row in ledger),'were executed.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    analyze(args.folder,args.write)
