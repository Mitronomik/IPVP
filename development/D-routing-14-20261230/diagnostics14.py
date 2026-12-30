"""Decompose the two price decisions and the mixed-menu sensitivity check."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from route14 import read, MODES, OVER, PRICE, EPS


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
    base,cand = z['base'][pair],z['candidate'][pair]
    offered = base!=cand
    ix = np.arange(n)
    err,fee,choice = z['mse'][pair],z['cost'][pair].astype(float)*.003/1.e6,z['decision'][pair]
    d = err[ix,base]-err[ix,cand]
    f = fee[ix,base]-fee[ix,cand]
    value = d+f
    rank = np.broadcast_to(np.arange(n)[:,None,None],choice.shape)
    losses = err[rank,choice]+fee[rank,choice]+.003*OVER[:,None]/1.e6+PRICE*(choice!=base[:,None,None])
    enabled = choice!=base[:,None,None]
    ledger = []
    sequences = []
    hazards = []
    expensive = offered&(value<.001-EPS)
    positive = expensive&(value>EPS)
    adverse = offered&(value< -EPS)
    for i,k in enumerate(MODES):
        take = enabled[:,i]
        assert abs(summary['policies'][k]['loss']-losses[:,i].mean())<1.e-12
        for j,cost in enumerate(PRICE):
            flag = take[:,j]
            mse_gain = (d*flag).mean()
            saving = (f*flag).mean()
            surcharge = -(cost*flag).mean()
            additional = (OVER[-1]-OVER[i])*.003/1.e6
            net = (losses[:,-1,j]-losses[:,i,j]).mean()
            assert abs(net-mse_gain-saving-surcharge-additional)<1.e-12
            gain = value-cost
            ledger.append(dict(method=k,fee=cost,offers=int(offered.sum()),
                accepted=int(flag.sum()),mse_better=int((flag&(d>EPS)).sum()),
                mse_worse=int((flag&(d< -EPS)).sum()),mse_equal=int((flag&(abs(d)<=EPS)).sum()),
                profitable=int((flag&(gain>EPS)).sum()),unprofitable=int((flag&(gain< -EPS)).sum()),
                missed=int((~flag&(gain>EPS)).sum()),mse_gain=mse_gain,search_saved=saving,
                surcharge_saved=surcharge,controller_saved=additional,net_vs_V=net,
                severe=int((flag&(d<-.1)).sum()),severe_harm=float(-d[flag&(d<-.1)].sum())))
        for area,mask in [('all',offered),('changed',offered&(abs(d)>EPS)),('equal',offered&(abs(d)<=EPS))]:
            for kind,group in [('stop',expensive),('resume',positive),('hold',adverse)]:
                idx = group&mask
                if kind=='stop':
                    hit = ~take[:,0]
                elif kind=='resume':
                    hit = ~take[:,0]&take[:,1]
                else:
                    hit = ~take.any(axis=1)
                row = dict(method=k,area=area,condition=kind,n=int(idx.sum()),success=int((hit&idx).sum()),
                    take_second=int((idx&take[:,1]).sum()),keep_twice=int((idx&~take.any(1)).sum()),
                    keep_then_buy=int((idx&~take[:,0]&take[:,1]).sum()),
                    buy_then_keep=int((idx&take[:,0]&~take[:,1]).sum()),buy_twice=int((idx&take.all(1)).sum()))
                if area!='equal':
                    control = summary['policies'][k]['overall' if area=='all' else 'changed'][kind]
                    assert row['n']==control['n'] and row['success']==control['success']
                sequences.append(row)
    for i in np.flatnonzero(d<-.1):
        a,b,c = np.unravel_index(i,(144,4,24))
        window = np.flatnonzero(pair[a,b])[c]
        hazards.append(dict(seed=z['seeds'][a,b+5],window=window,base='RJS'[base[i]],
            candidate='RJS'[cand[i]],extra_mse=-d[i],search_saved=f[i],
            taken_high=int(enabled[i,0,0]),taken_low=int(enabled[i,0,1])))
    menu = []
    for key in zip(*np.where(pair&(z['width']==2))):
        a,b,c = key
        v,first,second = (int(z[k][key]) for k in ('base','single','second'))
        cost = z['mse'][key]+.003*z['cost'][key]/1.e6
        g1,g2 = cost[v]-cost[first],cost[v]-cost[second]
        narrow,wide = z['narrow'][key],z['wide'][key]
        menu.append(dict(seed=z['seeds'][a,b+5],window=c,base=v,first=first,second=second,
                         gain_first=g1,gain_second=g2,low_first=narrow[1],low_wide=wide[1],high_wide=wide[0]))
    ext = summary['extension']
    assert len(menu)==ext['total']
    rematch = [r for r in menu if r['gain_first']< -EPS and r['gain_second']>EPS]
    assert len(rematch)==ext['new_useful']
    assert sum(r['low_first']==r['base'] and r['low_wide']==r['second'] for r in rematch)==ext['reopened']
    for name,rows in [('ledger',ledger),('sequences',sequences),('menus',menu),('severe',hazards)]:
        path = folder.parent/(name+'.csv')
        text = table(rows) if rows else ''
        if write:
            with path.open('x') as out:
                out.write(text)
        assert path.read_text()==text
    print('Ledgers, coupled responses, extra options, severe errors verified.')
    print('Candidate menus:',len(menu),'severe cases:',len(hazards))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    analyze(args.folder,args.write)
