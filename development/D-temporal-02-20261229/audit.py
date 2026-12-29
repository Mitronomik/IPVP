"""Audit closed-loop choices, paired worlds and one-step interventions from compressed data."""
import csv
import json
from pathlib import Path
import numpy as np


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    d=Path(__file__).parent/'results'
    meta=json.loads((d/'run.json').read_text())
    with (d/'metrics.csv').open() as f:
        metrics={(int(r['seed']),r['p'],r['policy'],r['world']):r for r in csv.DictReader(f)}
    with (d/'decisions.csv').open() as f:
        outcomes={int(r['seed']):r for r in csv.DictReader(f)}
    assert len(metrics)==420
    count=0
    for seed in meta['seeds']:
        harm=helpful=charm=chelp=0
        with np.load(d/f'fit_{seed}.npz') as fit:
            assert fit['observed'].shape==(3,4096,16)
            assert fit['loss'].shape==(900,) and np.isfinite(fit['loss']).all()
            assert all(np.isfinite(fit[k]).all() for k in fit)
        for p in meta['periods']:
            with np.load(d/f'events_{seed}_{p}.npz') as z:
                s=z['onset'].astype(int)
                truth=z['truth']
                bits=np.unpackbits(z['bits'][...,None],axis=-1,count=p)
                trace=z['trace']
                l,r=z['proposals']%8,z['proposals']//8
                a=trace%8
                y=trace//8
                count+=a.size
                assert np.all((s>=6)&(s<=10)) and np.all(a<p)
                assert a.shape==(7,4,512,16)
                assert np.all((a[0]==l)|(a[0]==r))
                assert np.all(a[1,:, :, 0]==0)
                assert np.all((truth[1]==truth[3])&(truth[0]==truth[2]))
                for i,t in enumerate(s):
                    assert np.all(bits[2:,i,t]==0)
                    assert np.all(a[:,2,i,:t+2]==a[:,3,i,:t+2])
                    assert np.all(trace[:,0,i,:t]==trace[:,1,i,:t])
                    assert np.all(truth[1,i,t:]!=truth[0,i,t:])
                valid=(np.arange(16)>=s[:,None])&(np.arange(16)<s[:,None]+6)
                for i,name in enumerate(meta['policies']):
                    np.testing.assert_array_equal(y[i],np.take_along_axis(bits,a[i,...,None],axis=-1)[...,0])
                    for j,world in enumerate(meta['worlds']):
                        row=metrics[seed,str(p),name,world]
                        v=(a[i,j][valid]==truth[j][valid]).reshape(512,6)
                        assert abs(v.mean()-float(row['hit']))<1e-12
                        assert abs(v[:,2:].mean()-float(row['post']))<1e-12
                        assert abs(1-v.max(1).mean()-float(row['miss']))<1e-12
                if p!=7:
                    ch=((a[0]==r)&(r!=l))[:2]
                    h=((truth==r)&(truth!=l))[:2]&valid
                    g=((truth==l)&(truth!=r))[:2]&valid
                    harm+=h.sum()
                    helpful+=g.sum()
                    charm+=(h&ch).sum()
                    chelp+=(g&ch).sum()
        row=outcomes[seed]
        assert int(row['harm'])==harm and int(row['help'])==helpful
        assert abs(float(row['choose_at_harm'])-charm/harm)<1e-12
        assert abs(float(row['choose_at_help'])-chelp/helpful)<1e-12
    print('Checked scheduled actions and observed bits:',count)
    print('Checked test prefixes and paired omissions, all period-specific hit/post/miss rates, gate choices.')
    print('OK')


if __name__=='__main__':
    main()
