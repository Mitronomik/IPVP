"""Post-registration price stress test, no recalibration or fit."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run50 import ROOT
from reference49 import true_gain


def main():
    out = ROOT/'A/results'
    lines = []
    for label,folder in [('50',ROOT),('50A',ROOT/'A')]:
        e = pd.read_csv(folder/'results/empty.csv.gz',float_precision='round_trip')
        gates = pd.read_csv(folder/'results/gates.csv').set_index(['seed','arm'])
        for (panel,seed,arm),a in e.groupby(['panel','seed','arm']):
            if arm.startswith('signal'):
                continue
            assert np.array_equal(a.code.to_numpy(),np.linspace(0,1,101))
            lo = int((a.pred<=.48).sum())
            hi = int((a.pred>.52).sum())
            err = (lo+hi)/202
            clear = int(not lo and not hi)
            ok = int(gates.loc[(seed,arm),'passed']) if (seed,arm) in gates.index else None
            lines.append(dict(run=label,panel=panel,seed=seed,arm=arm,
                missed=lo,unprofitable=hi,error=err,loss=err*.02*np.ptp(true_gain(seed)),
                clear=clear,basic=ok,joint=ok*clear if ok is not None else None))
    df = pd.DataFrame(lines)
    df.to_csv(out/'prices.csv',index=False)
    summary = []
    for (run,panel,arm),a in df.groupby(['run','panel','arm']):
        x = a.error
        w = student.ppf(.975,len(x)-1)*x.sem()
        summary.append(dict(run=run,panel=panel,arm=arm,n=len(x),error=x.mean(),
            lower=x.mean()-w,upper=x.mean()+w,loss=a.loss.mean(),clear=a.clear.sum(),
            joint=a.joint.sum(min_count=1)))
    data = pd.DataFrame(summary)
    data.to_csv(out/'price_summary.csv',index=False)
    print(data.query("panel=='main16'").to_string(index=False))
    assert df.query("arm=='neutral'").clear.all()
    for arm in ['original','neutral']:
        assert df[df.arm==arm].groupby('seed').error.nunique().max()==1


if __name__=='__main__':
    main()
