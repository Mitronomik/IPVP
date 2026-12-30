"""Descriptive paired differences per experimental unit, independent of decisions."""
import argparse
import csv
import io
from pathlib import Path
import numpy as np
from score_acquire import read, SERIES, LIVES, TOL


def table(folder,write):
    data = read(folder)
    buf = io.StringIO()
    out = csv.writer(buf,lineterminator='\n')
    out.writerow(['series','i','informative_A','informative_U','training_overlap',
                  'R_mse','A_mse','U_mse','R_minus_A','U_minus_A','A_beats_U',
                  'A_loses_U','A_missed_opportunities','A_harmful_switches'])
    novel = []
    differences = []
    prior = np.take_along_axis(data['pool_delta'][:,:,None,:],data['pool_request'],axis=3)
    print('selected prior/posterior mismatch count',
          np.count_nonzero((prior>TOL)!=(np.ptp(data['pool_feedback'],axis=-1)>TOL)))
    for i, kind in enumerate(data['kind']):
        train = data['pool_feedback'][i]
        info = (np.ptp(train,axis=-1)>TOL).sum(axis=(0,2))
        overlap = sum(len(set(a)&set(u)) for a,u in data['pool_request'][i])
        panel = data['mse'][i][kind==1]
        decision = data['choice'][i][kind==1]
        n = len(panel)
        assert n==72
        r = panel[:,0]
        a = panel[np.arange(n),decision[:,0]]
        u = panel[np.arange(n),decision[:,2]]
        seen = {tuple(sorted(w.split('+'))) for w in
                np.r_[data['joint_laws'][i],data['pool_laws'][i].ravel()] if '+' in w}
        fresh = [tuple(sorted(w.split('+'))) not in seen for w in data['laws'][i][kind==1]]
        novel.extend(np.column_stack((a,u,r))[fresh])
        differences.append(a-u)
        out.writerow([SERIES[i//LIVES],i%LIVES,*info,overlap,r.mean(),a.mean(),u.mean(),
                      (r-a).mean(),(u-a).mean(),sum(u-a>TOL),sum(a-u>TOL),
                      sum((r-panel.min(1)>TOL)&(r-a<=TOL)),sum(a-r>TOL)])
    print('post hoc unique relative to training',len(novel),'MSE A U R',np.mean(novel,axis=0))
    dif = np.array(differences)
    print('A vs U, improved / harmed / trajectories affected',np.sum(dif < -TOL),
          np.sum(dif>TOL),np.sum(np.max(abs(dif),axis=1)>TOL))
    path = folder.parent/'trajectories.csv'
    text = buf.getvalue()
    if write:
        with path.open('x') as f:
            f.write(text)
    assert path.read_text()==text
    print(len(data['kind']),'paired trajectories checked')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--write',action='store_true')
    a = p.parse_args()
    table(a.folder,a.write)
