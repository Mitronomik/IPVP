"""Descriptive analysis from the frozen paper package. Python 3.12 / NumPy 2.1.3."""
from pathlib import Path
from collections import defaultdict
import hashlib, csv, sys
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parent / 'paper-01-20261222'
DATA = PAPER/'evidence'/'data'
EPS = 2e-13
WINDOWS = (1, 2, 4, 8, 16, 48)

def close(x,y):
    np.testing.assert_allclose(x,y,atol=EPS,rtol=0)

def bound(rows, values):
    by_key = defaultdict(list)
    for row,y in zip(rows,values,strict=True):
        by_key[tuple(row)].append(y)
    loss = check = singles = 0
    for ys in by_key.values():
        singles += len(ys)==1
        z = np.sort(ys)
        loss += np.abs(z-np.median(z)).sum()
        # Pair extremes, skipping the central value for odd-length groups.
        check += (z[::-1]-z)[:len(z)//2].sum()
    close(loss/len(rows),check/len(rows))
    return len(by_key), singles, loss/len(rows)

def predict(rows):
    # Stationary, symmetric HMM. Only the supplied suffix is observed.
    posterior = np.full(len(rows),0.5)
    for bit in rows.T:
        prior = 1/16 + (7/8)*posterior
        u = np.where(bit==1,5/8,3/8)
        posterior = prior*u/(prior*u+(1-prior)*(1-u))
    return 3/8+(1/4)*(1/16+(7/8)*posterior)

def write(name,rows):
    with (HERE/name).open('w',newline='',encoding='utf-8') as out:
        csv.writer(out).writerows(rows)

def main():
    if not __debug__: raise RuntimeError('Run without -O')
    close(bound([[0],[0],[0],[1],[2],[2]],[1,3,7,9,3,5]),(3,1,8/6))
    close(predict(np.array([[0],[1]])),[0.47265625,0.52734375])
    for line in (PAPER/'SHA256SUMS').read_text().splitlines():
        checksum, path = line.split('  ',1)
        assert hashlib.sha256((PAPER/path).read_bytes()).hexdigest()==checksum,path
    x = np.load(DATA/'y.npy',allow_pickle=False)
    q = np.load(DATA/'pstar.npy',allow_pickle=False)
    assert x.shape==(1024,48) and q.shape==(1024,) and set(x.flat)=={0,1}
    with (DATA/'h_estimates.csv').open() as file:
        models = list(csv.DictReader(file))
    assert len(models)==20 and {(m['seed'],m['arm']) for m in models}=={
        (str(s),a) for s in (11,23,37,41,53) for a in ('00','10','01','11')}
    table=[['k','groups','singletons','empirical_min_mae','filter_mae','gru_beats_min','gru_beats_filter']]
    details=[['k','seed','arm','J','min_minus_J','filter_minus_J']]
    previous = 1.
    for k in WINDOWS:
        u = x[:,-k:]
        groups, singles, low = bound(u,q)
        pred = predict(u)
        err = np.mean(abs(pred-q))
        assert low<=previous+EPS and low<=err+EPS
        previous = low
        if k==1:
            for m in models: close(low,float(m['L_X']))
        if k==48:
            close(pred,q)
            close(low,0.)
        wins = wins_filter = 0
        for m in models:
            j = float(m['J'])
            wins += int(low-j>EPS)
            wins_filter += int(err-j>EPS)
            details.append([k,m['seed'],m['arm'],j,low-j,err-j])
        table.append([k,groups,singles,float(low),float(err),wins,wins_filter])
    write('windows.csv',table)
    write('comparisons.csv',details)
    print('OK')
if __name__=='__main__':
    main()
