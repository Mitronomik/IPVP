"""Reproduce the two limited-feedback policies from their own censored logs only."""
from learner import *
def main():
    for s in SEEDS:
        data=read(f'stream{s}')
        for arm in ARMS[:2]:
            z=read(arm+str(s))
            idx=np.flatnonzero(z['buy'])
            visible=dict(zip(idx,z['label'][idx]))
            assert np.isnan(z['label'][~z['buy']]).all()
            def observe(ix):return np.array([visible[int(k)] for k in ix])
            y=fit_online(s,arm,data['x'],data['coins'].ravel(),observe)
            for k in z:assert z[k].tobytes()==np.asarray(y[k]).tobytes(),(s,arm,k)
            print(s,arm,len(visible),'observations',len(z),'fields byte-identical',flush=True)
if __name__=='__main__':main()
