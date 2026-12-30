from learner import *
def train():
    data=[read(f'trainingMarket{b}') for b in range(1001,1013)]
    for i,s in enumerate(SEEDS):
        x=np.concatenate([q['x'][i] for q in data],axis=1)
        y=np.concatenate([q['y'][i] for q in data],axis=2)
        orient,ids,coins=schedule(s,576)
        t=np.repeat(np.arange(8),576)
        c=orient[t,ids.ravel()]
        X=x[c,ids.ravel()]
        payment=y[t,c,ids.ravel()]
        save(f'stream{s}',x=X,orientation=orient,panels=ids,coins=coins)
        save(f'Init{s}',**initial(s,X))
        for arm in ARMS:
            z=fit_online(s,arm,X,coins.ravel(),lambda ix:payment[ix])
            save(arm+str(s),**z)
            print(s,arm,z['buy'].sum(),np.isfinite(z['label']).sum(),z['steps'],flush=True)
if __name__=='__main__':train()
