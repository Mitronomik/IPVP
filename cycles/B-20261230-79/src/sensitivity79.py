"""Exploratory closed-loop replay. Treat scores within 1e-12 of zero as ties."""
import pandas as pd
import decide79 as trial
from train79 import np,OUT,PANELS,STORE,read,sha,seal,RUNS,observe,sys
from score79 import evaluate,intervals


def tied(g,a,r):
    z = r+g*(a-r)
    return 2*(z[:,0]>1.e-12)+(z[:,1]>1.e-12)


def run(mode):
    trial.choose = tied
    models = [read(STORE/f'fit_{k}.zip')[1] for k in RUNS]
    const = float(read(STORE/'constant.zip')[1]['best'][0])
    rows,blocks,changes = [],[],[]
    for panel in PANELS:
        tape = read(STORE/f'{panel}_tape.zip')[1]
        data = {}
        for scene in trial.SCENES:
            env,_ = trial.world(scene,tape['u'].repeat(4,axis=2))
            path = STORE/f'{panel}_{scene}.zip'
            base,r = read(path)
            a = r['a'].copy()
            weights,cf = [],[]
            for i,name in enumerate(base['names']):
                if name in ('zero','archive','constant'):
                    m = dict(zero=0.,archive=1.,constant=const)[name]
                    tag = 'static'
                elif i>=56 or name.startswith('old78'):
                    continue
                else:
                    tag,k = name.rsplit('_',1)
                    m = trial.model(models[int(k)],'one' if tag=='common' else 'two')
                a[i],log = trial.simulate(m,env,tag)
                if log:
                    weights.append(log['g'])
                    cf.append(log['cf'])
                changes.append(dict(panel=panel,scene=scene,who=name,choices=a[i].size,
                                    changed=(a[i]!=r['a'][i]).sum()))
            _,loss,_ = observe(*env,a)
            data[scene] = (a,loss.sum(-1),np.array(weights)/65535,np.array(cf))
            # All actions can be restored by adding the stored delta to the frozen archive.
            seal(f'ties_{panel}_{scene}',dict(delta=a-r['a']),dict(parent=sha(path),tolerance=1.e-12),mode)
        for k in RUNS:
            row,block = evaluate(panel,k,data)
            rows.append(row)
            blocks.append(block)
    d = pd.DataFrame(changes)
    d.to_csv(OUT/'ties_changes.csv',index=False)
    c = pd.DataFrame(rows)
    c.to_csv(OUT/'ties_criteria.csv',index=False)
    b = intervals(pd.concat(blocks))
    b.to_csv(OUT/'ties_bootstrap.csv',index=False)
    print(c.groupby('panel')[list(c.columns[2:11])].sum().to_string())
    print(d.assign(tag=d.who.str.replace(r'_[0-7]$','',regex=True)).groupby('tag')[['choices','changed']].sum())
    print(b[b.metric.isin(['vs_zero','vs_common','vs_swap','vs_old78'])].to_string(index=False))


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    run(mode)
