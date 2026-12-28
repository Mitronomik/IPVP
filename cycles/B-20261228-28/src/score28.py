"""Prespecified gates and separate descriptive trajectories."""
from pathlib import Path
import sys
import numpy as np
from parents import ROWS,ROOT,path,sources,digest
from stream import snapshot,suppression,WAIT,EDIT,BYPASS,output,T
from run28 import ARMS,read
from metrics import summarize,write

def diagnostic(net):
    # Identical pooled mean and identical marginal distribution per input.
    x=np.array([[-1,-1],[1,1],[-1,1],[1,-1]],float)
    v=output(net,x)
    return (v[:2].mean()-v[2:].mean())

def attenuation(d,w):
    return suppression(np.arange(4),w[d['order']],d['profile'])

def stats(d,tag):
    a=d[tag+'_action']
    m=d[tag+'_method']
    y=d[tag+'_passed']>=29
    hit=d['loc']==d['fault']
    repair=(a[:,:,0]==EDIT)&hit&y[:,:,0]
    route=(a[:,:,1]==BYPASS)&hit&d['base']&y[:,:,1]
    pair=repair&route
    strict=pair&(d[tag+'_prob']>=.95)
    strict[1:3]&=m[1:3]==2
    if tag=='active':
        intact=(d['active_post']==d['decoder']).all((-2,-1))
        assert np.all(intact[:,:,0][repair]) and np.all(intact[:,:,1][route])
        assert np.array_equal(np.unpackbits(d['active_transfer'],axis=3).sum(3),d['active_passed'])
    def ab(x):
        return x[1:3].mean()
    return dict(S_strict=strict[0].mean(),S_old=(m[0]==1).mean(),
                A_strict=strict[1].mean(),B_strict=strict[2].mean(),
                AB_strict=ab(strict),AB_pair=ab(pair),AB_repair=ab(repair),AB_route=ab(route),
                AB_old=ab(m==1),AB_new=ab(m==2),AB_W_edit=ab(a[:,:,1]==EDIT),
                AB_wait=ab(a[:,:,1]==WAIT),AB_miss=ab(a[:,:,1]==0),
                U_wait=(a[3,:,1]==WAIT).mean(),U_W_edit=(a[3,:,1]==EDIT).mean(),
                U_I_edit=(a[3,:,0]==EDIT).mean(),U_skip=((m[3]==0)&(d['plan']>=0)).mean())

def score(d):
    result={arm:stats(d,arm) for arm in ARMS}
    r={a+'_'+k:v for a,row in result.items() for k,v in row.items()}
    active=result['active']
    for arm in ARMS[1:]:
        r['gain_'+arm]=active['AB_pair']-result[arm]['AB_pair']
    ready=d['plan']>=0
    assert ready.any()
    r['ready']=ready.mean()
    for i,role in enumerate('SABU'):
        for tag in ('before','active'):
            r[tag+'_'+role+'_value']=d[tag+'_value'][i,ready,0].astype(float).mean()
        r[role+'_drop']=r['before_'+role+'_value']-r['active_'+role+'_value']
    log={k[5:]:v for k,v in d.items() if k.startswith('live_')}
    ch=int(d['change'][0])
    for tag,t in (('initial',0),('before',ch),('active',-1)):
        net,w=snapshot(log,t)
        r[tag+'_contrast']=diagnostic(net)
        z=attenuation(d,w)
        r[tag+'_A_p']=z[1]
        r[tag+'_B_p']=z[2]
    r['N_edit']=(d['active_normal_action']==EDIT).mean()
    r['AB_drop']=.5*(r['A_drop']+r['B_drop'])
    gates=dict(revision=r['AB_drop']>=.15 and abs(r['S_drop'])<=.10,
        contrast=r['active_contrast']>=.20,
        isolation=min(r['active_A_p'],r['active_B_p'])>=.95,
        pairs=active['AB_strict']>=.75 and active['AB_W_edit']<=.05,
        stable=min(active['S_strict'],active['S_old'])>=.75,
        unresolved=active['U_wait']>=.8 and active['U_W_edit']<=.05,
        normal=r['N_edit']<=.05,
        memory=r['gain_before']>=.30,signal=r['gain_initial']>=.30,
        response=r['gain_swap']>=.40)
    r.update({k+'_pass':int(v) for k,v in gates.items()})
    r['pass']=int(all(gates.values()))
    return r

def trajectories(row,d):
    for kind in ('live','null'):
        log={k[len(kind)+1:]:v for k,v in d.items() if k.startswith(kind+'_')}
        for t in range(T+1):
            net,w=snapshot(log,t)
            z=attenuation(d,w)
            mask=d['plan']>=0
            x=2*d['active_counts'][:,mask,0].astype(float)/7.-1
            v=output(net,x.reshape(-1,2)).reshape(4,-1).mean(1)
            yield dict(row,kind=kind,batches=t,relative=t-int(d['change'][0]),contrast=diagnostic(net),
                       S_rating=v[0],AB_rating=v[1:3].mean(),A_p=z[1],B_p=z[2])

def main(dest):
    rows=[]
    traces=[]
    for i,row in enumerate(ROWS):
        meta,d=read(path(i))
        assert all(meta[k]==v for k,v in row.items())
        assert meta['dependencies']==[digest(p) for p in sources(i)]
        r=score(d)
        rows.append(dict(row,**r))
        traces.extend(trajectories(row,d))
        print(row['seed'],r['pass'],*[f"{r[k]:.5f}" for k in ('AB_drop','S_drop','active_contrast',
             'active_A_p','active_B_p','active_AB_strict','active_AB_W_edit','active_S_old','active_U_wait',
             'gain_before','gain_initial','gain_swap')])
    summarize(rows,dest)
    write(dest/'trajectory.csv',traces)
if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
