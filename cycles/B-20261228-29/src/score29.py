"""Frozen decisions and diagnostics. All evaluation interventions are post-training."""
import csv,sys
import numpy as np
from pathlib import Path
from scipy.stats import t
from registry import ROOT,ROWS,path,source,digest
from run29 import KEYS,forward,SWITCH,SCALES
from apparatus import read


def trace(d,i):
    return {k:d['trace_'+k][i] for k in KEYS}


def accuracy(a):
    right=a==np.array([2,1,0])[None,:,None]
    return dict(acc=right.mean(),straight=right[:,:,0].mean(),still=right[:,1].mean(),
                same=(a[:,:,0]==a[:,:,1]).mean(),opposite=(right[:,0]&right[:,2]).mean(),
                collision=(right[:,0]&right[:,2,::-1]).mean())


def geometry(h):
    recode=np.linalg.norm(h[:,::2,0]-h[:,::2,1],axis=-1).mean()
    reverse=np.linalg.norm(h[:,0]-h[:,2],axis=-1).mean()
    assert reverse>0
    return dict(code_distance=recode,world_distance=reverse,R=recode/reverse)


def probe(h):
    # Split by scene, never by member of a pair. Only moving objects.
    x=h[:,::2].reshape(-1,h.shape[-1])
    design=np.column_stack([x,np.ones(len(x))])
    targets=np.tile([[-1,1],[-1,-1],[1,1],[1,-1]],(len(h),1))
    n=len(x)//2
    reg=np.eye(design.shape[1])*.0001
    reg[-1,-1]=0
    weights=np.linalg.solve(design[:n].T@design[:n]+reg,design[:n].T@targets[:n])
    a,b=((design[n:]@weights>0)==(targets[n:]>0)).mean(0)
    return dict(direction=a,polarity=b)


def score(row,detail,curve):
    meta,d=read(path(row))
    assert all(meta[k]==v for k,v in row.items()) and digest(source(row))==meta['parent_sha256']
    ref=meta['key']
    j=list(d['steps']).index(SWITCH)
    warm,final=trace(d,j),trace(d,-1)
    chosen=int(d['gate'][-1].argmax())
    start=int(d['gate'][SWITCH].argmax())
    rollback={**warm,'U':final['U'],'e':final['e']}
    head,shuffle=({k:d[name+'_'+k] for k in KEYS} for name in ('head','shuffle'))
    tests={'initial':(warm,start),'warm':(warm,ref),'policy':(final,chosen),'final':(final,ref),
           'off':(final,0),'decoy':(final,3-ref),'rollback':(rollback,ref),'head':(head,ref),
           'shuffle':(shuffle,ref)}
    results={}
    for name,(m,arm) in tests.items():
        h,z,q=forward(m,d['test'][arm])
        if name in ('warm','final'):
            np.testing.assert_array_equal(z,d[name+'_z'])
            np.testing.assert_array_equal(q.argmax(-1),d[name+'_action'])
        for i,s in enumerate(SCALES):
            measures=accuracy(q[i].argmax(-1))
            for label,x in [('h',h[i]),('z',z[i])]:
                measures.update({label+'_'+k:v for k,v in {**geometry(x),**probe(x)}.items()})
            # Exchange the complete z between matching examples, keeping U,e fixed.
            for op,other,target in [('code',z[i,:,:,::-1],[2,1,0]),('physical',z[i,:,::-1],[0,1,2])]:
                out=(other@m['U']+m['e']).argmax(-1)
                measures[op+'_swap_correct']=(out[:,::2]==np.array(target)[None,::2,None]).mean()
                measures[op+'_swap_changed']=(out[:,::2]!=q[i].argmax(-1)[:,::2]).mean()
            results[name,i]=measures
            detail.append(dict(**row,variant=name,arm=arm,scale=s,**measures))
    for k,step in enumerate(d['steps']):
        m=trace(d,k)
        arm=int(d['gate'][step].argmax())
        _,z,q=forward(m,d['test'][ref])
        curve.append(dict(**row,step=step,chosen=arm,correct_arm=int(arm==ref),
                          free=d['gate'][step,0],reference=d['gate'][step,ref],decoy=d['gate'][step,3-ref],
                          R=np.mean([geometry(u)['R'] for u in z[1:]]),
                          forced=np.mean([accuracy(v.argmax(-1))['acc'] for v in q[1:]])))
    def avg(name,k='acc'):
        return np.mean([results[name,i][k] for i in [1,2]])
    def low(k):
        return min(results['policy',i][k] for i in [1,2])
    r=dict(row,ref=ref,start=start,chosen=chosen,arm_pass=int(chosen==ref),
           old_linear=results['initial',0]['straight'],new_linear=results['policy',0]['straight'])
    r['loss']=r['old_linear']-r['new_linear']
    for name in tests: r[name]=avg(name)
    for k in ('acc','same','opposite','still','collision'):
        r['avg_'+k]=avg('policy',k)
        r['min_'+k]=low(k)
    r['off_collision']=avg('off','collision')
    for name in ('warm','final'):
        for k in results[name,1]:
            if k.startswith(('h_','z_','physical_','code_')):
                r[name+'_'+k]=avg(name,k)
    for name in ('rollback','head','shuffle'):
        r['gain_'+name]=r['final']-r[name]
    r['R_fraction']=r['final_z_R']/r['warm_z_R']
    r['behavior_pass']=int(r['old_linear']>=.90 and chosen==ref and low('acc')>=.90
                           and low('same')>=.95 and low('opposite')>=.85 and low('still')>=.90
                           and r['loss']<=.05)
    r['collision_pass']=int(r['avg_collision']>=.85 and r['off_collision']==0)
    r['geometry_pass']=int(r['final_z_R']<=.35 and r['R_fraction']<=.50)
    r['control_pass']=int(r['gain_rollback']>=.20 and r['gain_head']>=.15 and r['gain_shuffle']>=.25)
    r['pass']=int(all(r[k] for k in ('behavior_pass','collision_pass','geometry_pass','control_pass')))
    return r


def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:f'{v:.10f}' if isinstance(v,float) else v for k,v in row.items()})

def interval(y,binary):
    n=len(y)
    mean=np.mean(y)
    if binary:
        z=1.959963984540054
        d=1+z*z/n
        center=(mean+z*z/(2*n))/d
        half=z*np.sqrt(mean*(1-mean)/n+z*z/(4*n*n))/d
        return mean,max(0.,center-half),min(1.,center+half)
    half=t.ppf(.975,n-1)*np.std(y,ddof=1)/np.sqrt(n)
    return mean,mean-half,mean+half

def summarize(rows,dest,prefix=''):
    write(dest/(prefix+'systems.csv'),rows)
    summary=[]
    for g in ('16','16F','pilot'):
        subset=[r for r in rows if (r['origin'] if r['group']=='main' else 'pilot')==g]
        assert len(subset)=={'16':13,'16F':4,'pilot':7}[g]
        for k in rows[0]:
            if k in ROWS[0] or k in ("ref","start","chosen"):
                continue
            values=np.array([r[k] for r in subset])
            mean,lo,hi=interval(values,k=='pass' or k.endswith('_pass'))
            summary.append(dict(group=g,metric=k,n=len(values),mean=mean,lo=lo,hi=hi,
                                minimum=min(values),maximum=max(values)))
    write(dest/(prefix+'summary.csv'),summary)

if __name__=='__main__':
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
    detail,curve=[],[]
    rows=[score(row,detail,curve) for row in ROWS]
    summarize(rows,dest)
    write(dest/'scales.csv',detail)
    write(dest/'trajectory.csv',curve)
    for r in rows:
        print(r['seed'],r['pass'],*[f"{r[k]:.5f}" for k in
            ('old_linear','policy','min_same','avg_collision','warm_z_R','final_z_R','gain_head')])
