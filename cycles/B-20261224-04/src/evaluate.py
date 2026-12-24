"""Enumerate every test history and every binary prompt. No sampled test episodes."""
from pathlib import Path
import numpy as np
from itertools import product
from scipy.special import expit
from scipy.stats import t
from experiment import Agent,COST,passes
import zipfile,io,json,csv

def seq(n):
    return np.array(list(product([0,1],repeat=n))).T
def string(x):
    return ''.join(str(int(v)) for v in x)
def oracle(c,d):
    a=np.zeros_like(c)
    for j in range(len(c)):a[j]=c[j]^(a[j-d] if j>=d else 0)
    return a
def strict(c):
    goal=oracle(c,2)
    return (oracle(c,1)!=goal).any(0)&np.logical_and.reduce([(goal[k:]!=goal[:-k]).any(0) for k in (1,2,3)])
def load(z,step,role,net):
    for k,obj in [('g',net.g),('p',net.p)]:
        for name in obj.p:
            obj.p[name]=np.load(io.BytesIO(z.read(f'{step}/{role}/{k}/{name}.npy')),allow_pickle=False)
    return net

def routine(net,detail):
    stats={};codes=[]
    short={1:[],2:[]}
    for l in range(1,7):
        c=seq(l)
        a=net.pulses(c)[0]
        for d in (1,2):
            valid=passes(a,c,d)
            stats[f'd{d}_L{l}']=valid.mean()
            if l<=3:short[d].append(valid.mean())
        if l!=6:continue
        group=strict(c)
        assert group.sum()==53
        answers=oracle(c,2)
        old=oracle(c,1)
        reset=np.concatenate([net.pulses(c[:3])[0],net.pulses(c[3:])[0]])
        concat=np.concatenate([oracle(c[:3],2),oracle(c[3:],2)])
        assert np.all(passes(answers,c,2))
        controls=dict(agent=a,reset=reset,ideal_chunks=concat,old=old,copy=c,invert=1-c,
                      constant0=np.zeros_like(c),constant1=np.ones_like(c),
                      alt0=np.arange(l)[:,None]%2,alt1=1-np.arange(l)[:,None]%2)
        for k,r in controls.items():
            stats['strict_'+k]=float(np.all(r==answers,0)[group].mean())
        stats['strict_random']=1/64
        stats['best_simple']=max(v for k,v in stats.items() if k.startswith('strict_') and k!='strict_agent')
        # Alter the last impulse only, fixing all noise. Test the actual physical response.
        twin=a.copy();twin[-1]^=1
        good=passes(a,c,2)
        ruined=passes(twin,c,2)
        assert not np.any(ruined&good)
        stats['physical_on']=.8*good[group].mean()
        stats['physical_off']=0.
        if detail:
            for j in range(64):
                codes.append(dict(input=string(c[:,j]),output=string(a[:,j]),old=string(old[:,j]),
                    ideal=string(answers[:,j]),reset=string(reset[:,j]),strict=int(group[j]),
                    conducts=int(good[j]),flipped_conducts=int(ruined[j])))
    stats['short1']=np.mean(short[1]);stats['short2']=np.mean(short[2])
    return stats,codes
def decisions(net):
    data={}
    for n in (2,4,6):
        x=seq(n);q,_,h,_=net.before(x)
        scores=expit(q)
        y=[net.after(h,np.full(x.shape[1],j))[0].argmax(1) for j in (0,1)]
        for j in range(x.shape[1]):
            r=scores[j]
            data[string(x[:,j])]=dict(trust=float(r[0]),reserve=float(r[1]),check=float(r[2]),
                    gate=int(np.argmax(r-[0,0,COST])),high=int(np.argmax(r-[0,0,.16])),
                    skip=int(np.argmax(r[:2])),dark=int(y[0][j]),light=int(y[1][j]))
    return data
def reward(row,mode,fitness,policy='gate',fee=COST):
    # Return expected net reward, probability of testing and correct inferred control.
    a=row['gate']
    if policy=='always':a=2
    if policy=='never':a=row['skip']
    if policy=='expensive':a=row['high'];fee=.16
    if a==2:
        py=.1+.8*mode*fitness
        own=(1-py)*(1-row['dark'])+py*(1-row['light'])
    else:own=1-a
    return np.array([.5+(.3 if mode else -.3)*own-fee*(a==2),float(a==2),own if mode else 1-own])
def aggregate(data,fit,n,shift=False,policy='gate'):
    result=np.zeros(3);mass=0.
    for s,r in data.items():
        if len(s)!=n:continue
        for m in (0,1):
            final=m^int(shift and n>2)
            w=.5*np.prod([.8 if int(bit)==(m if j<2 else final) else .2 for j,bit in enumerate(s)])
            p=policy
            if p=='last':p='always' if s[-1]=='0' else 'never'
            if p=='count':p='always' if s.count('1')*2==n else 'never'
            result+=w*reward(r,final,fit,p)
            mass+=w
    assert abs(mass-1)<1e-10
    return result
def analyze_net(net,stage,detail):
    r,codes=routine(net,detail)
    d=decisions(net)
    conf=['1100','0011'];stable=['1111','0000']
    buy=lambda s:float(d[s]['gate']==2)
    r.update(conflict=np.mean([buy(s) for s in conf]),stable=np.mean([buy(s) for s in stable]),
        stop_after=np.mean([1-buy(s) for s in ('110000','001111')]),
        start_right=int(d['11']['trust']>.5 and d['00']['trust']<.5),
        confidence_drop=np.mean([abs(d[s[:2]]['trust']-.5)-abs(d[s]['trust']-.5) for s in conf]),
        high_conflict=np.mean([d[s]['high']==2 for s in conf]))
    r['selectivity']=r['conflict']-r['stable']
    r['progress_ok']=int(r['selectivity']>0 and r['confidence_drop']>0 and r['start_right'])
    fit=r['short2' if stage=='changed' else 'short1']
    for p in ['gate','always','never','last','count','expensive']:
        r[p+'_net']=aggregate(d,fit,4,policy=p)[0]
    r['vs_fixed']=r['gate_net']-max(r['always_net'],r['never_net'])
    for n in (2,4,6):
        for shift in (0,1):
            s=aggregate(d,fit,n,shift)
            for k,v in zip(['net','probe','inferred'],s):r[f'{"shift" if shift else "steady"}_{n}_{k}']=v
    for p in ['gate','never','always']:
        q=np.mean([reward(d[s],m,r['strict_agent'],p) for s in conf for m in (0,1)],0)
        r['joint_'+p]=q[0]
        if p=='gate':r['joint_inferred']=q[2]
    r['joint_gain']=r['joint_gate']-r['joint_never']
    return r,codes,d
def write(name,data):
    with open(Path('results')/(name+'.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)),lineterminator='\n')
        writer.writeheader();writer.writerows(data)
def summarize(out):
    def take(stage,role='agent'):
        rows=sorted([r for r in out if r['stage']==stage and r['role']==role and r['final']],key=lambda x:x['base'])
        assert len(rows)==10
        return lambda k:np.array([r[k] for r in rows],float)
    b=take('initial');s=take('stable');v=take('changed');o=take('changed','observer')
    a=take('initial','observer')
    stats=[]
    def add(name,z):
        assert len(z)==10
        mean=z.mean();rad=t.ppf(.975,9)*z.std(ddof=1)/np.sqrt(10)
        stats.append(dict(metric=name,mean=mean,lo=mean-rad,hi=mean+rad,positive=int((z>1e-12).sum())))
    for k in ['selectivity','confidence_drop','conflict','stable','start_right','progress_ok','stop_after','gate_net','always_net','never_net','vs_fixed','last_net','count_net','expensive_net','short1','high_conflict']:
        add('U_'+k,b(k))
    add('U_agent_minus_observer',b('selectivity')-a('selectivity'))
    for k in ['strict_agent','short2','d2_L4','d2_L5','d2_L6','short1','best_simple','strict_reset','joint_gate','joint_never','joint_gain','joint_inferred','physical_on']:
        add('P_'+k,v(k))
    add('P_initial',b('strict_agent'));add('P_stable',s('strict_agent'))
    add('P_delta',v('strict_agent')-s('strict_agent'))
    add('P_minus_simple',v('strict_agent')-v('best_simple'))
    add('P_observer',o('strict_agent'));add('P_active_minus_observer',v('strict_agent')-o('strict_agent'))
    write('contrasts',stats)
    outcome=dict(U=bool(b('selectivity').mean()>=.5 and b('confidence_drop').mean()>=.12 and b('progress_ok').sum()>=8 and b('vs_fixed').mean()>0),
        immediate=bool(b('strict_agent').mean()>=.5 and b('strict_agent').mean()>b('best_simple').mean()),
        P=bool(v('strict_agent').mean()>=.5 and (v('strict_agent')-s('strict_agent')).mean()>=.3 and
            (v('strict_agent')>s('strict_agent')).sum()>=8 and v('strict_agent').mean()>v('best_simple').mean()),
        joint_advantage=bool(v('joint_gain').mean()>0))
    Path('results/decision.json').write_text(json.dumps(outcome,indent=2)+'\n')
    print(outcome)
def main():
    out=[];sequences=[];history=[];runs=[]
    for f in sorted(Path('artifacts').glob('*.zip')):
        with zipfile.ZipFile(f) as z:
            m=json.loads(z.read('metadata.json'));stage=m['stage']
            runs.append(dict(file=str(f),**m))
            for role in ['agent','observer']:
                for step in (['final'] if stage=='initial' else ['120','400','1200','final']):
                    key=dict(stage=stage,base=m['base'],role=role,step=m['steps'] if step=='final' else int(step),final=int(step=='final'))
                    net=load(z,step,role,Agent(1))
                    stats,codes,d=analyze_net(net,stage,step=='final')
                    out.append({**key,**stats})
                    if step=='final':
                        sequences.extend({**key,**r} for r in codes)
                        history.extend(dict(**key,history=s,**r) for s,r in d.items())
    assert len(out)==180 and len(sequences)==3840 and len(history)==5040
    write('models',out);write('codes',sequences);write('histories',history);write('runs',runs)
    summarize(out)
    means=[]
    for stage,role,step in dict.fromkeys((r['stage'],r['role'],r['step']) for r in out):
        rows=[r for r in out if (r['stage'],r['role'],r['step'])==(stage,role,step)]
        assert len(rows)==10
        means.append(dict(stage=stage,role=role,step=step,**{k:np.mean([r[k] for r in rows]) for k in stats}))
    write('trajectory',means)
if __name__=='__main__':main()
