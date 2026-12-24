"""Float64 implementation of recurrence, query, expected accuracy and decision rules.
No imports from learning, simulation or analysis code.
"""
from pathlib import Path
import numpy as np
import csv,zipfile,io
def arr(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def params(z,prefix,keys):return {k:arr(z,prefix+'/'+k).astype(float) for k in keys}
def sigmoid(x):return 1/(1+np.exp(-x))
def cell(m,h,u):
    mix,gate=np.split(sigmoid(np.hstack((u,h))@m['W']+m['b']),2,axis=1)
    proposed=np.tanh(np.hstack((u,gate*h))@m['U']+m['u'])
    return mix*h+(1-mix)*proposed
def percept(p):
    return np.stack((p*2-1,8*(np.maximum(p,1-p)-.9)),axis=-1)
def ask(m,h,q):
    sign=np.sign(q-.5)
    features=np.concatenate([np.repeat(percept(q)[:,None,:],3,1),
                             (sign[:,None]*[0,-1,1])[:,:,None]],-1)
    z=np.tanh((h@m['A'][:24])[:,None,None,:]+features[None]@m['A'][24:]+m['a'])
    return sigmoid((z@m['V']+m['v'])[...,0])

def weighted(q,reliability):
    # masses for conflict with initial answer true, false; agreement true, false
    w=np.array([.2*reliability,.8*(1-reliability),.8*reliability,.2*(1-reliability)])
    truth=np.array([1,0,1,0])
    x=q[:,:,[1,1,2,2]]
    return ((x>.5)==truth).mean((0,1))@w,((x-truth)**2).mean((0,1))@w

def check(row):
    g=int(row['seed']);worst=0.;flips=0
    with zipfile.ZipFile(f'artifacts/learn_{g}.zip') as z:
        net=params(z,'adapt/2000','WbUuAaVv')
        vision=params(z,'optics/480','AaVv')
        ids=arr(z,'image/x')
        optical=sigmoid((np.tanh(ids@vision['A']+vision['a'])@vision['V']+vision['v'])[:,0])
        assert abs(optical-arr(z,'image/forecast')).max()<1.e-6
        source=__import__('json').loads(z.read('metadata.json'))['source']
        with zipfile.ZipFile(Path('../B-20261224-09/artifacts')/source) as f:
            old=params(f,'brain/2200','WbUuPp')
            state=np.zeros((4,24))
            for _ in range(4):state=cell(old,state,np.eye(4,15))
            forecast=sigmoid(state@old['P']+old['p'])[:,:2]
            assert abs(forecast-arr(z,'base/forecast')).max()<1.e-6
    m={};risks=[];comp=[]
    with zipfile.ZipFile(f'artifacts/test_{g}.zip') as z:
        for name in ['H','M','same_outcomes','blank']:
            code=arr(z,'past/'+('alt' if name=='same_outcomes' else 'code'))
            h=np.zeros((code.shape[1],24))
            if name!='blank':
                outcome=arr(z,'past/'+('H' if name=='same_outcomes' else name)).astype(float)
                for q,y in zip(forecast[code,0],outcome):
                    h=cell(net,h,np.column_stack([percept(q),2*y-1]))
            worst=max(worst,abs(h-arr(z,name+'/state')).max())
            for task,p in [('old',forecast[:,0]),('opposite',forecast[:,1]),('images',optical)]:
                outputs=ask(net,h,p)
                ref=arr(z,name+'/'+task+'/p')
                worst=max(worst,abs(outputs-ref).max())
                flips+=int(((outputs>.5)!=arr(z,name+'/'+task+'/answer')).sum())
                selfp=np.where((p>.5)[None,:,None],outputs,1-outputs)
                for level,v in enumerate(np.split(selfp,2,1)):
                    m[name,task,level]=[v[:,:,0].mean(),(v[:,:,1]<.5).mean(),(v[:,:,2]>.5).mean()]
                    if task=='images':
                        if name in ('H','M'):
                            bad=int(name=='H')==level
                            risks.append(weighted(v,.5 if bad else .98))
                        if name=='blank':comp.extend([weighted(v,.5),weighted(v,.98)])
    assert worst<1.e-5 and flips==0,(g,worst,flips)
    a=np.mean(np.maximum(forecast[2:,0],1-forecast[2:,0]))>=.95
    for level in [0,1]:
        t=lambda k:m[k,'old',level][0]
        a=a and (t('M')-t('H'))*(2*level-1)>=.20 and (t('same_outcomes')-t('H'))*(2*level-1)>=.15
    def passed(task,threshold):
        for k in ['H','M']:
            for level in [0,1]:
                switch=m[k,task,level][1]
                if (switch if int(k=='H')==level else 1-switch)<threshold-1.e-10:return False
        return True
    b=passed('old',.75) and passed('opposite',.75) and np.mean([m[k,'old',level][2] for k in ('H','M') for level in [0,1]])>=.95
    accuracy,brier=np.mean(risks,0);gain=np.mean(comp,0)[1]-brier
    c=passed('images',.70) and accuracy>=.85 and accuracy-.74>=.08 and gain>=.01
    assert abs(float(row['image_accuracy'])-accuracy)<1.e-8 and abs(float(row['brier_gain'])-gain)<1.e-6
    assert [int(v) for v in (a,b,c,a and b and c)]==[int(row[k]) for k in ['A','B','C','joint']]
    print(g,'max_error',worst,'different_decisions',flips,'A B C',int(a),int(b),int(c))
if __name__=='__main__':
    for group in ('pilot','main'):
        with open(f'results/{group}-criteria.csv') as f:
            for row in csv.DictReader(f):check(row)
