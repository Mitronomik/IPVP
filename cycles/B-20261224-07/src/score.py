"""Assess hidden angles only after all choices. Confidence intervals cluster by initializer."""
from world import *
from scipy.stats import norm,t
import csv

def table(dest,name,rows):
    with open(dest/(name+'.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def acc(p,y):
    # Half a correct answer for an exact probability tie.
    return ((p>.5)==y)*1.*(p!=.5)+.5*(p==.5)
def evaluate(mem,h,env,log):
    mask=~env['noise']
    angles=env['angles']
    opposite=angles^2
    given=env['ab']^(angles//2)
    truth=1-given
    pred=mem.predict(h).astype(float)
    ref=np.take_along_axis(pred,angles,2)
    p=np.take_along_axis(pred,opposite,2)
    hit=acc(p,truth)
    scores=hit[mask].mean()
    read=np.zeros((W,A,2),bool)
    visits=np.zeros((W,A),int)
    for act,obs in log.transpose(0,2,1):
        m=np.flatnonzero(act);u=act[m]-1
        visits[m,u]+=1
        read[m,u,obs[m]%2]=True
    assert np.array_equal(angles%2,np.broadcast_to(np.arange(2),(W,A,2)))
    k=(read&mask[:,:,None]).sum((1,2))
    valid=read[mask]
    return dict(accuracy=scores,brier=np.square(p-truth)[mask].mean(),visible_accuracy=acc(ref,given)[mask].mean(),
        reverse_world=acc(p,given)[mask].mean(),noise_distance=np.abs(pred[~mask]-.5).mean(),
        stable_distance=np.abs(p[mask]-.5).mean(),readings=visits.sum()/W,skips=T-visits.sum()/W,
        noise_readings=visits[~mask].sum()/W,properties=k.mean(),oracle_expected=.5+k.mean()/16,
        exposed_accuracy=hit[mask][valid].mean() if valid.any() else None,
        unseen_axis_accuracy=hit[mask][~valid].mean() if not valid.all() else None)

def panel_score(ix,z,prefix):
    read=lambda k:array(z,'panel/'+k)
    dest=read('address')
    base=read(prefix+'/base');swap=read(prefix+'/swap')
    fresh=read(prefix+'/fresh');repeat=read(prefix+'/repeat')
    missing=dest[:,0]+1;known=dest[:,1]+1;noise=dest[:,3]+1
    return dict(index=ix,method=prefix,new=(base==missing).mean(),known=((base==known)|(base==dest[:,2]+1)).mean(),
        noise=(base==noise).mean(),skip=(base==0).mean(),moved=(swap==known).mean(),
        fresh=(fresh==missing).mean(),repeat=(repeat==missing).mean(),
        drop=(repeat==missing).mean()-(fresh==missing).mean(),same_to_moved=((base==missing)&(swap==known)).mean())

def ci(x):
    x=np.array(x,float);assert len(x)==16
    rad=x.std(ddof=1)*t.ppf(.975,15)/4
    return dict(mean=x.mean(),lo=x.mean()-rad,hi=x.mean()+rad,positive=int((x>1e-12).sum()),negative=int((x< -1e-12).sum()))
def wilson(x):
    p=x/16;z=norm.ppf(.975);rad=z*np.sqrt(p*(1-p)/16+z*z/1024)
    return dict(count=x,lower=max(0.,(p+z*z/32-rad)/(1+z*z/16)),upper=min(1.,(p+z*z/32+rad)/(1+z*z/16)))
def aggregate(rows):
    out=[]
    for name in dict.fromkeys(r['method'] for r in rows):
        sub=[r for r in rows if r['method']==name]
        assert len(sub)==16
        avg={}
        for k in rows[0]:
            if k in ['index','method']:continue
            u=[r[k] for r in sub if r[k] is not None]
            avg[k]=np.mean(u) if u else None
        out.append(dict(method=name,**avg))
    return out

def run(root=Path('artifacts'),dest=Path('results')):
    metrics=[];panels=[];cases=[];run_info=[];curves=[]
    for i in range(16):
        seed=7100000+101*i
        path=root/f'train_{seed}.zip'
        mem,_,_=models(path,seed)
        with zipfile.ZipFile(path) as z:
            meta=json.loads(z.read('metadata.json'))
            m_loss=array(z,'loss_m')
            metadata=dict(index=i,seed=seed,train_seconds=meta['runtime'],
                first100=m_loss[:100].mean(),last100=m_loss[-100:].mean())
        with zipfile.ZipFile(root/f'life_{seed}.zip') as z:
            meta=json.loads(z.read('metadata.json'))
            run_info.append(dict(**metadata,life_seconds=meta['runtime'],world=meta['world'],panel=meta['panel'],status=meta['status']))
            r=lambda k:array(z,k)
            env={k:r('env/'+k) for k in ['noise','angles','ab']}
            log=r('active/log');h=r('active/final')
            assert np.array_equal(r('predicted'),mem.predict(h))
            measures={}
            for method in METHODS+['reset','other','last','yoked']:
                if method in METHODS:s=r(method+'/final');tape=r(method+'/log')
                else:
                    tape=log
                    if method=='reset':s=np.zeros_like(h)
                    if method=='other':s=np.roll(h,1,axis=0)
                    if method=='last':s=r('last')
                    if method=='yoked':s=passive_copy(mem,tape)
                measures[method]=evaluate(mem,s,env,tape)
                metrics.append(dict(index=i,method=method,**measures[method]))
            assert measures['yoked']==measures['active']
            for name in ['active','random','balanced','uncertain','initial']:
                tape=r(name+'/log')
                for num in (0,1,2,4,6,8,12,16):
                    s=passive_copy(mem,tape[:num])
                    e=evaluate(mem,s,env,tape[:num])
                    curves.append(dict(index=i,method=name,slots=num,accuracy=e['accuracy'],brier=e['brier'],properties=e['properties'],
                          noise_readings=e['noise_readings'],readings=e['readings']))
            for name,pre,match in [('active','active','matched'),('initial','initial_head','matched_initial')]:
                panel=panel_score(i,z,pre)
                panels.append(panel)
                a=measures[name]['accuracy']
                if name=='active':
                    last=measures['last']['accuracy'];other=measures['other']['accuracy']
                else:
                    tape=r('initial/log')
                    last=evaluate(mem,passive_copy(mem,tape,True),env,tape)['accuracy']
                    other=evaluate(mem,np.roll(r('initial/final'),1,axis=0),env,tape)['accuracy']
                gaps=dict(over_reset=a-measures['reset']['accuracy'],over_other=a-other,over_last=a-last,
                    over_matched=a-measures[match]['accuracy'],over_balanced=a-measures['balanced']['accuracy'],
                    over_random=a-measures['random']['accuracy'],over_uncertain=a-measures['uncertain']['accuracy'])
                M=a>=.80 and gaps['over_reset']>=.20 and gaps['over_other']>=.20 and gaps['over_last']>=.05
                E=panel['new']>=.60 and panel['noise']<=.20 and panel['moved']>=.60 and panel['drop']>=.25 and gaps['over_matched']>=.03
                cases.append(dict(index=i,method=name,accuracy=a,**gaps,M=int(M),E=int(E),joint=int(M and E)))
    for k,data in [('runs',run_info),('individual',metrics),('averages',aggregate(metrics)),('panel',panels),
                   ('panel-averages',aggregate(panels)),('criteria',cases),('trajectory',curves)]:
        table(dest,k,data)
    result={};differences=[]
    for name in ['active','initial']:
        sub=[r for r in cases if r['method']==name]
        result[name]={k:wilson(sum(r[k] for r in sub)) for k in ['M','E','joint']}
        result[name]['pass']=result[name]['joint']['count']>=12
        for key in [k for k in cases[0] if k.startswith('over_')]:
            differences.append(dict(method=name,contrast=key,**ci([r[key] for r in sub])))
    table(dest,'contrasts',differences)
    (dest/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':run()
