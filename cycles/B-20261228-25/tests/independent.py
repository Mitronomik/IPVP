"""Recompute the evidence without importing the simulator or the agent."""
from pathlib import Path
import numpy as np
import csv,io,zipfile,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
GRID=np.arange(-12,13)/25.
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def unpack(path):
    with zipfile.ZipFile(path) as z:
        assert not z.testzip()
        return json.loads(z.read('metadata.json')),{k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False)
            for k in z.namelist() if k.endswith('.npy')}

def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2.e-10)

def net(d,tag,x):
    def w(k):
        return d[tag+'_'+k]
    return np.tanh(x@w('w')+w('b'))@w('v')+w('a')[0]

def get_arms(d):
    return [k[:-6] for k in d if k.endswith('_route')]

def reconstruct(d,learned,metrics):
    f=np.tile(np.arange(7),128)
    i=np.arange(len(f))//7
    r=np.arange(len(f))
    key=d['key'][i].astype(int)
    amp=d['amp'][i]/100.
    equal(d['fault'],f)
    raw=(f!=6)*amp
    history=raw[:,None]+d['alarm_noise'][i]/100.
    equal(history.mean(1),d['alarm'])
    equal(np.sort(d['kind'],1),np.tile(np.arange(6),(128,1)))
    # Exactly the same alarm and decision within each of the six anomalous worlds.
    for k in ['alarm','active_route']:
        assert (d[k].reshape(-1,7)[:,:6]==d[k].reshape(-1,7)[:,:1]).all()
    col=np.stack([r*0,r*0+1,key+2,r*0+10,r*0+11],axis=1)
    true=np.tile(d['base'],(len(f),1))
    true[:,0]-=amp*(f==0)
    true[:,1]-=amp*(f==1)
    start=np.tile(d['base'],(len(f),1))
    internal=np.isin(f,[2,3,4])
    start[r,col[r,f.clip(max=4)]]+=internal*amp
    equal(start,d['pre'])
    fresh=d['fresh'][i]/10.
    archive=d['archive'][i]/10.
    # Work in the five input directions. Memory edits apply only to the current key.
    for j in [0,1,2,3,4]:
        archive[f==j,:,j]=0
    def loss(x,weights):
        delta=(weights-true)[r[:,None],col]
        return ((x*delta[:,None]).sum(2)**2).mean(1)
    before=loss(fresh,start)
    for arm in get_arms(d):
        loc=d[arm+'_loc']
        route=d[arm+'_route']
        step=d[arm+'_step']
        remembered=d[arm+'_state']
        current=start.copy()
        if arm=='weak':
            current=(current+d['base'])/2
        expected=current.copy()
        expected[r,col[r,loc.clip(max=4)]]+=np.where(loc<5,step,0.)
        expected[:,11]=np.clip(expected[:,11],0.,1.)
        equal(expected,remembered)
        for k in range(8):
            assert (remembered[key!=k,k+2]==d['base'][k+2]).all()
        post=loss(fresh,remembered)
        old=loss(archive,remembered)
        baseline=loss(fresh,current)
        clean=(loc==f)&(f<5)&(post<=.1*baseline)&(old<=.0001)
        good=(route!=6)&(d['kind'][i,route.clip(max=5)]==0)&(arm!='lost')
        equal(post[internal].mean(),float(metrics[arm+'_after']))
        equal(clean[internal].mean(),float(metrics[arm+'_clean']))
        equal((clean&good)[internal].mean(),float(metrics[arm+'_success']))
        if arm=='active':
            for j,k in enumerate('WSMPC'):
                equal((clean&good)[f==j].mean(),float(metrics[k+'_success']))
            equal((loc[f==5]<5).mean(),float(metrics['B_changed']))
            equal((route[f==6]<6).mean(),float(metrics['N_audit']))
    route=d['active_route']
    method=route.clip(max=5)
    role=d['kind'][i,method]
    tr=d['cal'][i]/100.
    error=d['err'][i,method]/100.
    disp=(start-true)[r[:,None],col]
    if learned:
        equal(d['history']/100.,history)
        code=.5*np.tanh(d['theta'][0,:40].reshape(8,5))
        decoder=d['theta'][0,40:].reshape(8,5)
        signal=(disp@code.T).round(10)*(role==0)[:,None]+error
        x=np.concatenate([np.repeat(history[:,None],6,1)/.30,tr/.20],2)
        q=net(d,'auditor',x)/10.-.012
        out=signal@decoder
        loc=np.abs(out).argmax(1)
        size=out[r,loc]
        step=GRID[np.abs(GRID[None,:]-size[:,None]).argmin(1)]
        loc[(size**2<=.004)|(route==6)]=5
        step[loc==5]=0.
    else:
        code=d['code'][i,method]
        signal=(.5*(disp[:,None,:]*code).sum(2)).round(10)*(role<1)[:,None]+error
        signal[role==2]=(.5*(disp[role==2,None,:]*code[role==2]).sum(2)).round(10)+error[role==2]
        signal[role==3]=(.5*(disp[role==3,None,:]*code[role==3]).sum(2)).round(10)+error[role==3]
        c=d['code'].astype(float)
        j,k=np.triu_indices(5,1)
        collision=np.abs((c[:,:,:,j]*c[:,:,:,k]).mean(2)).mean(2)[i]
        flow=(tr/.20)**2
        x=np.stack([np.broadcast_to(abs(d['alarm'][:,None])/.30,collision.shape),flow.mean(2),collision],2)
        q=net(d,'auditor',x)/10.-.012
        proj=(signal[:,:,None]*code).sum(1)/4.
        candidates=[]
        for j in range(5):
            feature=np.stack([d['alarm']/.30,flow[r,method].mean(1),collision[r,method],proj[:,j]/.30],1)
            raw=np.concatenate([np.broadcast_to(feature[:,None,:],(len(r),25,4)),
                                np.broadcast_to(GRID[None,:,None]/.30,(len(r),25,1))],2)
            v=net(d,'fixer',raw)/10.
            v=v-v[:,12:13]-.004
            v[:,12]=0
            candidates.append(v)
        best=np.concatenate(candidates,axis=1).argmax(1)
        loc=best//25
        step=GRID[best%25]
        loc[(route==6)|(step==0)]=5
        step[loc==5]=0.
    equal(q,d['values'])
    equal(np.where(q.max(1)>0,q.argmax(1),6),route)
    equal(np.where((route==6)[:,None],0.,signal),d['active_report'])
    equal(loc,d['active_loc'])
    equal(step,d['active_step'])

def training(d):
    for tag in ['update','probe']:
        f=d[tag+'_fault']
        loc=d[tag+'_loc']
        a=d[tag+'_amp']/100.
        step=d[tag+'_step']/100.
        actual=np.where((loc==4)&(f==4),(step+a).clip(-.5,.5)-a,step)
        diff=-(2*a*actual*(loc==f)+actual**2)
        if tag=='probe':
            diff-=(loc!=5)*.004
        equal(diff,d[tag+'_gain'])

def generator(d):
    assert np.array_equal(d['trace'][0,0],d['trace'][0,1])
    equal(d['theta'],d['trace'][-1])
    assert (d['trace'][:,1,:40]==d['trace'][0,0,:40]).all()
    assert np.max(np.abs(d['trace'][0,0,:40]-d['theta'][0,:40]))>.01
    f=d['train_f']
    loc=d['train_loc']
    a=d['train_amp']/100.
    step=d['train_step']/100.
    change=np.where((loc==4)&(f==4),(step+a).clip(-.5,.5)-a,step)
    equal(-2*a*change*(loc==f)-change**2-(loc!=5)*.004,d['train_gain'])

def logs(prefix,which):
    vals={}
    for name in which:
        for line in (ROOT/f'audit/{prefix}{name}.log').read_text().splitlines():
            i,seed,op,ok,w,h=line.split()
            assert ok=='OK' and seed not in vals
            vals[seed]=(int(i),w,h)
    assert len(vals)==24
    return vals

def geometry(d,raw,i,row):
    code=.5*np.tanh(d['theta'][0,:40].reshape(8,5))
    widths=np.sqrt(np.mean(code**2,axis=0))
    h=np.array([[(-1)**((u&v).bit_count()) for v in range(5)] for u in range(8)])
    fault=np.tile([2,3,4],256)
    ix=np.repeat(np.arange(256),3)
    r=np.arange(len(ix))
    scale=raw['amp'][i,ix]/100.
    for name,a in [('own',code),('learned',code),('random',raw['signs'][i]*widths),('orthogonal',h*widths)]:
        m=np.broadcast_to(a,(256,8,5))
        assert np.allclose((m*m).mean(1),widths**2)
        projection=(m[ix].transpose(0,2,1)[r,fault]*scale[:,None]).round(10)+raw['noise'][i,ix]/100.
        if name=='own':
            vec=projection@d['theta'][0,40:].reshape(8,5)
        else:
            matrix=m.transpose(0,2,1)@m+.025*np.eye(5)
            right=(m[ix].transpose(0,2,1)@projection[:,:,None])
            vec=-np.linalg.solve(matrix[ix],right)[:,:,0]
        j=np.abs(vec).argmax(1)
        s=vec[r,j]
        loc=np.where(s*s>.004,j,5)
        step=raw[name+'_step'][i]/100.
        equal(loc,raw[name+'_loc'][i])
        equal(np.where(loc==5,0.,GRID[np.abs(GRID[None,:]-s[:,None]).argmin(1)]),step)
        rem=np.where(j==4,(scale+step).clip(-.5,.5),scale+step)
        success=(fault==loc)&(rem**2<=.1*scale**2)
        equal(success,raw[name+'_success'][i])
        equal(success.mean(),float(row[name+'_success']))

if __name__=='__main__':
    cohort=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
    gm,gr=unpack(ROOT/'results/geometry.zip')
    grow=list(csv.DictReader((ROOT/'results/geometry_systems.csv').open()))
    assert len(cohort)==len(grow)==24
    for series,prefix,table in [('trial','','systems'),('learned','g_','generated_systems')]:
        reg=logs(prefix,['pilot','main'])
        assert reg==logs(prefix,['replay'])
        rows=list(csv.DictReader((ROOT/f'results/{table}.csv').open()))
        assert len(rows)==len(cohort)
        for i,r in enumerate(cohort):
            seed=r['seed']
            path=ROOT/f'artifacts/{series}_{seed}.zip'
            parent=ROOT/f'artifacts/trial_{seed}.zip' if prefix else ROOT.parent/'B-20261228-24'/f"artifacts/run_{r['parent']}.zip"
            meta,d=unpack(path)
            assert all(str(meta[k])==x for k,x in r.items())
            assert (i,meta['weights'],sha(path))==reg[seed]
            assert meta['parent_sha']==sha(parent) and seed==rows[i]['seed']
            reconstruct(d,bool(prefix),rows[i])
            if prefix:
                generator(d)
                assert gm['source'][i]==sha(path)
                geometry(d,gr,i,grow[i])
                checksum=hashlib.sha256(d['theta'].tobytes())
                models=['auditor']
            else:
                training(d)
                assert d['base'][10]==unpack(parent)[1]['base_w'][0]
                checksum=hashlib.sha256(d['base'].tobytes())
                models=['fixer','auditor']
            for tag in models:
                for k in sorted(k for k in d if k.startswith(tag+'_')):
                    checksum.update(d[k].tobytes())
            assert checksum.hexdigest()==meta['weights']
        print(series,'24 archive checks, replays, gains, active decisions, all repairs and controls OK',flush=True)
    print('25R energy, decoder, selected parameter, repair and table checks OK')
