"""Audit the sequential policy and environment without importing training code."""
import csv, hashlib
import numpy as np
from independent import ROOT, unpack, net, close, same

def check(row):
    seed=int(row['seed'])
    info,d=unpack(ROOT/f'artifacts/paid_{seed}.zip')
    source=ROOT/f"artifacts/probe_{row['parent']}.zip"
    assert info['parent_sha']==hashlib.sha256(source.read_bytes()).hexdigest()
    _,base=unpack(source)
    same(base['decoder'],d['decoder'])
    same(base['code'],d['code'])
    f=d['q_first']
    payout=np.unpackbits(d['q_outcome'][:,None],axis=1)[:,:4].mean(1)
    ret=np.where(d['q_action']==1,.62,payout)-.05*(d['q_plan']>=0)-.02*(d['q_second']>=0)-.02
    est=np.array([ret[f==j].mean() for j in range(4)])
    close(est,d['estimates'])
    start=int(np.r_[est,.62].argmax())
    if start==4:
        start=-1
    assert start==d['start'][0]
    n=len(d['fault'])
    k=np.arange(n*5)
    ix,mode=k//5,k%5
    i=k[::5]
    loc=d['candidate']
    alert=loc<5
    hit=loc==d['fault'][ix]
    key=d['key'][ix].copy()
    blocked=np.isin(mode,[2,3])
    key[k[blocked],d['missing'][ix[blocked]]]=-1
    def meter(code):
        response=np.full((n*5,5),-1)
        for z in range(4):
            q=code==z
            bank=z//2
            truth=np.ones((q.sum(),5),bool)
            if z in (0,3):
                truth=key[q,bank,None]!=np.arange(5)
            response[q]=(truth[...,None]^(d['pulse_noise'][ix[q],bank]<1)).sum(-1)
        return response
    first=np.where(alert,start,-1)
    same(first,d['active_first'])
    a=meter(first)
    same(a,d['active_obs1'])
    vals=np.empty((n*5,4))
    for j in range(4):
        x=np.c_[np.eye(4)[first],2*a.min(1)/7.-1,np.eye(4)[np.full(len(k),j)]]
        vals[:,j]=net(d,'net',x)
    vals[k,first]=-np.inf
    second=np.where((first>=0)&(vals.max(1)>.62),vals.argmax(1),-1)
    same(second,d['active_second'])
    b=meter(second)
    same(b,d['active_obs2'])
    eligible=(second>=0)&(first//2!=second//2)
    left=np.where((first<2)[:,None],a,b)
    right=np.where((first<2)[:,None],b,a)
    x=np.stack((left[:,np.arange(25)//5],right[:,np.arange(25)%5]),-1)*2./7.-1.
    v=net(base,'selector',x)-.05
    plan=d['active_plan'].astype(int)
    query=plan>=0
    same(query,eligible&(v.max(1)>.62))
    close(v[k[query],plan[query]],v[query].max(1))
    free=query&(plan//5==key[:,0])&(plan%5==key[:,1])
    same(free,d['active_free'])
    # Generate the physical signed command from the parent and the intervention.
    mat=np.tile(base['decoder'],(len(k),1,1))
    inside=np.isin(mode,[0,2])
    fault=d['fault'][ix]
    mat[k[inside],:,fault[inside]]*=-1
    same(mat,d['pre'])
    c=np.minimum(loc,4)
    amp=d['probe_amp'][ix,c].astype(float)
    obs=(amp[...,None]*d['code'].T[c,None,:]+d['probe_noise'][ix,c])/100.
    q=obs@mat
    assert (abs(q).argmax(-1)==c[:,None]).all()
    cmd=np.rint(q[k,:,c]*25)*4
    cmd[hit&np.isin(mode,[1,3])&~free]*=-1
    fail=((amp+cmd)**2>.2*amp**2)^(d['probe_draw'][ix,c]==0)
    same(np.where(query,np.packbits(fail,axis=1)[:,0],0),d['active_answer'])
    tests=np.c_[x[k[query],plan[query]],2*fail[query].mean(1)-1]
    sel=np.column_stack([np.full(len(tests),.62)]+[net(base,'actor',np.c_[tests,np.full(len(tests),a)])
                                                     for a in [-1.,1.]])
    action=alert.astype(int)
    action[query]=1+sel.argmax(1)
    same(action,d['active_action'])
    for suffix in ('first','second','obs1','obs2','plan','answer','action'):
        z=d['active_'+suffix]
        same(z[i+2],z[i+3])
    same(d['hidden_action'][i],d['hidden_action'][i+1])
    changes=action==2
    mat[k[changes],:,loc[changes]]*=-1
    same(mat,d['post'])
    amp=d['amp'][ix,:,9:].astype(float)
    signals=(amp[...,None]*d['code'].T[None,:,None,:]+d['noise'][ix,:,9:])/100.
    cmds=np.rint(np.einsum('nkta,nak->nkt',signals,mat)*25)*4
    same(cmds,d['post_future'])
    passed=((amp[k,fault]+cmds[k,fault])**2<=.2*amp[k,fault]**2).mean(1)>=.9
    kept=((cmds==d['pre_future']).all(2)|(np.arange(5)==fault[:,None])).all(1)
    correct=(mat==d['decoder']).all((1,2))
    valid=free&hit&passed&correct
    r=(valid&changes&kept)[i]
    w=(valid&(action==3))[i+1]
    joint=(r&w).mean()
    target=(free&hit)[i].mean()
    close(joint,float(row['active_paired']))
    close(target,float(row['active_target']))
    same(d['shuffled_first']>=0,first>=0)
    same(d['shuffled_second']>=0,second>=0)
    same(d['swap_answer'][i],d['active_answer'][i+1])
    same(d['swap_answer'][i+1],d['active_answer'][i])
    same(d['random_plan']>=0,query)
    gains=[]
    for arm in ('random','swap','shuffled'):
        plan2=d[arm+'_plan'].astype(int)
        use=d[arm+'_action']
        good=(plan2>=0)&(plan2//5==key[:,0])&(plan2%5==key[:,1])&hit
        other=((good&(use==2))[i]&(good&(use==3))[i+1]).mean()
        gains.append(joint-other)
        close(gains[-1],float(row['gain_'+arm]))
    iso=((first[i]==0)&(second[i]==3))|((first[i]==3)&(second[i]==0))
    missing=(first[i+2]==3*d['missing'])
    early=(second[i+2][missing]<0).sum()/max(1,missing.sum())
    close(early,float(row['early']))
    close(iso.mean(),float(row['isolated']))
    gate=(target>=.8 and min(r.mean(),w.mean())>=.75 and
          max(changes[i+j].mean() for j in (1,3,4))<=.05 and
          (action[i+2]==1).mean()>=.85 and query[i+2].mean()<=.15 and alert[i+4].mean()<=.15
          and min(gains)>=.4 and iso.mean()>=.8 and early>=.7)
    assert int(row['pass'])==int(gate)
    return int(gate)

with (ROOT/'results/paid_systems.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(set(r['seed'] for r in rows))==24
verdict=[check(r) for r in rows]
print('24 paid archives, 6144 matched sets, 30720 episodes verified')
print('pilot',sum(verdict[:7]),'of 7, main',sum(verdict[7:20]),'of 13, additional',sum(verdict[20:]),'of 4')
