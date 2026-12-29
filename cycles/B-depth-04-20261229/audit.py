"""Reconstruct B-depth-04 inference with NumPy, without importing the experiment."""
from pathlib import Path
import csv,hashlib,json
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'B-depth-01-20261229'
if not OLD.exists():
    OLD=HERE.parent/'depth'
FOLDER=HERE/'results'
PRICE=.010


def check(s):
    with np.load(FOLDER/f'line{s}.npz',allow_pickle=False) as archive:
        z=dict(archive)
    assert int(z['seed'])==s and int(z['key'])==s-3000
    f=OLD/'results'/f'line{s-3000}.npz'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==str(z['digest'])
    with np.load(f,allow_pickle=False) as k:
        weights=k['core.cell.weight'].astype(float)
        head=k['core.head.weight'].astype(float)[0]
    def local(value):
        return np.tanh(value[:,None]*weights[None,:,0]/3.)
    def read(hidden):
        return 1/(1+np.exp(-(hidden@head)))
    def policy(x,p,size):
        inp=np.column_stack([np.abs(x[:,:8])/7,abs(p-.5)*2,size/3])
        h=np.tanh(inp@z['model_0.weight'].T+z['model_0.bias'])
        gain=h@z['model_2.weight'].T+z['model_2.bias']
        return np.column_stack([np.zeros(len(x)),gain-PRICE]).argmax(1),gain
    params=z['params']
    i,j,k=np.unravel_index(z['scores'].argmax(),z['scores'].shape)
    np.testing.assert_array_equal(params,[-1 if i==0 else (i-1)/40,j,k])
    idx=[]
    for panel,n,stage in [('base',8192,21),('new',4096,22)]:
        def get(name):
            return z[panel+'_'+name]
        rows=np.arange(n)
        x,y,size=get('x'),get('y'),get('offer')
        assert x.shape==(n,11)
        assert np.isin(y,[0,1]).all() and np.isin(size,[1,3]).all()
        a=x[:,4].astype(float)
        p0=read(local(a))
        alt,h=policy(x,p0,size)
        np.testing.assert_allclose(h,get('gain'),rtol=0,atol=2e-6)
        np.testing.assert_array_equal(alt,get('choices')[:,0])
        for col,packet_size in enumerate((1,3)):
            var,_=policy(x,p0,np.full(n,packet_size))
            np.testing.assert_array_equal(var,get('variants')[:,col])
        arm=np.where(abs(x[:,5])>=np.where(size==1,params[1],params[2]),1,2)
        rule=np.where(abs(p0-.5)>params[0],0,arm)
        np.testing.assert_array_equal(get('choices')[:,1],rule)
        # Reconstruct alternatives only after committing choices from the prefix.
        other=local(x[:,5].astype(float))*x[:,8,None]
        c=read(np.tanh(a[:,None]*weights[None,:,0]/3.+other@weights[:,1:].T))
        def info(packet):
            assert packet.shape==(n,3) and np.isin(packet,[-1,1]).all()
            return read(local(a+np.where(size==1,packet[:,0],packet.sum(1))))
        updated=info(get('fresh'))
        forecasts=np.column_stack((p0,c,updated))
        np.testing.assert_allclose(forecasts,get('p'),rtol=0,atol=2.e-6)
        actual=forecasts[rows,alt]
        np.testing.assert_allclose(actual,get('actual'),rtol=0,atol=2.e-6)
        replacement=np.where(alt==2,info(get('fake')),actual)
        np.testing.assert_allclose(replacement,get('placebo'),rtol=0,atol=2.e-6)
        has=alt!=0
        assign=np.column_stack([alt,rule,np.zeros(n,int),np.ones(n,int),np.full(n,2),
                                (h[:,1]>PRICE)*2,h[:,0]>PRICE,has,has*2])
        np.testing.assert_array_equal(assign,get('choices'))
        p=get('p').astype(float)
        u=.25-(p-y[:,None])**2-PRICE*np.array([1.,2.,2.])
        via=u[rows[:,None],assign]
        fixed=via[:,0].mean()
        outcomes=via.mean(0)
        random=np.random.default_rng(np.random.SeedSequence([s,stage]))
        for target in get('random'):
            perm=alt.copy()
            perm[has]=random.permutation(alt[has])
            np.testing.assert_array_equal(np.bincount(perm),np.bincount(alt))
            assert abs(target-u[rows,perm].mean())<1.e-12
        false=.25-(get('placebo').astype(float)-y)**2-PRICE*np.where(has,2.,1.)
        record=dict(seed=s,panel=panel,n=n,net=fixed,rule=outcomes[1],rule_pay=(rule!=0).mean(),
                    I_one=(get('variants')[:,0]==2).mean(),I_three=(get('variants')[:,1]==2).mean(),
                    vs_random=fixed-get('random').mean(),vs_fake=fixed-false.mean())
        for m,code in enumerate(('O','C','I')):
            record[code]=(alt==m).mean()
        for code,score in zip(('rule','O','C','I','no_C','no_I','paid_C','paid_I'),outcomes[1:]):
            record['vs_'+code]=fixed-score
        for code,m,contrast in [('I_over_C',2,u[:,2]-u[:,1]),('C_over_I',1,u[:,1]-u[:,2]),
                                ('I_over_fake',2,u[:,2]-false)]:
            record[code]=contrast[alt==m].mean() if (alt==m).any() else None
        record.update(size_response=record['I_three']-record['I_one'],
                      charged_vs_rule=record['vs_rule']-.01*192/288,
                      price_net=fixed-.01*record['I'],
                      price_vs_rule=record['vs_rule']-.01*(record['I']-(rule==2).mean()))
        limits={'I':.10,'C':.10,'O':.10,'I_over_C':.01,'C_over_I':.01,'I_over_fake':.02,
                'vs_random':.005,'vs_no_C':.002,'vs_no_I':.002,'size_response':.05}
        record['passed']=int(all(record[col] is not None and record[col]>=bound for col,bound in limits.items()))
        idx.append(record)
    return idx,len(z)


def main():
    rows=[]
    arrays=0
    for s in range(44001,44014):
        values,size=check(s)
        rows+=values
        arrays+=size
        print(s,'decisions, prices and interventions OK')
    with (FOLDER/'lines.csv').open() as f:
        tables=list(csv.DictReader(f))
    assert len(rows)==len(tables)==26
    for obs,ref in zip(rows,tables):
        assert set(obs)==set(ref)
        for k,v in obs.items():
            if k=='panel':
                assert ref[k]==v
            elif v is None:
                assert ref[k]==''
            else:
                assert abs(float(ref[k])-v)<1e-10,(k,v,ref[k])
    report=json.loads((FOLDER/'summary.json').read_text())
    for panel in ('base','new'):
        group=[r for r in rows if r['panel']==panel]
        estimates=report['panels'][panel]['estimates']
        for k,ci in estimates.items():
            a=[r[k] for r in group]
            if None in a:
                assert ci is None
            else:
                m=np.mean(a)
                h=2.178813*np.std(a,ddof=1)/np.sqrt(13)
                np.testing.assert_allclose([m,m-h,m+h],ci,rtol=0,atol=1.e-10)
        num=sum(r['passed'] for r in group)
        assert num==report['panels'][panel]['passing']
        valid=num>=10 and all(estimates[k] is not None and estimates[k][1]>0 for k in
                             ('I_over_C','C_over_I','I_over_fake','vs_random','vs_no_C','vs_no_I'))
        assert valid==report['panels'][panel]['meets_criteria']
        if panel=='base':
            assert valid==report['primary']
            assert report['beats_rule']==(valid and estimates['charged_vs_rule'][1]>0)
    print(sum(r['n'] for r in rows),'decisions,',arrays,'arrays present, 26 rows and decisions matched')


if __name__=='__main__':
    main()
