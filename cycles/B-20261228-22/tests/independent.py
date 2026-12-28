"""Independent audit of raw observations, probes, potentials and neural decisions.
Only standard library and NumPy. Does not import either experiment implementation.
"""
from pathlib import Path
import csv,io,zipfile,hashlib,json
import numpy as np
root=Path(__file__).resolve().parents[1]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def unpack(path,prefix=''):
    with zipfile.ZipFile(path) as z:
        assert not z.testzip()
        return json.loads(z.read('metadata.json')),{
            name[:-4]:np.load(io.BytesIO(z.read(name)),allow_pickle=False)
            for name in z.namelist() if name.endswith('.npy') and name.startswith(prefix)}

def close(x,y):
    np.testing.assert_allclose(x,y,atol=2.e-12,rtol=0)

def logistic(x):
    return 1/(1+np.exp(-x))

def dense(d,name,x):
    return logistic(np.tanh(x@d[name+'_w']+d[name+'_b'])@d[name+'_v']+d[name+'_a'][0])

def main_check(d,parent):
    n=len(d['history'])
    r=np.arange(n)
    assert (n,len(d['train']))==(1024,16384)
    close(d['y'],d['action']^d['train_c']^d['key']^d['train_noise'])
    a,b,c,z=d['order'].T
    close(np.sort(d['order'],axis=1),np.tile(np.arange(4),(n,1)))
    close(d['flip'],d['c']^d['key'])
    for name in ('graph','twin'):
        adj=np.zeros((n,4),int)
        adj[r,b]=(a if name=='graph' else z)+1
        adj[r,c]=b+1
        close(d[name],adj)
        for t in range(4):
            u=adj[:,t]
            close(d['meter' if name=='graph' else 'twin_meter'][:,:,t],d['drive'][r,:,u]^d['err'][:,:,t])
            close(d['passive_meter'][:,:,t],d['common'][r,:,u]^d['err'][:,:,t])
    for name in ('passive','paired','active'):
        close(d['edges_'+name],np.argmax(d['weights_'+name],1))
    close(d['edges_passive'],np.zeros((n,4)))
    for case in ('base','short','reverse','twin'):
        src=z if case=='twin' else a
        sign=d['flip'][r,c]^d['flip'][r,b]
        noise=d['noise'][r,2,c]^d['noise'][r,1,b]
        if case!='short':
            sign^=d['flip'][r,src]^(case=='reverse')
            noise^=d['noise'][r,0,src]
        close(d['actual_'+case],np.stack([noise^sign,~(noise^sign)],1))
        odds=(1-.88**(2 if case=='short' else 3))*.5
        close(d['p_'+case],np.where(np.stack([sign,~sign],1),1.-odds,odds))
    for which,obs in [('train_q','train'),('q','history')]:
        v=d[obs].astype(int)
        idx=v[...,0]+v[...,1]*2+v[...,2]*4
        raw=np.stack([(idx==i).mean(-1)*4-.5 for i in range(8)],-1)
        close(d[which],dense(parent,'model',raw))
    for kind in ('state','open','raw'):
        inputs=[]
        if kind!='raw':
            inputs.append(2*d['q'][...,None]-1)
        if kind!='state':
            inputs.append(raw)
        for act in (0,1):
            x=np.concatenate(inputs+[np.full((n,4,1),2*act-1.)],axis=2)
            close(d['local_'+kind][:,:,act],dense(d,kind,x))
    for tag in (k[4:] for k in d if k.startswith('act_')):
        close(d['act_'+tag],np.argmax(d['est_'+tag],1))
    # Pull back along inferred parents from the target (opposite direction to simulator).
    for tag in ['state','state_twin','state_short','state_swap','state_dummy','state_off',
                'open','open_swap','open_dummy','open_off','raw','known','passive']:
        edges=d[{'state_twin':'edges_paired','known':'graph','passive':'edges_passive'}.get(tag,'edges_active')]
        k=tag.split('_')[0] if tag not in ('known','passive') else 'state'
        f=d['local_'+k]
        if tag.endswith(('swap','dummy','off')):
            q=d['q'].copy()
            node=z if tag.endswith('dummy') else a
            q[r,node]=1-q[r,node]
            if tag.endswith('off'):
                q.fill(.5)
            inp=[q[...,None]*2-1]+([raw] if k=='open' else [])
            f=np.stack([dense(d,k,np.concatenate(inp+[np.full((n,4,1),j)],axis=2)) for j in [-1,1]],2)
        node=c.astype(int)+1
        offset,slope=np.zeros(n),np.ones(n)
        for _ in range(3):
            use=(node>0)
            if tag=='state_short':
                use&=node!=a+1
            q0,q1=f[r,node-1].T
            offset+=slope*q0*use
            slope*=np.where(use,q1-q0,1)
            node=np.where(use,edges[r,node-1],node)
        slope*=((node==0)|((tag=='state_short')&(node==a+1)))
        close(d['est_'+tag],np.stack([offset,offset+slope],1))

def fork_check(d,dist,idx):
    n=len(d['x'])
    assert n==128
    r=np.arange(n)
    a,b,c,z=d['order'].T
    close(np.sort(d['order'],axis=1),np.tile(np.arange(4),(n,1)))
    for source,dest in [(0,a),(1,b),(a+2,c),(b+2,c),(c+2,z)]:
        assert d['graph'][r,source,dest].all()
    assert d['graph'].sum()==5*n
    buttons=np.array([[0,0],[0,1],[1,0],[1,1]])
    x1,x2=[.06+.88*(buttons[None,:,j]!=d['neg'][:,j,None]) for j in (0,1)]
    for case in ('gate','common','xor'):
        x=d['common'] if case=='common' else d['x']
        y=d[case+'_y']^d['noise']
        close(y[r,:,a],x[:,:,0]!=d['neg'][:,0,None])
        close(y[r,:,b],x[:,:,1]!=d['neg'][:,1,None])
        close(y[r,:,z],x[r,:,c+2]!=d['neg'][:,2,None])
        j=x[r,:,a+2].astype(int)+x[r,:,b+2]
        close(y[r,:,c],j==1 if case=='xor' else j>=2-d['op'][:,None].astype(int))
        if case=='common':
            continue
        joint=x1*x2
        value=x1+x2-2*joint if case=='xor' else np.where(d['op'][:,None],x1+x2-joint,joint)
        p=.06+.88*value
        close(d['p_'+case],.06+.88*np.where(d['neg'][:,2,None],1-p,p))
    for tag in ['gate_deep','xor_deep','gate_linear','xor_linear','common_deep']:
        def pred(x):
            y=(x*2.-1)@d[tag+'_w']+d[tag+'_b']
            if tag.endswith('deep'):
                y=np.tanh(y)@d[tag+'_u']+d[tag+'_c']
            return logistic(y)
        y=np.zeros((n,4,4))
        for t in range(3):
            y=pred(np.concatenate([np.tile(buttons,(n,1,1)),y],2))
            close(y,d[tag+'_tape'][t])
        p=y[r,:,z]
        close(d[tag+'_act'],np.stack([p.argmin(1),p.argmax(1)],1))
        cube=pred(np.unpackbits(np.arange(64,dtype=np.uint8)[:,None],axis=1)[:,2:]).reshape(n,2,2,2,2,2,2,4)
        for j in range(6):
            close(d[tag+'_effects'][:,j],np.abs(np.diff(cube,axis=j+1)).mean((1,2,3,4,5,6)))

        if tag!='common_deep':
            states=np.unpackbits(np.arange(16,dtype=np.uint8)[:,None],axis=1)[:,4:]
            p=cube.reshape(n,4,16,4)
            matrix=np.stack([np.prod(np.where(state,p,1-p),-1) for state in states],-1)
            terminal=(matrix@matrix@p)[:,:,0,:][r,:,z]
            close(terminal,dist[tag+'_p'][idx])
            close(np.stack([terminal.argmin(1),terminal.argmax(1)],1),dist[tag+'_action'][idx])

def log(kind):
    rows={}
    for s in kind:
        for line in (root/'audit'/(s+'.log')).read_text().splitlines():
            i,seed,op,ok,w,h=line.split()
            assert ok=='OK' and seed not in rows
            rows[seed]=(int(i),w,h)
    assert len(rows)==24
    return rows

if __name__=='__main__':
    cohort=list(csv.DictReader((root/'audit/cohort.csv').open()))
    assert len(cohort)==24
    meta,dist=unpack(root/'results/distribution.zip')
    assert meta['index']==[int(row['seed']) for row in cohort]
    for name,pre in [('run',''),('forks','forks_')]:
        logs=log([pre+'pilot',pre+'main'])
        assert logs==log([pre+'replay'])
        for i,row in enumerate(cohort):
            seed=row['seed']
            path=root/f'artifacts/{name}_{seed}.zip'
            meta,d=unpack(path)
            assert all(str(meta[k])==v for k,v in row.items())
            assert (i,meta['weights'],sha(path))==logs[seed]
            if name=='run':
                old=root.parent/'B-20261228-21'/f"artifacts/natural_{row['parent']}.zip"
                assert meta['source']==sha(old)
                main_check(d,unpack(old,'model_')[1])
            else:
                fork_check(d,dist,i)
        print(name,len(cohort),'archives, outcomes, probes, decisions, weights and replay OK')
