"""A second GRU implementation evaluates closed-address predictions from actual histories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from check_scores import *
def verify(i):
    seed=8200000+101*i
    with zipfile.ZipFile(f'artifacts/paired_{seed}.zip') as z:
        def a(k):return load(z,k).astype(int)
        q=a('env/available')
        n=len(q);ii=np.arange(n)
        assert np.all(q//2==np.arange(4))
        worst=0.;tie=0.;gap=0.
        for tag in ('AB','AC'):
            m={k:load(z,tag+'/mem/1600/'+k) for k in 'WbUuPp'}
            router={k:load(z,tag+'/head/1000/'+k) for k in 'AaBb'}
            h=np.zeros((n,24))
            for u in a('env/past'):
                assert np.all((u%2+u//8)==1)
                h=cell(m,h,u)
            for case in ('novel','familiar','stable','fault','fixed_new','fixed_old'):
                root=tag+'/'+case+'/'
                history=a(root+'observed');act=a(root+'actions')
                rank=a('env/rank')
                ps=load(z,root+'pred');hs=load(z,root+'states')
                def check_state(v,j):
                    return max(np.abs(prob(m,v)-ps[j]).max(),np.abs(v-hs[j]).max())
                state=h.copy()
                worst=max(worst,check_state(state,0))
                for j,u in enumerate(history):
                    if j==0 or case.startswith('fixed'):
                        chosen=np.zeros(n,int)
                        if j:assert np.all(act[j-1]==1)
                    else:
                        chosen=act[j-1]-1
                        assert np.isin(chosen,[-1,0,3]).all()
                        s=gain(router,prob(m,state),q)[:,[0,3]]
                        order=rank[j-1][:,[0,3]].argsort(1)
                        seq=np.column_stack([np.zeros(n),np.take_along_axis(s,order,1)])
                        sp=np.column_stack([np.full(n,-1),order*3])[ii,seq.argmax(1)]
                        ex=np.column_stack([np.zeros(n),s])
                        mx=ex.max(1)-ex[ii,np.where(chosen<0,0,np.where(chosen==3,2,1))]
                        gap=max(gap,mx.max());tie+=int((sp!=chosen).sum())
                    k=ii[chosen>=0];kind=chosen[k]
                    assert np.all(u[chosen<0]==255)
                    assert np.all(u[k]%8==q[k,kind])
                    expected_copy=(((kind==0)&((case in ['novel','familiar','fixed_new']) or (case=='fault' and j==0))) |
                                   ((kind==3)&(case=='familiar')))
                    assert np.all((u[k]//8==u[k]%2)==expected_copy)
                    state[k]=cell(m,state[k],u[k])
                    if j in (0,1,len(act)):worst=max(worst,check_state(state,1 if j==0 else 2 if j==1 else 3))
                assert np.array_equal(prob(m,state)>.5,ps[-1]>.5)
        for case in ['fixed_new','fixed_old']:
            assert np.array_equal(a('AB/'+case+'/observed'),a('AC/'+case+'/observed'))
        assert worst<1e-5 and gap<1e-5
        print(i,seed,'maximum_error',worst,'different_choices',tie,'gap',gap)
if __name__=='__main__':
    for i in range(16):verify(i)
