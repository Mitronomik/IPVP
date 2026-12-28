"""The evaluator knows the hidden cause. All active tests use only the learner interface."""
import numpy as np
from learner import candidates

def lamp(board,truth,action):
    p=candidates(board.shape[2])[action]
    return board[np.arange(len(board))[:,None],truth[:,None],p].all(1)&(action>=0)

def payment(truth,guess):
    return np.where(guess==4,0,np.where(guess==truth,1,-2)).astype('i1')

def distinct(rng,a,k):
    b=rng.integers(k-1,size=len(a))
    return np.where(a<0,rng.integers(k,size=len(a)),b+(b>=a)).astype('i1')

def responses(board):
    return board[:,:,candidates(board.shape[-1])].all(-1)

def enumerate_fixed(y):
    # Count singletons under every fixed design, tie by lexicographic order.
    pair=candidates(y.shape[-1])
    code=2*y[:,:,pair[:,0]]+y[:,:,pair[:,1]]
    sizes=np.stack([(code==v).sum(1) for v in range(4)],1)
    count=(sizes==1).sum(1)
    return pair[count.argmax(1)],count.max(1)

def sample(seed,kind,n=128):
    rng=np.random.default_rng(seed)
    accepted=[]
    while len(accepted)<n:
        h=rng.random((512,4,8))<.52
        if kind==2:
            h[:,:2]=False
            h[:,0,0]=True
            h[:,1,1]=rng.random(512)<.5
            h=np.take_along_axis(h,rng.random((512,4,1)).argsort(1),axis=1)
            h=np.take_along_axis(h,rng.random((512,1,8)).argsort(2),axis=2)
        y=responses(h)
        i,j=np.triu_indices(4,1)
        same=(y[:,i]==y[:,j]).all(2)
        unique=~same.any(1)
        halves=y.sum(1)==2
        # The three unordered bipartitions of four objects.
        typ=np.stack([(halves&(y[:,0]==y[:,k])).any(1) for k in [1,2,3]],1)
        if kind==0:
            keep=unique&(typ.sum(1)==1)
        elif kind==1:
            keep=unique&~halves.any(1)
        else:
            keep=(same.sum(1)==1)&((h.sum(2)<2).sum(1)==2)
        accepted.extend(h[keep])
    return np.stack(accepted[:n])

def panel(seed):
    board=np.concatenate([sample(seed+100+k,k) for k in range(3)])
    effects=responses(board)
    fixed,score=enumerate_fixed(effects)
    assert np.all(score==2)
    assert len(set(row.tobytes() for row in board))==len(board)
    rng=np.random.default_rng(seed+105)
    a=rng.integers(28,size=len(board),dtype='i1')
    b=distinct(rng,a,28)
    return dict(board=board,group=np.repeat(np.arange(3,dtype='i1'),128),
                fixed=fixed,random_pair=np.stack([a,b],-1),fault=rng.random(len(board))<.1)
