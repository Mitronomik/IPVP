from train50 import *
check()
eq=np.testing.assert_array_equal
for a,s in itertools.product(ARMS,SEEDS):
    operands(a,s)
    d=read(f'mix{a}{s}')
    eq(d['path'][0],np.stack([theta(s)]*2))
    assert d['digest'][-1].tobytes()==hashlib.sha256(d['path'][-1].tobytes()).digest()
    reader=read('readers')['id'+str(s)]
    _,_,x,y,i=np.indices(reader.shape);eq(reader,np.where(i,y,x))
for b,env in enumerate(read('train')['env'],1):
    eq(env,advance(tape(480,b,128),b))
eq(read('order')['bits'],np.stack([rng(490,b).integers(2,size=(12,128),dtype='i1') for b in TRAIN]))
print('Training tapes, orders, initial and final weights, frozen core and readers OK')
u=np.zeros((2,18));u[0,:12]=1;u[1,:12]=-1;u[:,16:]=[-1,1]
for r in (0,1):
    y=ordered(u,r,True)
    eq(y[0],y[1]);eq(y[0,-2:],[-1,1] if r==0 else [1,-1])
    eq(gate(theta(11),y)[0][0],gate(theta(11),y)[0][1])
print('Same advice and masked states give the same outputs in each order')
