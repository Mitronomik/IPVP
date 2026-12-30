from test49 import *
check()
eq=np.testing.assert_array_equal
for a,s in itertools.product(ARMS,SEEDS):
    operands(a,s)
    d=read(f'router{a}{s}')
    eq(d['path'][0],np.stack([theta(s)]*2))
    assert d['digest'][-1].tobytes()==hashlib.sha256(d['path'][-1].tobytes()).digest()
    reader=read('readers')['id'+str(s)]
    _,_,x,y,i=np.indices(reader.shape);eq(reader,np.where(i,y,x))
for b,env in enumerate(read('train')['env'],1):
    eq(env,advance(tape(480,b,128),b))
print('All D48 training inputs, initializations, terminal digests, frozen cores and readers verified')
inp=np.zeros((4,18));inp[:,16:]=[[-1,1],[1,-1],[-1,-1],[1,1]]
v=np.zeros(321);v[-1]=1
# position-only
eq(choose(v,inp,0)[0],1);eq(choose(v,inp,1)[0],0)
# content-only, chooses positive second bit
v[-1]=0;v[17*16]=1;v[304]=1
q=choose(v,inp,0)[0];r=choose(v,inp,1)[0]
eq(q[:2],[1,0]);eq(q[:2],r[:2])
eq(choose(v,inp,np.array([1,0,1,0]))[0],np.array([r[0],q[1],r[2],q[3]]))
print('Position and content controls, mixed order OK')
