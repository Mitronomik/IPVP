from operators17 import *
x=np.array([[34,34,34,4,0,1,34],[1,1,1,0,33,34,1],[32,33,34,2,17,1,2],[4,2,1,0,13,16,16]])
check(lut(np.stack(list(map(compile_net,x)))),x)
assert list(choose(np.arange(10),np.array([[0,0]]*5+[[1,1]]*3+[[2,2],[3,3]])))==[0,1,2,3,5,8,9,4]
print('Compiler boundary cases, ties and diverse fill OK')
