from learn import *
train_entry(0,11,read("B11"),np.arange(1,4)[:,None,None,None],np.array([1,4])[:,None,None,None,None])
for i in range(1,len(SEEDS)):run(i,SEEDS[i])
