"""Reconstruct the final weights from visible experience only, in the original environment."""
import zipfile,json,sys
import numpy as np
from independent import arr
from three import Agent,unpack,batch
from repeat import m

def test(filename):
    with zipfile.ZipFile(filename) as z:
        a=json.loads(z.read('metadata.json'))
        episodes=arr(z,'episodes')
        def check(prefix,net):
            assert all(np.array_equal(w,arr(z,prefix+'weights/'+k)) for k,w in net.p.items()),(filename,prefix)
            print(filename,prefix or 'R','exact replay',flush=True)
        if a['task']=='X':
            for key,role in [('seed','active'),('observer','observer')]:
                net=Agent(a[key],a['kind'])
                for r in episodes:
                    x,obs=unpack(r)
                    batch(net,x,observed=obs)
                    net.step()
                check(role+'/',net)
        else:
            net=m.Net(a['seed'])
            fun={'b0':m.b0,'b5':m.b5}[a['task']]
            for r in episodes:
                fun(net,rec=r)
                net.step()
            check('',net)
if __name__=='__main__':test(sys.argv[1])
