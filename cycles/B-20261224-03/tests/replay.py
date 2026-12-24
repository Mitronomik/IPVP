"""Re-learn each weight from its permitted log, without simulator state or latent labels."""
import sys,zipfile,io,json
from pathlib import Path
import numpy as np
from agency import Net,ROLES,batch,unpack
def check(filename):
    with zipfile.ZipFile(filename) as z:
        def array(name):return np.load(io.BytesIO(z.read(name+'.npy')),allow_pickle=False)
        m=json.loads(z.read('metadata.json'))
        for i,role in enumerate(ROLES):
            net=Net(m['models'][role],i==3)
            log=array('active_log' if i<2 else 'random_log')
            for record in log:
                x,o=unpack(record,m['task'])
                batch(net,x,m['task'],obs=o)
                net.step()
            for k,v in net.p.items():
                expected=array(role+'/weights/'+k)
                assert v.dtype==expected.dtype and v.shape==expected.shape and v.tobytes()==expected.tobytes(),(filename,role,k)
            print(Path(filename).name,role,'exact',flush=True)
if __name__=='__main__':check(sys.argv[1])
