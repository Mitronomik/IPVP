"""Cross-check D2 using the original logs and a separate scalar final-choice implementation."""
import sys,json,zipfile
from pathlib import Path
import numpy as np
from independent import array,rescore,cell,value
from agency import Net,unpack,batch

def weights(z,role):
    return {k:array(z,role+'/weights/'+k).astype(float) for k in 'W b U u F f R t V v'.split()}

def choice(p,c):
    a=c&1;y=(c>>1)&1;e=(c>>2)&1;button=(c>>3)&3;z=c>>5
    h=cell(p,np.zeros(16),2*a-1,0)
    h=cell(p,h,0,2*y-1)
    h=cell(p,h,2*e-1,0)
    h=cell(p,h,2*button-1 if button!=2 else 0,0)
    h=cell(p,h,0,2*z-1 if button!=2 else 0)
    return int(np.argmax(value(p,h,'V','v')))

def check(i):
    seed=3200000+101*i
    with zipfile.ZipFile(f'artifacts/D_{seed}.zip') as src,zipfile.ZipFile(f'followup/artifacts/D2_{i}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert meta['teacher']==3200000+101*((i+1)%10)
        with zipfile.ZipFile('artifacts/D_%d.zip'%meta['teacher']) as tz:
            teacher=weights(tz,'active')
        lookup=np.array([choice(teacher,c) for c in range(64)])
        mask=array(z,'explore')
        assert np.array_equal(mask,np.random.default_rng(seed+29).random((2400,256))<.25)
        world=array(src,'world/receipt')
        r=array(src,'random_log')
        for role in ['RR','RT','AR','AT']:
            ref=r if role[0]=='R' else array(src,'active_log')
            actual=r if role=='RR' else array(z,role+'/log')
            index=actual%64
            assert np.array_equal(index,ref%64)
            assert np.array_equal(lookup[index],array(z,'greedy')[index])
            t=r//64%2
            if role[1]=='T':t=np.where(mask,t,lookup[index])
            success=np.where(t,world//16%2,world//8%2)
            assert np.array_equal(actual//64,t+2*success)
            if role=='RR':continue
            p=weights(z,role)
            errors=[]
            for rule in ['forced','chosen','copy','oppose','skip']:
                calc,_=rescore(p,'D',role,rule)
                errors.extend(abs(v-meta['metrics'][role][rule][k]) for k,v in calc.items())
            assert max(errors)<1e-5
            net=Net(seed+2)
            for record in actual:
                x,o=unpack(record,'D')
                batch(net,x,'D',obs=o);net.step()
            for k,v in net.p.items():
                assert v.tobytes()==array(z,role+'/weights/'+k).tobytes()
            print(i,role,'exact, maximum probability error',max(errors),flush=True)
if __name__=='__main__':check(int(sys.argv[1]))
