"""Reproduce the two continuations from observed events and independently evaluate final policies."""
import sys,zipfile,copy
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'secondary'))
from restore import inputs,root,SHOTS,Net,STEPS,H,N,LOW,train_batch,array
from learn import unpack,pack
from evaluate import restore as model,simulate,L
from independent import measure

def run(i):
    seed=5100000+i*101
    with zipfile.ZipFile(root/'artifacts'/f'search_{seed}.zip') as src,zipfile.ZipFile(root/'secondary'/'artifacts'/f'recovery_{seed}.zip') as z:
        net=model(src,'active',STEPS);net.i=STEPS
        for attr in ['m','s']:
            for k in net.p:getattr(net,attr)[k]=array(z,f'start/{attr}/{k}')
        assert z.testzip() is None
        differences=[]
        for stage in ['outage','back','off']:
            if stage=='back':after=copy.deepcopy(net)
            if stage=='off':net=after
            log=array(z,stage+'/log');r=array(z,stage+'/receipt')
            assert len(r)==len(log)==max(SHOTS[stage])
            for j,(w,u) in enumerate(inputs(seed,stage)):
                assert np.array_equal(w,r[j]) and not (w&16).any() and not (w>>13).any()
                a,read,g,s,d,win=unpack(log[j])
                assert np.array_equal(pack(a,read,g,s,d,win),log[j])
                assert not g.any() and (a<=2).all() and (win==(d==w%2)).all()
                for b in range(8):
                    assert np.array_equal(read[b],(a[b]>0)*(a[b]==w//4%4)*(w//(2**(5+b))%2))
                assert np.array_equal(s,(read.sum(0)>0)*(w%2))
                if stage!='back':assert not read.any()
                train_batch(net,np.full((H,N),LOW),tape=log[j]);net.step()
                if j+1 in SHOTS[stage]:
                    for k,v in net.p.items():assert v.tobytes()==array(z,f'{stage}/{j+1}/{k}').tobytes()
            expected,path=measure({k:v.astype(float) for k,v in net.p.items()},L)
            ref=simulate(net,L)
            assert path==ref['path']
            differences.append(max(abs(value-ref[k]) for k,value in expected.items()))
        back=array(z,'back/log').ravel();off=array(z,'off/log').ravel()
        events=np.flatnonzero((back>>16)&255)
        stop=events[0] if len(events) else len(back)
        assert np.array_equal(back[:stop],off[:stop])
        if stop<len(back):
            n=int((back[stop]>>16)&255)
            ticks=(n&-n).bit_length()
            mask=(1<<ticks)-1
            assert not (int(back[stop]^off[stop])&(mask+256*mask))
        assert np.array_equal(array(z,'back/receipt')&np.uint32(8191-12),array(z,'off/receipt'))
        print(i,'visible replays, paired prefixes and scores OK',max(differences),flush=True)
        assert max(differences)<1e-5
if __name__=='__main__':run(int(sys.argv[1]))
