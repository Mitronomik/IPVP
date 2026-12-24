"""Re-run the published action rules exactly, including their float32 tie handling."""
from world import *
def verify(i):
    seed=7100000+101*i
    mem,initial,head=models(Path(f'artifacts/train_{seed}.zip'),seed)
    with zipfile.ZipFile(f'artifacts/life_{seed}.zip') as z:
        def compare(expected,key):
            recorded=array(z,key)
            assert np.array_equal(expected,recorded),(key,np.max(abs(expected-recorded)))
        e=physical(seed)
        for method in METHODS:
            matched={'matched':'active','matched_initial':'initial'}.get(method)
            limit=array(z,matched+'/counts').sum(1) if matched else None
            out=life(mem,initial if method=='initial' else head,e['tape'],e['rank'],method,limit)
            for k,v in out.items():compare(v,method+'/'+k)
        for k,v in panel(mem,initial,head,history_panel(seed)).items():compare(v,'panel/'+k)
        print(i,'36864 choices exact including scores, observations and memory writes')
if __name__=='__main__':
    for i in range(16):verify(i)
