"""Recreate H20-P inputs and check both sets of archived predictions before export."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from noise import models, panel


def main(root,dest):
    sys.path.insert(0,str(root))
    import life20 as m
    w = models(root)
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,base in [('test',201301),('confirm',201401)]:
            m.PARTS[name]=(base,32)
            x = m.generate(pool,name)
            r = np.random.default_rng(base+5000)
            eta = .35*np.linalg.norm(x['alarm'],axis=-1,keepdims=True)*r.normal(size=x['alarm'].shape)
            for tag,eps in [('clean',np.zeros_like(eta)),('noisy',eta)]:
                d = panel(m,x,w,eps)
                with np.load(Path(__file__).parent/'noise'/(name+'-'+tag+'.npz')) as recorded:
                    for k in recorded:
                        np.testing.assert_array_equal(recorded[k],d[k] if k in d else x[k],strict=True)
            np.savez_compressed(dest/(name+'.npz'),eta=eta,**x)
            print(name,'clean and noisy outputs verified')


if __name__=='__main__':
    main(*[Path(p).resolve() for p in sys.argv[1:]])
