"""Execute M, produce final decisions and freeze them without observing test results."""
from run60 import (SPLITS,net,STORE,read,profile,partial,masks,proposals,alternatives,
                   filehash,freeze,ProcessPoolExecutor,np,sys)


def models():
    _,data = read(STORE/'models.zip')
    return {tag:{key:data[tag+'_'+key] for key in ('w','b','u','c')}
            for tag in ('initial','revise','shuffled','current')}


def prepare_after(seed,plan):
    signals = np.stack([profile(z) for z in plan['weights']])
    saved = np.round(signals,4)
    small = np.stack([partial(y) for y in signals])
    base = plan['idx']
    alt = alternatives(seed,len(signals),base)
    areas = masks(plan)
    old = proposals(seed,saved,base,areas)
    coarse = proposals(seed,small,base,areas)
    np.testing.assert_array_equal(old[0],plan['preview'])
    np.testing.assert_array_equal(coarse[0],plan['partial_preview'])
    # Access to current signals begins here. The paired observation is used
    # only in the counterfactual control, never as an input of revise.
    current = proposals(seed,signals,base,areas)
    change = proposals(seed,signals,alt,areas)
    return [(base,old,current,change[1],''),(alt,old,change,current[1],''),
            (base,coarse,current,coarse[1],'partial_')]


def job(seed):
    path = STORE/f'plan_{seed}.zip'
    meta,d = read(path)
    assert not meta['train'] and seed==meta['seed']
    nets = models()
    result = {}
    for branch,(idx,old,current,control,prefix) in zip(net.HISTORIES,prepare_after(seed,d)):
        req,x,risk = current
        intent,p = d[prefix+'intent'],d[prefix+'prob']
        valid = req[:,:,0]>=0
        np.testing.assert_array_equal(p,net.nn.predict(old[1],nets['initial']))
        np.testing.assert_array_equal(intent,net.select(p,valid))
        selected = net.choose(old[1],x,control,p,intent,valid,risk,nets)
        selected.update(active=idx.astype('i2'),requests=req)
        result.update({branch+'_'+k:v for k,v in selected.items()})
    return dict(seed=seed,plans=filehash(path),models=filehash(STORE/'models.zip')),result


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for h,d in pool.map(job,[s for s in SPLITS if SPLITS[s]=='test']):
            freeze('final_'+str(h['seed']),h,d,sys.argv[1])
