from model import *
def decide():
    data=rows('single');roles=rows('roles');flips=rows('flips');blocks=rows('blocks')
    assert len(data)==168 and len(roles)==672 and len(blocks)==90 and len(flips)==132
    assert all(float(r['positive'])==.5 for r in data)
    assert all(float(r['accuracy'])==.5 for r in data if r['world']=='4')
    report=[]
    for s in SEEDS:
        def score(m,k='select',i=1):
            v=[float(r[k]) for r in data if r['seed']==str(s) and r['method']==m and int(r['world'])==i]
            assert len(v)==1
            return v[0]
        def late(switch,method='own'):
            return next(float(r['select']) for r in blocks if int(r['seed'])==s and int(r['switch'])==switch
                        and r['method']==method and int(r['first'])==19)
        direct,inverse=[np.mean([float(r['select']) for r in roles if r['method']=='own' and r['world']=='1'
                              and int(r['seed'])==s and int(r['inverse'])==k]) for k in (0,1)]
        flip=next(float(r['flip_names']) for r in flips if r['method']=='own' and r['world']=='1' and int(r['seed'])==s)
        pick=score('own');bright=pick-score('bright');shuffle=pick-score('shuffle')
        acc=score('own','accuracy');gain=score('uniform','logloss')-score('own','logloss')
        main=pick>=.8 and min(direct,inverse)>=.75 and min(bright,shuffle)>=.20 and acc>=.80 and gain>0 and flip>=.85
        weak=score('own',i=2);dual=score('own',i=3)
        stable=late(0);sw=late(1);delta=sw-late(1,'hold')
        row=dict(seed=s,select=pick,direct=direct,inverse=inverse,vs_bright=bright,vs_shuffle=shuffle,
            accuracy=acc,log_gain=gain,flip=flip,weak=weak,dual=dual,stable=stable,changed=sw,vs_hold=delta,
            main=main,transfer=min(weak,dual)>.60,adapt=stable>=.8 and sw>=.7 and delta>=.25)
        print(*row.values());report.append(row)
    for k in ['main','transfer','adapt']:print(k,all(r[k] for r in report))
    write('decision',report)
if __name__=='__main__':decide()
