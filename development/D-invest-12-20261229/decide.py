from model import *
def decide():
    st=rows('static');bal=rows('balanced');ss=rows('summary')
    assert len(ss)==50 and len(st)==140 and len(bal)==200
    methods=sorted({r['method'] for r in ss})
    b={(r['method'],int(r['initial'])):float(r['p']) for r in bal if r['condition']=='balanced'}
    f={(r['method'],float(r['q'])):float(r['probe']) for r in st if r['n']=='16'}
    z={(r['method'],r['world']):r for r in ss}
    gains=[];verdict=[]
    for m in methods:
        gains.append(dict(method=m,**{k:np.mean([float(z[m,w][k]) for w in MAIN])
                         for k in ['expected','actual','fee','probe']}))
    g={r['method']:r['expected'] for r in gains}
    for seed in SEEDS:
        m='net'+str(seed)
        def val(world,field='probe25'):return float(z[m,world][field])
        scarce=b[m,0]>.55 and b[m,1]>.55 and b[m,16]<=.55 and f[m,.5]<=.25 and f[m,.7]>=.85
        stop=val('SN','paused16')>=.70 and val('SS','paused16')<=.20 and val('NN')<=.35 and val('SS')>=.8
        ret=val('NS','pre_pause')>=.15 and val('NS','return12')>=.80 and val('NS')>=.70
        same=np.array_equal(read('NN_'+m)['first_after'],read('NS_'+m)['first_after'])
        restart=ret and same and val('NS')-val('NN')>=.4 and val('NS','active_late')-val('NN','active_late')>=.4
        gain=g[m]>max(g[c] for c in ('always','never','empirical'))
        line=dict(seed=seed,p0=b[m,0],p1=b[m,1],p16=b[m,16],ask_null=f[m,.5],ask_active=f[m,.7],
                  stop_SN=val('SN','paused16'),false_SS=val('SS','paused16'),late_NN=val('NN'),late_SS=val('SS'),
                  pre=val('NS','pre_pause'),return12=z[m,'NS']['return12'],same=same,late_NS=val('NS'),
                  active_difference=val('NS','active_late')-val('NN','active_late'),expected=g[m],
                  distinguish=scarce,stop=stop,restart=restart,gain=gain)
        print(*line.values());verdict.append(line)
    for k in ('distinguish','stop','restart','gain'):print(k,all(v[k] for v in verdict))
    write('utility',gains);write('decision',verdict)
if __name__=='__main__':decide()
