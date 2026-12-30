from neural import *
def rows(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def run():
    data=rows('worlds');memory=rows('memory')
    avg=lambda l,key:np.mean([float(r[key]) for r in l])
    sums=[];dec=[]
    for s,_ in PAIRS:
        f={}
        for g in ['stable','shift','off','empty','jitter','period3','period5']:
            group=[r for r in data if int(r['seed'])==s and r['group']==g]
            for a in sorted(set(r['method'] for r in group)):
                group_a=[r for r in group if r['method']==a]
                item=dict(seed=s,group=g,method=a,**{k:avg(group_a,k) for k in list(group_a[0])[4:]})
                sums.append(item);f[g,a]=item
        o=f['shift','own']
        delta={}
        for c in ('repeat','discover'):
            m=[r for r in memory if int(r['seed'])==s and r['case']==c]
            delta[c]=sum(int(r['signal'])*float(r['target']) for r in m)/120
        alt=min((f['shift',a]['risk6_12'],a) for a in ('fixed','slide','rotate','random','react','react5','lock'))
        a=f['stable','own']['late'];b=o['late'];c=b-f['shift','sham']['late']
        e=o['early'];h=o['leave']-f['stable','own']['leave']
        j=f['jitter','own']['hit6_12']
        ok=[a>=.7 and b>=.6 and c>=.25,e>=.65 and h>=.2,o['risk6_12']<alt[0],
            min(delta.values())>=.15 and .21<=j<=.29]
        item=dict(seed=s,stable=a,shift=b,vs_sham=c,early=e,leave_difference=h,
                  risk=o['risk6_12'],best=alt[1],best_risk=alt[0],**delta,jitter=j,
                  **{f'C{k+1}':v for k,v in enumerate(ok)},all_met=all(ok))
        print(*item.values());dec.append(item)
    write('groups',sums);write('decision',dec)
    print('All conditions across seeds:',all(r['all_met'] for r in dec))
if __name__=='__main__':run()
