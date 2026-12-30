"""Average serialized bytes after every command, calculated from frozen streams."""
from train63 import STORE,ROOT,RUNS,HOLD,read,policy,BIND,np
from decide63 import unpack,GROUPS
from compact63 import export
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = ROOT/'results'
rule = export(RUNS[0])
assert all(export(k)==rule for k in RUNS)
(out/'policy.hex').write_text(rule.hex()+'\n')
drop = policy(RUNS[0])['agent']
rows = []
for line in HOLD:
    _,d = read(STORE/f'choices_{line}.zip')
    for tag in GROUPS:
        case = unpack(d,tag)
        e = case['events']
        lens = np.zeros((len(e),3),int)
        sizes = []
        for j,k in enumerate(e.T):
            lens[drop[k]] = 0
            lens += BIND[k]
            size = 6+lens.sum(1)
            rows.append(dict(line=line,group=tag,step=j+1,mean_bytes=size.mean(),maximum=size.max()))
            sizes.append(size)
        np.testing.assert_array_equal(size,case['size0'])
        np.testing.assert_array_equal(np.sum(sizes,axis=0),case['total0'])

df = pd.DataFrame(rows)
df.to_csv(out/'footprint.csv',index=False)
series = df.groupby(['group','step']).mean_bytes.mean()
fig = plt.figure(figsize=(12,5.6),facecolor='white')
ink,teal,blue,rust,grey = '#173146','#007963','#3857A8','#A5441C','#50677A'
fig.text(.053,.91,'Сеть освобождает память при перезаписи',fontsize=20,weight='bold',color=ink)
fig.text(.053,.845,'Средний объём истории после каждой команды, в байтах. Точность во всех трёх сериях — 100%.',
         color=grey,fontsize=12)
for i,(tag,title,n) in enumerate([('free64','64 команды',64),('free256','256 команд',256)]):
    ax = fig.add_axes([.08+.48*i,.22,.355,.49])
    step = np.arange(1,n+1)
    ax.plot(step,step,color=blue,lw=2.2,ls='--',label='Полный журнал')
    ax.plot(step,series[tag],color=teal,lw=3,label='Обычные истории')
    if not i:
        ax.plot(step,series['switches'],color=rust,lw=2.5,label='Без перезаписей')
        ax.text(65,72,'70',c=rust,size=11,weight='bold',va='center')
    ax.text(n*1.02,n*.96 if not i else n,str(n),c=blue,size=11,weight='bold',va='center')
    ax.text(n*1.02,series[tag].iloc[-1],f'{series[tag].iloc[-1]:.2f}'.replace('.',','),
            c=teal,size=11,weight='bold',va='center')
    ax.set_title(title,loc='left',size=13,color=ink,weight='bold',pad=8)
    ax.set_xlim(0,n)
    ax.set_xticks(np.arange(0,n+1,n//4))
    ax.set_ylim(0,80 if not i else 275)
    ax.set_yticks([0,20,40,60,80] if not i else [0,64,128,192,256])
    ax.tick_params(length=0,colors=grey,pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#DDE4EB',lw=.8)
    if not i:
        fig.legend(*ax.get_legend_handles_labels(),frameon=False,ncol=3,loc='lower left',
                   bbox_to_anchor=(.05,.079),fontsize=11)
fig.text(.06,.046,'По горизонтали — число команд. В объём трёх списков входят 6 байтов заголовка. Постоянные веса исключены.',
         fontsize=10,color=grey)
fig.savefig(out/'memory.png',dpi=150)
