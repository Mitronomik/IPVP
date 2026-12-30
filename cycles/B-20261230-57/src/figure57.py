"""Reproduce the external illustration from the primary archive."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from run57 import ROOT,read,np
from scipy.optimize import brentq

_,data = read(ROOT/'artifacts/generator_39200606.zip')
ink,teal,blue,red = '#182F44','#007867','#3766AA','#B2341A'
fig = plt.figure(figsize=(12,6.6),facecolor='white')
fig.text(.05,.925,'Как четыре испытания выявили одну ошибку',color=ink,weight='bold',size=21)
fig.text(.05,.865,'Длина блока до и после изменения генератора. Выделены выполненные испытания.',color=ink,size=13)
r = fig.add_axes([.09,.655,.87,.16])
r.set(xlim=(-.6,20.6),ylim=(-.4,1.4))
r.axis('off')
for i,(m,n) in enumerate(zip(data['old'],data['learned_installed'])):
    chosen = n in data['learned_requests'][:,0]
    color = red if chosen else ink
    r.text(i,1,str(m),ha='center',va='center',color=ink,size=12)
    r.text(i,0,str(n),ha='center',va='center',color='white' if chosen else color,
           size=12,weight='bold' if chosen else 'normal',
           bbox=dict(fc=red if chosen else '#ECF1F6',ec='none',boxstyle='round,pad=.27'))
    r.text(i,.55,'↓' if m!=n else '=',ha='center',va='center',color=color,size=13)
for y,t in [(1,'Было'),(0,'Стало')]:
    r.text(-.7,y,t,ha='right',va='center',color=ink,size=11)
fig.text(.05,.56,'Как меняется сигнал перед применением порога',size=15,color=ink,weight='bold')
for i,(key,title) in enumerate([('start','До исправления'),('learned_final','После исправления')]):
    w = data[key]
    ax = fig.add_axes([.078+.486*i,.155,.39,.295])
    def f(x):
        return np.tanh(np.asarray(x)[...,None]*w[:8]+w[8:16])@w[16:32].reshape(8,2)+w[32:]
    x = np.linspace(.065,.078,500)
    l,u = sorted(brentq(lambda z:f(z)[j],x[0],x[-1]) for j in (0,1))
    print(key,l,u,'logits at 1/14',f(1/14))
    ax.set_title(title,loc='left',size=12,color=ink,pad=9)
    ax.axvspan(l,u,alpha=.14,color=teal if i else red)
    ax.axhline(0,color=ink,lw=1)
    ax.axvline(1/14,color=ink,ls=':',lw=1)
    ax.text(1/14,.0117,'1/14',color=ink,ha='center',size=10,backgroundcolor='white')
    for j,c in enumerate([blue,teal]):
        ax.plot(x,f(x)[:,j],color=c,lw=2.4,label=['Решение','Проверка'][j])
        ax.scatter(1/14,f(1/14)[j],s=42,zorder=3,fc=c,ec='white')
    ax.set(xlim=(x[0],x[-1]),ylim=(-.016,.015),xticks=[.066,.069,.072,.075,.078],yticks=[-.01,0,.01])
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink,length=0,pad=6)
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda n,_:f'{n:g}'.replace('.',',')))
    if not i:
        ax.legend(loc='lower left',frameon=False,fontsize=10)
fig.text(.075,.052,'У 1/14 оба сигнала выше нуля.',color=red,size=12)
fig.text(.56,.052,'У 1/14 оба сигнала ниже нуля.',color=teal,size=12)
fig.savefig(ROOT/'results/generator.png',dpi=145)
