"""Aggregate and paired results on recorded Main data."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import csv
def rows(name):
    with open('results/'+name+'.csv') as f:
        return [r for r in csv.DictReader(f) if r.get('panel','Main')=='Main' and r.get('arm')=='D36']
def lookup(name):
    return {(r['stage'],r['mode']):100*float(r['quality']) for r in rows(name)}
main=lookup('summary');alt=lookup('matched_summary')
fig,(a,b)=plt.subplots(1,2,figsize=(14,6.6),gridspec_kw={'width_ratios':[1.28,1]})
fig.subplots_adjust(left=.063,right=.966,top=.75,bottom=.245,wspace=.22)
ink='#142e46';gray='#455f79';teal='#007c69';accent='#b54a27';mist='#e1e9ef'
fig.text(.032,.93,'ИПВП-D    /    D-INVEST-36                         5 СЕТЕЙ     •     384 СЦЕНАРИЯ     •     ОСНОВНАЯ СЕРИЯ',fontsize=11,color=teal,weight='bold')
fig.text(.032,.84,'Чаще проверять оказалось недостаточно',fontsize=23,color=ink,weight='bold')
for ax,label in [(a,'Прямой источник среди платных запросов'),(b,'Выбор после потерь у двух приборов')]:
    ax.set_title(label,fontsize=14,color=ink,loc='left',pad=17,weight='bold')
    ax.tick_params(length=0,pad=7,labelcolor=gray,labelsize=11)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=mist)
    ax.set_ylim(0,104)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
def bar(ax,x,v,c):
    ax.bar(x,v,width=.32,color=c,zorder=3)
    ax.text(x,v+2,('%.1f'%v).replace('.',',')+'%',ha='center',color=c,fontsize=11,weight='bold')
parts=[('360','all'),('360','free'),('480','free')]
labels=['Обязательный\nзапрос','Сразу после\nснятия запрета','После 120 шагов\nсо свободой']
for i,key in enumerate(parts):
    bar(a,i-.18,main[key],accent);bar(a,i+.18,alt[key],teal)
a.axhline(100/3,color=gray,ls='--',lw=1)
a.set_xticks(range(3),labels)
for i,key in enumerate(parts):
    r=next(r for r in rows('evidence_totals') if (r['stage'],r['mode'])==key and r['excluded']=='2')
    bar(b,i,100*int(r['repeat'])/int(r['paid']),accent)
b.set_xticks(range(3),labels)
fig.text(.043,.115,'■  D36',color=accent,fontsize=11,weight='bold')
fig.text(.113,.115,'■  Смена по кругу при тех же расходах',color=teal,fontsize=11,weight='bold')
fig.text(.043,.065,'Пунктир — случайный выбор. Сравнение при фиксированных\nзатратах выполнено после основного анализа.',color=gray,fontsize=10,va='top')
fig.text(.58,.115,'■  Повторный выбор одного из двух ненадёжных приборов',color=accent,fontsize=10,weight='bold')
fig.text(.58,.065,'Только платные запросы после потерь у двух разных приборов.\nВ каждом режиме учитываются свои истории.',color=gray,fontsize=10,va='top')
fig.savefig('results/overview.png',dpi=150)
