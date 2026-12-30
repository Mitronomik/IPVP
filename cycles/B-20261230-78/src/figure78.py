"""Confirmation panel only. Accuracy over time and paired early memory effects."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train78 import np,OUT
import pandas as pd
d = pd.read_csv(OUT/'timing.csv').query("panel=='confirm' and tag=='net' and step>=37")
m = pd.read_csv(OUT/'memory.csv').query("panel=='confirm' and control=='reset' and window=='first'")
dark,teal,gray,red,blue = '#132F49','#06776C','#526C83','#B24927','#3867A2'
plt.rcParams.update({'text.color':dark,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b) = plt.subplots(1,2,figsize=(14,6.6),gridspec_kw={'width_ratios':[1.25,1]})
fig.subplots_adjust(left=.066,right=.95,top=.707,bottom=.233,wspace=.25)
fig.text(.038,.90,'При частичном возврате прошлый опыт и помогал, и мешал',weight='bold',size=20)
fig.text(.039,.82,'№ 78    /    Повторная выборка    ·    8 обучений    ·    128 линий по 4 исходных режима    ·    64 проверки за серию',size=12,color=gray)
a.set_title('Обе части решения выбраны верно',loc='left',size=14,weight='bold',pad=19)
a.set_axisbelow(True)
a.grid(axis='y',color='#dfe6ea')
a.axvspan(36.5,44.5,color='#E5EEF4')
for key,title,c,style in [('source','Вернулась надёжность',teal,'-'),('price','Вернулись цены',blue,'--')]:
    z = d[d.scene==key]
    a.plot(z.step,z.correct*100,lw=2.3,color=c,marker='o',ms=3,ls=style,label=title)
a.text(37.1,88,'Первые 8 шагов',color=gray,size=10)
a.set(xlim=(36.5,64.5),ylim=(0,100),xticks=[37,40,44,48,52,56,60,64],
      yticks=[0,25,50,75,100],yticklabels=['0%','25%','50%','75%','100%'])
a.tick_params(length=0,pad=6)
a.set_xlabel('Шаг серии',labelpad=9)
a.legend(loc='lower right',frameon=False,fontsize=10)
b.set_title('Влияние раннего опыта на шагах 37–44',loc='left',size=13.5,weight='bold',pad=19)
b.axvline(0,color=gray,ls='--',lw=1)
for y,(sc,title) in enumerate([('price','Вернулись только цены'),('source','Вернулась только надёжность')]):
    b.text(-5.3,y+.32,title,weight='bold',fontsize=11.5,bbox=dict(facecolor='white',edgecolor='none',pad=2))
    for metric,label,c in [('kept','Прежняя часть',teal),('other','Новая часть',red)]:
        row=m[(m.scene==sc)&(m.metric==metric)].iloc[0]
        val = row.net_minus_control*100
        b.hlines(y,row.low*100,row.high*100,color=c,lw=3)
        b.scatter(val,y,color=c,s=62)
        b.text(val,y-.24,f"{val:+.2f}".replace('.',','),color=c,weight='bold',ha='center',size=12)
        b.text(val,y-.40,'Выбор источника' if (metric=='kept')==(sc=='source') else 'Выбор знака',color=c,ha='center',size=10)
b.set(ylim=(-.57,1.56),xlim=(-5.5,7.3),xticks=[-4,-2,0,2,4,6],yticks=[])
b.tick_params(length=0,pad=6)
b.set_xlabel('Изменение точности относительно сброса памяти, п. п.',labelpad=10,fontsize=10.5)
fig.text(.04,.04,'Справа показаны эффекты сохранения памяти первых 16 шагов и парные 95% интервалы. Наблюдения на шагах 17–36 совпадают.',size=11,color=gray)
fig.savefig(OUT/'figure.png',dpi=150)
