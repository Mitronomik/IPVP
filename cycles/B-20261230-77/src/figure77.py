"""Plot the two continuations and the paired change in realized loss."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from train77 import np,OUT
x = pd.read_csv(OUT/'divergence.csv').query("tag=='net' and step>=29")
s = pd.read_csv(OUT/'intervals.csv')
dark,teal,gray,red,blue = '#132F49','#06776C','#526C83','#B24927','#3867A2'
plt.rcParams.update({'text.color':dark,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b) = plt.subplots(1,2,figsize=(14,6.6),gridspec_kw={'width_ratios':[1.55,1]})
fig.subplots_adjust(left=.07,right=.95,top=.707,bottom=.233,wspace=.25)
fig.text(.038,.90,'Сеть возвращалась к прежней стратегии быстрее, чем в № 76',weight='bold',size=20)
fig.text(.039,.82,'№ 77    /    8 обучений    ·    256 парных линий с двумя вариантами исходных цен    ·    64 проверки в каждой серии',size=12,color=gray)
a.set_title('Доля проверок по исходной стратегии',loc='left',size=14,weight='bold',pad=19)
a.set_axisbelow(True)
a.grid(axis='y',color='#dfe6ea')
a.axvspan(36.5,42.5,color='#E5EEF4')
a.axvline(43,ls='--',color=gray,lw=1)
a.text(43.6,88,'Первый различимый результат',color=gray,fontsize=10)
a.text(39.5,77,'Общее\nначало',ha='center',color=blue,weight='bold',size=10)
for key,left,right,c in [('restored',29,43,blue),('restored',43,64,teal),('temporary',43,64,red)]:
    z = x[x.step.between(left,right)]
    a.plot(z.step,z[key]*100,lw=2.7,color=c,marker='o',ms=3)
a.text(52,59,'Устойчивый возврат',color=teal,weight='bold',size=11)
a.text(52,19,'Временное улучшение',color=red,weight='bold',size=11)
a.set(xlim=(29,64.5),ylim=(0,100),xticks=[29,33,37,43,48,53,58,64],
      yticks=[0,25,50,75,100],yticklabels=['0%','25%','50%','75%','100%'])
a.tick_params(length=0,pad=6)
a.set_xlabel('Шаг серии',labelpad=9)
b.set_title('Разница потерь с № 76 за шаг',loc='left',size=14,weight='bold',pad=19)
b.axvline(0,color=gray,ls='--',lw=1)
for y,(sc,title,c) in enumerate([('brief','Временное улучшение',red),('return','Устойчивый возврат',teal)]):
    z=s[(s.scene==sc)&(s.metric=='loss_vs_old_post')].iloc[0]
    b.text(-.078,y+.31,title,weight='bold',fontsize=11,bbox=dict(facecolor='white',edgecolor='none',pad=2))
    b.hlines(y,z.low,z.high,color=c,lw=3)
    b.scatter(z['mean'],y,color=c,s=62)
    b.text(z['mean'],y-.25,f"{z['mean']:+.3f}".replace('.',','),color=c,weight='bold',ha='center',size=12)
b.set(ylim=(-.55,1.56),xlim=(-.08,.08),xticks=[-.08,-.04,0,.04,.08],yticks=[],
      xticklabels=['−0,08','−0,04','0','+0,04','+0,08'])
b.tick_params(length=0,pad=6)
b.set_xlabel('Меньше потерь                 Больше потерь',labelpad=9)
fig.text(.04,.055,'Действия совпадали до шага 43 включительно. Справа показаны шаги 43–64 и 95% интервалы при повторной выборке целых линий.',size=11,color=gray)
fig.savefig(OUT/'figure.png',dpi=150)
