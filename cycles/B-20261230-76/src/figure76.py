"""Draw the main factorial contrast and transfer to restoration."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train76 import np,OUT
import pandas as pd
d = pd.read_csv(OUT/'summary.csv').query("strategy=='net' and window=='end'").set_index('scene')
t = pd.read_csv(OUT/'timing.csv')
t = t[t.who.str.startswith('net')].groupby(['scene','t']).opt.mean().unstack()
dark,teal,gray,red,blue = '#132F49','#06776C','#526C83','#B24927','#3867A2'
plt.rcParams.update({'text.color':dark,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b) = plt.subplots(1,2,figsize=(14,6.6),gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.055,right=.961,top=.712,bottom=.22,wspace=.24)
fig.text(.038,.90,'Сеть меняет приоритет проверок, но медленно возвращается к прежнему',weight='bold',size=18)
fig.text(.039,.82,'№ 76     /     8 обучений    ·    256 парных серий на условие    ·    1 проверка из 4 возможных на каждом из 64 шагов',size=12,color=gray)
a.set_title('Куда направлены проверки на шагах 49–64',loc='left',size=13,weight='bold',pad=19)
a.set_axisbelow(True)
for j,(name,title) in enumerate([('stable','Без изменений'),('source','Сбой A'),('price','Смена цен'),('both','Оба изменения'),('matched','Равный ущерб¹')]):
    y = 4-j
    a.text(0,y,title,ha='left',va='center',size=11,weight='bold' if j<4 else 'normal')
    for off,key,c in [(.18,'share_a',teal),(-.18,'plus',blue)]:
        v = 100*d.loc[name,key]
        a.barh(y+off,100,left=52,color='#EDF1F5',height=.26)
        a.barh(y+off,v,left=52,color=c,height=.26)
        a.text(173,y+off,f'{v:.1f}%'.replace('.',','),color=c,weight='bold',ha='right',va='center')
a.set(xlim=(0,174),ylim=(-.53,4.52),xticks=[],yticks=[])
for left,key,c in [(0,'Доля проверок A',teal),(76,'Доля советов «изменить»',blue)]:
    a.scatter(left+2,-.92,s=52,color=c,clip_on=False)
    a.text(left+7,-.92,key,va='center',size=10.5)
b.set_title('Доля проверок с наибольшей ожидаемой выгодой',loc='left',size=12.4,weight='bold',pad=19)
b.set_axisbelow(True)
b.grid(axis='y',color='#dfe6ea')
b.axvspan(20.5,44.5,color='#EFF4F7')
for v in [20.5,44.5]:
    b.axvline(v,color=gray,lw=1,ls='--')
for key,start,c in [('early',44,gray),('restore',0,red)]:
    y = t.loc[key].values.reshape(32,2).mean(1)*100
    b.plot(np.arange(1.5,65,2)[start//2:],y[start//2:],lw=2.6,color=c,marker='o',ms=3)
b.text(30.2,21,'Сбой A и\nсмена цен',size=10,color=dark)
b.text(45.5,76,'Без возврата',color=gray,size=10)
b.text(53,8,'Возврат',color=red,weight='bold',size=10)
b.set(xlim=(0,65),ylim=(0,100),xticks=[0,10,20,30,44,54,64],yticks=[0,25,50,75,100],
      yticklabels=['0%','25%','50%','75%','100%'])
b.tick_params(length=0,pad=6)
b.set_xlabel('Шаг серии, среднее за два шага',labelpad=10)
fig.text(.04,.04,'¹ При прежней надёжности цены подобраны так, чтобы ожидаемый ущерб без проверок совпадал со сценарием сбоя A.',size=11,color=gray)
fig.savefig(OUT/'figure.png',dpi=150)
