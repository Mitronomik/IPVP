"""Plot the prespecified line-level means and each line separately."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from score60 import pd,OUT,np

df = pd.read_csv(OUT/'lines.csv')
summary = pd.read_csv(OUT/'summary.csv')
ink,gray,green,orange = '#16344A','#627584','#037566','#AB570C'
fig = plt.figure(figsize=(12,6.1),facecolor='white')
fig.text(.045,.911,'Когда обновление прогноза меняет исход испытания',size=20,color=ink,weight='bold')
fig.text(.045,.85,'Доля подтверждённых сбоев. Каждая из 11 тестовых линий имеет одинаковый вес.',size=12,color=ink)
ax = fig.add_axes([.125,.17,.345,.535])
t = df.query("subset=='surprise'").pivot(index='seed',columns='arm',values='success').sort_values('keep')
ax.set_title('При неожиданном результате',loc='left',pad=15,color=ink,size=13,weight='bold')
for i,(k,r) in enumerate(t.iterrows()):
    ax.plot([100*r.keep,100*r.revise],[i,i],color='#C3D0D9',lw=2,zorder=1)
    ax.scatter(100*r.keep,i,facecolor='white',edgecolor=orange,s=55,lw=1.8,zorder=2)
    ax.scatter(100*r.revise,i,color=green,s=27,zorder=3)
ax.set_yticks(range(len(t)),t.index.astype(str))
ax.set_xlim(35,103)
ax.set_xticks([40,60,80,100],['40%','60%','80%','100%'])
ax.set_ylim(-.6,len(t)-.4)
ax.grid(axis='x',lw=.6,color='#E4EAED')
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.tick_params(colors=gray,length=0,labelsize=10,pad=6)
fig.text(.045,.059,'○  Сохранить план',color=orange,size=12)
fig.text(.246,.059,'●  Пересмотреть план',color=green,size=12)
b = fig.add_axes([.55,.17,.41,.535])
b.axis('off')
b.set_title('Сравнение условий',loc='left',pad=15,color=ink,size=13,weight='bold')
b.text(.69,.94,'Сохранить',color=orange,ha='right',size=11)
b.text(1,.94,'Пересмотреть',color=green,ha='right',size=11)
for i,(key,label) in enumerate([('stable','Прежние веса'),('surprise','Неожиданный результат'),
              ('mixture','Смесь 80/20'),('partial','Уточнение профиля')]):
    y = .79-i*.19
    b.axhline(y+.09,color='#D7E1E5',lw=.8)
    b.text(0,y,label,size=11,color=ink,va='center')
    for x,tag,color in [(.69,'keep',orange),(1,'revise',green)]:
        rate = 100*summary.query("subset==@key and arm==@tag").success.item()
        b.text(x,y,f'{rate:.2f}%'.replace('.',','),size=13,color=color,ha='right',va='center',weight='bold')
b.text(0,.01,'Во всех условиях на эпизод выделены две правки\nи одно реальное испытание.',color=gray,size=11)
fig.savefig(OUT/'replan.png',dpi=150)
