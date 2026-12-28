"""Generate the figure from archived events and the main-group summaries."""
import sys,csv,zipfile,io
import numpy as np
from pathlib import Path
from html import escape
src=Path('results')
def tab(f):
    with open(src/f) as fh:return [r for r in csv.DictReader(fh) if r['origin']=='16']
def fmt(x):return ('%.2f'%float(x)).replace('.',',')
example=18200000
with zipfile.ZipFile(f'artifacts/cold_{example}.zip') as z:
    def get(x):return np.load(io.BytesIO(z.read(x+'.npy')),allow_pickle=False)
    actions=get('actions')[0,:,0];flags=get('found')[0,:,0];ranks=get('rank')[0]
ink='#162f42';teal='#00786d';blue='#28577d';rust='#b44825';grey='#52677c';light='#dbe4ea'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="1000" viewBox="0 0 1280 1000">',
     '<title>ИПВП 18. Как сеть распределяет перепроверки между четырьмя приборами</title>',
     '<rect width="1280" height="1000" fill="#fafcfc"/>','<g font-family="DejaVu Sans,sans-serif">']
def txt(x,y,text,size=18,color=ink,bold=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{bold}" font-size="{size}" fill="{color}">{escape(text)}</text>')
def line(x,y,r,z,c,w=1):
    svg.append(f'<path d="M{x} {y}L{r} {z}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,col,full):
    svg.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{col if full else "#fafcfc"}" stroke="{col}" stroke-width="2.8"/>')
def box(x,y,w,h,col):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{col}"/>')
txt(54,44,'ИПВП     /     ЦИКЛ 18     •     28 ДЕКАБРЯ 2026',17,teal,700)
txt(54,98,'На что сеть потратила 24 проверки',40,ink,700)
txt(54,143,'Без готового журнала. Первая история системы 18200000. Все приборы исправны в начале опыта.',19,grey)
dot(65,186,teal,True);txt(86,193,'Обнаружено изменение',18,teal,700)
dot(393,186,teal,False);txt(415,193,'Показание подтвердилось',18,grey)
txt(1218,192,'Всего',17,grey,400,'end')
def X(t):return 223+t*9.58
for i in range(4):
    y=241+i*53
    col=teal if ranks[i]>=2 else blue
    txt(55,y+7,'Прибор '+str(i+1),20,col,700)
    line(X(0),y,X(96),y,light,2)
    for t in np.flatnonzero(actions[0]==i):dot(X(t+1),y,col,bool(flags[0,t]))
    txt(1218,y+7,str((actions[0]==i).sum()),23,col,700,'end')
for j in range(0,97,12):txt(X(j),443,str(j),16,grey,anchor='middle')
txt(56,443,'Такт',16,grey)
txt(54,494,'На третьей пробе обнаружилось изменение у прибора 3. Следующую проверку сеть тоже отдала ему.',19,ink)
line(54,533,1224,533,light)
txt(54,586,'Когда накопленный опыт помогает',30,ink,700)
txt(54,624,'Доля устаревших показаний за весь опыт. Чем меньше, тем лучше. В каждом варианте 13 систем × 48 миров.',18,grey)
data=tab('cold/main/summary.csv')
for j,(cond,label) in enumerate([('stable','Свойства постоянны'),('switch','Роли сменились на 49-м такте')]):
    x=54+602*j
    txt(x,684,label,21,ink,700)
    r=next(r for r in data if r['condition']==cond)
    for k,(key,name,col) in enumerate([('live','С опытом',teal if j==0 else rust),('ignore','Без записи',blue)]):
        y=725+57*k
        v=float(r[key])
        txt(x,y+20,name,17,grey)
        box(x+131,y,1500*v,28,col)
        txt(x+140+1500*v,y+21,fmt(100*v)+'%',19,col,700)
    diff=100*(float(r['live'])-float(r['ignore']))
    txt(x,855,('−' if diff<0 else '+')+fmt(abs(diff))+' п. п.',25,teal if j==0 else rust,700)
line(54,897,1224,897,light)
txt(54,939,'Обе копии сети проверяли приборы в одни и те же моменты. Во второй копии результаты проверок',18,grey)
txt(54,967,'не записывались в память. После смены ролей вчерашние приоритеты мешали обнаружить новые ошибки.',18,grey)
svg.append('</g></svg>')
Path(sys.argv[1] if len(sys.argv)>1 else src/'allocation.svg').write_text('\n'.join(svg)+'\n')
