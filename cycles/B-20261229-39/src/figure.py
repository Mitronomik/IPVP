"""Render observed B39A choices and post hoc block 29 sensitivity as SVG."""
from pathlib import Path
import csv,sys
folder=Path(__file__).resolve().parents[1]/'results'
def rows(name):
    with (folder/name).open() as f:
        return [r for r in csv.DictReader(f) if r['group']=='16' and r['world']=='shift']
trace=rows('habit_trace.csv')
memory=rows('memory.csv')
def mean(items,field):
    assert len(items)==13
    return sum(float(r[field]) for r in items)/13
dest=Path(sys.argv[1]) if len(sys.argv)>1 else folder
ink='#16324A'
grey='#516780'
teal='#00796B'
rust='#AE511F'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="814" viewBox="0 0 1060 814">',
     '<title>ИПВП 39А. Перенос наблюдения после изменения времени события</title>',
     '<rect width="1060" height="814" fill="#F8FAFC"/>']
def label(x,y,s,size=18,color=ink,bold=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>')
def rect(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
label(38,40,'ИПВП   /   39А       •       13 систем, 6 656 историй сдвига',17,grey)
label(38,88,'Сколько времени занимает смена привычки',33,ink,700)
label(38,124,'Событие сместилось между блоками 20 и 21. В каждом блоке сеть выбирала одну проверку.',18,ink)
def x(t): return round(92+(t-21)*43.3,1)
def y(f): return round(406-235*f,2)
rect(x(21),171,x(29)-x(21),235,'#E7EFF7')
for p in [0,.25,.5,.75,1]:
    rect(x(21),y(p),x(42)-x(21),1,'#C6D4E1')
    label(76,y(p)+6,str(round(p*100))+'%',16,grey,400,'end')
for j in [21,23,25,27,29,31,33,35,37,39,42]:
    label(x(j),434,j,16,grey,400,'middle')
label(x(25),271,'Первые восемь проверок',17,grey,700,'middle')
rect(x(29),164,2,242,grey)
for metric,color in [('old',rust),('hit',teal)]:
    points=[]
    for j in range(21,43):
        val=mean([r for r in trace if int(r['block'])==j],metric)
        points.append(str(x(j))+','+str(y(val)))
        if j in (29,42):
            svg.append(f'<circle cx="{x(j)}" cy="{y(val)}" r="5" fill="{color}"/>')
    svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="4" stroke-linejoin="round"/>')
for i,(txt,col) in enumerate([('Проверка в прежнее время',rust),('Попадание в событие',teal)]):
    rect(94+395*i,466,32,5,col)
    label(138+395*i,475,txt,17,col,700)
label(1009,475,'Блок',16,grey,400,'end')
rect(38,500,980,2,'#D6E1EC')
label(38,542,'Какая доля решений сохранила прежнее время в блоке 29',23,ink,700)
label(38,578,'Меняем только доступ к прошлым ответам. Восемь последних наблюдений остаются теми же.',17,grey)
for k,(arm,title,col) in enumerate([('full','Вся история из 20 наблюдений',rust),('hide_old_positive','Скрыты прежние успехи',teal),('hide_old_negative','Скрыты прежние неудачи',rust)]):
    v=mean([r for r in memory if r['condition']==arm],'retain')
    top=604+46*k
    label(38,top+19,title,17)
    rect(373,top,526,24,'#E2EAF2')
    rect(373,top,round(526*v,3),24,col)
    label(1019,top+19,('%0.2f'%(100*v)).replace('.',',')+'%',18,col,700,'end')
label(38,774,'Внизу показан дополнительный расчёт одного решения. Самостоятельное забывание здесь не проверялось.',16,grey)
svg.append('</svg>')
(dest/'habit.svg').write_text('\n'.join(svg)+'\n')
