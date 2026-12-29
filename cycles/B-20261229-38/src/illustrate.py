"""Reproduce the observed activity and timing diagnostic from CSV only."""
import csv,sys
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'results'
dest=Path(sys.argv[1]) if len(sys.argv)>1 else src
def rows(name):
    with (src/name).open() as f:
        return [r for r in csv.DictReader(f) if r['group']=='16']
trace=rows('profiles.csv')
d={r['arm']:float(r['mean']) for r in rows('probe_summary.csv') if r['metric']=='next5'}
ink='#16324A'
grey='#516780'
teal='#087765'
rust='#AE511F'
blue='#275DA6'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="814" viewBox="0 0 1060 814">',
     '<title>ИПВП 38. Пауза, возобновление и роль первой пробы</title>',
     '<rect width="1060" height="814" fill="#F8FAFC"/>']
def label(x,y,s,size=18,color=ink,bold=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>')
def rect(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
label(38,40,'ИПВП   /   38       •       13 систем, по 1 664 эпизода на сценарий',17,grey)
label(38,88,'Когда сеть снова начинает искать',34,ink,700)
label(38,124,'Доля эпизодов с исследованием на каждом ходу',19,ink)
def x(t): return round(92+(t-1)*19.5,2)
def y(f): return round(408-235*f,2)
rect(x(6.5),166,x(24.5)-x(6.5),242,'#E6EDF5')
for p in [0,.25,.5,.75,1]:
    rect(x(1),y(p),x(48)-x(1),1,'#C6D4E1')
    label(76,y(p)+6,str(round(p*100))+'%',16,grey,400,'end')
for j in [1,6,12,18,24,30,36,42,48]:
    label(x(j),434,j,16,grey,400,'middle')
label(x(15.5),201,'Шум в обоих мирах',16,grey,700,'middle')
label(x(25),156,'Возврат с хода 25 в одном мире',16,teal,700)
rect(x(24.5),166,2,242,teal)
for scene,color in [('back25',teal),('dry',rust)]:
    points=[]
    for j in range(1,49):
        vals=[float(r['probes']) for r in trace if r['scene']==scene and int(r['slot'])==j]
        assert len(vals)==13
        points.append(str(x(j))+','+str(y(sum(vals)/len(vals))))
    if scene=='dry': points=points[24:]
    dash='stroke-dasharray="7 5"' if scene=='dry' else ''
    svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="4" stroke-linejoin="round" {dash}/>')
for i,(txt,col) in enumerate([('Возможности вернулись',teal),('Шум сохранился',rust)]):
    rect(94+365*i,466,32,5,col)
    label(138+365*i,475,txt,17,col,700)
label(1009,475,'Ход',16,grey,400,'end')
rect(38,500,980,2,'#D6E1EC')
label(38,545,'Что меняет одна проба в момент возврата',25,ink,700)
label(38,579,'Дополнительная серия 38А. Среднее число самостоятельных проб за следующие пять ходов.',17,grey)
for k,(arm,title,col) in enumerate([('natural','Свободный выбор',blue),('forced','Задан момент, отклик настоящий',teal),('sham','Задан момент, отклик из шума',rust)]):
    top=604+46*k
    label(38,top+19,title,17)
    rect(382,top,526,24,'#E2EAF2')
    rect(382,top,round(526*d[arm]/5,3),24,col)
    label(1019,top+19,('%0.4f'%d[arm] if d[arm]<.01 else '%0.2f'%d[arm]).replace('.',','),18,col,700,'end')
label(38,774,'Первый ход после перемены исключён из этих пяти. Верхняя и нижняя серии используют разные задачи.',16,grey)
svg.append('</svg>')
(dest/'pause.svg').write_text('\n'.join(svg)+'\n')
