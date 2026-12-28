"""Reproducible Russian summary of 17 and 17R. Exact group means and counts."""
from pathlib import Path
import csv,statistics,sys
from html import escape
src=Path('results/long/main')
def table(name):
    with open(src/(name+'.csv')) as f:return [r for r in csv.DictReader(f) if r['stratum']=='16']
def count(c,label,h):
    a,=[r for r in table('summary') if r['mode']==label and r['controller']==c and int(r['horizon'])==h]
    return a['complete'],a['passed']
curves=table('curves')
teal='#00786d';blue='#244c73';rust='#af4c20';grey='#52677c';ink='#162f42';light='#d8e3e7'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="915" viewBox="0 0 1280 915">',
     '<title>ИПВП, цикл 17. Возврат после скрытого восстановления проверки</title>',
     '<rect width="1280" height="915" fill="#fafcfc"/>','<g font-family="DejaVu Sans,sans-serif">']
def txt(x,y,text,size=18,color=ink,bold=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{bold}" font-size="{size}" fill="{color}">{escape(text)}</text>')
def line(x,y,r,z,c,w=1,dash='none'):
    svg.append(f'<path d="M{x} {y}L{r} {z}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
txt(54,44,'ИПВП     /     ЦИКЛ 17 И 17R     •     28 ДЕКАБРЯ 2026',17,teal,700)
txt(54,97,'Как быстро сеть вернулась к прежней проверке',38,ink,700)
txt(54,140,'Доля выборов прежнего прибора в 52 историях. Каждая точка объединяет 16 пакетов по 96 предметов.',19,grey)
for x,col,label in [(55,teal,'Сеть с памятью'),(333,blue,'Проверки по расписанию'),(734,rust,'Сеть с памятью без ремонта прибора')]:
    line(x,181,x+35,181,col,5)
    txt(x+48,188,label,18,col,700)
def X(t):return 121+1091*t/768
def Y(v):return 509-274*v
svg.append(f'<rect x="121" y="235" width="{X(192)-121}" height="274" fill="#e2f1ef"/>')
for v in [0,.25,.5,.75,1]:
    line(121,Y(v),1212,Y(v),light)
    txt(105,Y(v)+6,str(int(v*100))+'%',16,grey,anchor='end')
for t in range(0,769,96):txt(X(t),538,str(t),17,grey,anchor='middle')
line(X(192),222,X(192),512,grey,1.8,'5 4')
txt(136,270,'Основной опыт',17,teal,700)
txt(415,221,'Продление на тех же системах',16,grey)
for name,key,color in [('periodic','restored',blue),('memory','restored',teal),('memory','permanent',rust)]:
    points=[]
    for end in range(16,769,16):
        a=[float(r[key]) for r in curves if r['controller']==name and int(r['end'])==end]
        assert len(a)==13
        points+=['%.2f,%.2f'%(X(t),Y(statistics.mean(a))) for t in (end-16,end)]
    svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3.5" stroke-linejoin="round"/>')
txt(667,569,'Пакеты с момента возможного ремонта',17,grey,anchor='middle')
txt(54,625,'Сколько историй прошли все три этапа',25,ink,700)
txt(54,659,'Отказ от неисправного прибора, освоение замены и избирательный возврат',18,grey)
for j,(name,mode,n,desc,col) in enumerate([('continued','free',192,'Исходный выбор',ink),('memory','free',192,'Память',teal),('memory','free',768,'Память',teal),('periodic','free',768,'Расписание',blue),('memory','prompt',192,'Память + 1 проба',rust)]):
    x=55+j*240
    val,passed=count(name,mode,n)
    txt(x,712,desc,18,col,700)
    txt(x,762,val+' / 52',33,col,700)
    txt(x,797,str(n)+' пакетов',17,grey)
line(54,828,1224,828,light)
txt(54,863,'В последнем столбце первый замер назначен извне. Это контроль с подсказкой.',17,grey)
txt(54,892,'Единица анализа – система. У каждой из 13 систем четыре истории. Порог – три успешные истории из четырёх.',17,grey)
svg.append('</g></svg>')
Path(sys.argv[1] if len(sys.argv)>1 else 'results/return.svg').write_text('\n'.join(svg)+'\n')
