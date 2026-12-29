"""Reproduce the two-panel summary using the CSV files only."""
from pathlib import Path
import csv,sys
root=Path(__file__).resolve().parents[1]/'results'
dest=(Path(sys.argv[1]) if len(sys.argv)>1 else root)/'transfer.svg'
def records(file):
    with (root/file).open() as f:
        return [r for r in csv.DictReader(f) if r['group']=='16' and r['mode'] in ('T','F','TF')]
data={r['route']:r for r in records('summary.csv') if r['mode']=='TF'}
fixed=sum(int(r['hit']) for r in records('posthoc.csv'))
n=int(data['learned']['n'])
ink='#172F46'
teal='#00786B'
gray='#536A80'
gold='#A94A15'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="656" viewBox="0 0 1040 656">',
     '<title>ИПВП 35. Открытия на скрытых сочетаниях</title>',
     '<rect width="1040" height="656" fill="#F6F8FB"/>']
def label(x,y,s,size=18,color=ink,bold=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>')
def rect(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')
label(38,42,'ИПВП   /   35       •       13 систем, 208 испытаний с тремя и четырьмя входами',17,gray)
label(38,93,'Где сеть теряет открытия',34,ink,700)
def bar(y,name,value,color):
    label(38,y,name,18)
    rect(440,y-17,470,18,'#DFE6EF')
    rect(440,y-17,round(470*value/n,2),18,color)
    label(997,y,str(value),20,color,700,'end')
for j,(name,key) in enumerate([('Прежние методы не справились','old_miss'),
                               ('Сеть запустила поиск','start'),
                               ('Собрала полезную схему','start_good'),
                               ('Приняла её после проверки','hit')]):
    bar(145+41*j,name,int(data['learned'][key]),teal if j else gray)
rect(38,302,960,2,'#D5DEE8')
label(38,349,'Сколько открытий дали разные способы поиска',24,ink,700)
for j,(name,key) in enumerate([('Исходные схемы без обучения','initial'),
                               ('Случайный поиск, 2 304 схемы','random'),
                               ('Обучение с решением о запуске','learned'),
                               ('Словарь из 63 произведений*',None),
                               ('Обучение с обязательным запуском','forced')]):
    bar(395+41*j,name,int(data[key]['hit']) if key else fixed,teal if key=='learned' else gold if not key else gray)
label(38,613,'* Дополнительный контроль после основного опыта. Словарь задан исследователем.',17,gold)
svg.append('</svg>')
dest.write_text('\n'.join(svg)+'\n')
