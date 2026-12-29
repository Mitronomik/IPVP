"""Generate a comparison with denominators kept separate."""
from pathlib import Path
import csv,sys
folder=Path(__file__).resolve().parents[1]/'results'
def group(name):
    with (folder/name).open() as f:
        return [r for r in csv.DictReader(f) if r['group']=='16']
primary={r['policy']:r for r in group('summary.csv')}
rank={r['method']:r for r in group('rank_summary.csv') if r['metric']=='rescued'}
quota=int(sum(float(s['extra']) for s in group('rank_systems.csv') if s['method']=='audit'))
missed=int(float(primary['old']['missed']))
ink='#183449'
muted='#506578'
green='#007567'
accent='#AD491D'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="700" viewBox="0 0 1040 700">',
     '<title>ИПВП 36. Результаты пересмотра отказов</title>','<rect width="1040" height="700" fill="#F6F8FB"/>']
def label(x,y,s,size=18,color=ink,bold=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>')
def rect(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')
def bar(y,name,value,total,color):
    label(38,y,name)
    rect(458,y-17,435,18,'#DEE7ED')
    rect(458,y-17,round(435*value/total,2),18,color)
    label(997,y,f'{value:.1f}'.replace('.',',').removesuffix(',0'),20,color,700,'end')
label(38,42,'ИПВП   /   36       •       13 систем, 416 сложных задач T и F',17,muted)
label(38,90,'Сколько правил удалось открыть',32,ink,700)
for j,(name,key) in enumerate([('Прежний критерий','old'),('Случайная отмена при том же бюджете','random'),
                               ('Выученный критерий','audit'),('Поиск в каждой задаче','always')]):
    bar(142+40*j,name,float(primary[key]['hits']),416,green if key=='audit' else muted)
label(38,309,'На чистом шуме сеть добавила 67 запусков поиска в 208 задачах.',18,accent,700)
rect(38,334,962,2,'#D5DEE8')
label(38,380,f'Сколько из {missed} пропущенных правил удалось вернуть',25,ink,700)
label(38,417,f'Дополнительная проверка. У каждого способа по {quota} отмен, порог решения отключён.',17,muted)
for j,(name,key) in enumerate([('Случайный выбор','random'),('Обучение только на запусках','starts'),
        ('Перемешанные последствия отказов','shuffle'),('По оценке таблицы из B35','margin'),
        ('Обучение на реальных последствиях','audit')]):
    bar(466+39*j,name,float(rank[key]['total']),missed,green if key=='audit' else muted)
label(38,671,'Для случайного выбора дано ожидание, для перемешивания — среднее по 64 повторам.',17,muted)
svg.append('</svg>')
dest=Path(sys.argv[1]) if len(sys.argv)>1 else folder
(dest/'refusals.svg').write_text('\n'.join(svg)+'\n')
