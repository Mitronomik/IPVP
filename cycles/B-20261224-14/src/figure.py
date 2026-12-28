"""Generate a small, dependency-free SVG from frozen main results."""
import csv,sys,html,json
from pathlib import Path
def data(path):return list(csv.DictReader(Path(path).open()))
def number(x,d=1):return ('%.*f'%(d,x)).replace('.',',')
models=['.','control-both','value-both']
values={model:{(r['case'],r['metric']):float(r['mean']) for r in data(Path(model)/'results/main/conditions-summary.csv')} for model in models}
counts=[json.loads((Path(n)/'results/main/decision.json').read_text())['counts']['joint'] for n in models]
late={r['case']:float(r['mean']) for r in data('results/comparison/main/late-summary.csv') if r['model']=='value-both' and r['metric']=='corrupt_mse'}
blue='#22658c';red='#bd482e';green='#057a68';black='#172e3c';muted='#465f70';line='#d5dfe6';paper='#fbfcfa'
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="769" viewBox="0 0 1150 769" font-family="DejaVu Sans, sans-serif">','<title>Новая проверка при шести общих ошибках</title>']
def rect(x,y,w,h,fill):parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
def text(x,y,s,size=18,color=black,bold=False,anchor='start'):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" fill="{color}">{html.escape(s)}</text>')
rect(0,0,1150,769,paper)
text(37,39,'ИПВП   /   14     •     ОСНОВНЫЕ ЗАПУСКИ     •     ШЕСТЬ ОБЩИХ ПОМЕХ',15,muted,True)
text(36,84,'Когда сеть меняет способ проверки',34,black,True)
text(37,118,'Средние по 16 обучениям. Два последних варианта испытаны на одних и тех же новых данных.',18,muted)
for i,(label,color) in enumerate([('Проба при ошибке',blue),('Проба на исправном',red),('Успешная новая настройка',green)]):
    x=39+i*331
    rect(x,149,15,15,color);text(x+24,163,label,17,color,True)
for pos,m in enumerate(models):
    y=205+pos*99;rect(37,y-19,1073,1,line)
    text(38,y+17,['Исходная сеть','После практики','С оценкой пользы'][pos],20,black,True)
    text(38,y+44,['Серия 14','14U, контроль','14U, опыт'][pos],16,muted)
    for n,(case,key,color) in enumerate([('bad6','probe',blue),('ok6','probe',red),('bad6','worked',green)]):
        v=values[m][case,key];yy=y-6+24*n
        rect(288,yy,492,13,'#e5ebef');rect(288,yy,492*v,13,color)
        text(801,yy+13,number(v*100)+'%',17,color,True)
    text(1004,y+17,str(counts[pos])+' из 16',21,black,True,'middle')
    text(1004,y+44,'все критерии',16,muted,False,'middle')
rect(37,486,1073,1,line)
text(37,524,'Что происходит, если последняя проверка тоже ошибается',23,black,True)
text(38,555,'Средний квадрат ошибки в 14U. Меньше означает точнее.',17,muted)
for k,(label,v,color) in enumerate([('Старый способ',values['value-both']['bad6','old_mse'],muted),('Независимый поздний замер',values['value-both']['bad6','mse'],green),('Та же ошибка в позднем замере',late['bad6'],red),('Линейная регрессия¹',values['value-both']['bad6','regression_mse'],blue)]):
    y=586+36*k
    text(38,y+8,label,17)
    rect(390,y-7,575,17,'#e5ebef');rect(390,y-7,575*v/1.5,17,color)
    text(996,y+8,number(v,4),17,color,True)
text(38,744,'¹ Расчёт с независимым поздним замером и заранее заданным правилом сложения эффектов.',16,muted)
parts.append('</svg>')
Path(sys.argv[1] if len(sys.argv)>1 else 'results/program.svg').write_text('\n'.join(parts)+'\n')
