"""Generate the figure from unrounded parent-level rates in the two result tables."""
from pathlib import Path
import csv,sys
from statistics import mean
from xml.sax.saxutils import escape

dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
def group(name):
    with (dest/(name+'systems.csv')).open() as f:
        rows=[r for r in csv.DictReader(f) if r['group']=='main' and r['origin']=='16']
    assert len(rows)==13
    return {k:mean(float(r[k]) for r in rows) for k in rows[0] if k not in ('group','origin')}

base=group('')
extra=group('extra_')
ink,gray,green,rust,blue,light='#142f42','#516679','#007367','#a83d21','#295b98','#e0e7e9'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="780" viewBox="0 0 1180 780">',
     '<rect width="1180" height="780" fill="#fbfaf6"/>','<g font-family="DejaVu Sans,sans-serif">']
def txt(x,y,s,size=16,c=ink,w=400,a='start'):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{a}">{escape(s)}</text>')
def line(x,y,end,v,c=light,width=1,dash='none'):
    out.append(f'<path d="M{x} {y} L{end} {v}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
def rect(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{c}"/>')
def pct(v): return f'{100*v:.2f}%'.replace('.',',')
def bar(x,y,w,v,c):
    rect(x,y-12,w,13,light)
    rect(x,y-12,w*v,13,c)
    txt(x+w+91,y,pct(v),16,c,700,'end')

txt(44,40,'ИПВП    /    ЦИКЛ 30     •     ОСНОВНАЯ ГРУППА ИЗ 13 СИСТЕМ',15,green,700)
txt(44,87,'Когда системе стоит менять модель мира?',34,ink,700)
txt(44,123,'8 систем начали поиск при обеих постоянных переменах. Полный зачёт прошли 5 при пороге 10.',19,gray)
line(44,150,1136,150,ink)
txt(44,195,'30   /   Точность действий после изменения среды',22,ink,700)
txt(378,235,'Сдвиг начала шкалы',17,gray,700)
txt(798,235,'Разворот правила',17,gray,700)
for i,(k,label,c) in enumerate([('old','Сохранить старую модель',gray),('policy','Фактическое решение агента',green),
                               ('new','Всегда строить и заменять',blue),('refit','Дообучить прежнюю сеть',gray)]):
    y=276+i*41
    txt(44,y,label,17,c,700 if k=='policy' else 400)
    for x,m in [(378,'D'),(798,'R')]:
        bar(x,y,245,base[m+'_'+k],c)
txt(44,440,'Контроли используют те же сцены. Принудительная замена включает случаи, где агент сам отказался от поиска.',16,gray)
line(44,465,1136,465,ink)
txt(44,505,'30А   /   Удалось ли отличить смену правила от случайного шума?',22,ink,700)
txt(44,538,'Доля верных решений о начале поиска при равном числе эпизодов двух типов. Свежие сцены тех же систем.',16,gray)
for i,(key,label) in enumerate([('00','Исходный контроллер'),('01','Добавлен разброс успеха по действиям'),
                                 ('10','Разнообразнее опыт'),('11','Оба изменения вместе')]):
    y=583+40*i
    c=green if key=='11' else blue
    txt(44,y,label,17,ink,700 if key=='11' else 400)
    bar(480,y,560,extra['v'+key+'_balanced'],c)
line(760,557,760,716,rust,1.5,'5 4')
txt(760,745,'50%   /   одинаковый ответ в обоих режимах',15,rust,400,'middle')
out.append('</g></svg>')
(dest/'transition.svg').write_text('\n'.join(out)+'\n')
