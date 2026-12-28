"""One recorded test tree and the primary contrasts. No invented outcomes."""
from pathlib import Path
import csv,sys
from cohort import ROOT
from learner import read,candidates

def metrics(dest,name):
    with (dest/name).open() as f:
        return {r['metric']:float(r['mean']) for r in csv.DictReader(f) if r['group']=='16'}

def draw(dest):
    a=metrics(dest,'summary.csv')
    b=metrics(dest,'value_summary.csv')
    d=read(ROOT/'artifacts/trial_23200000.zip')[1]
    trace=d['active'][0]
    assert (trace[:,4]==[0,1,2,3]).all()
    pairs=candidates(8)+1
    def contacts(j):
        return ' + '.join(map(str,pairs[j]))
    navy,body,green,orange,light='#16334A','#465E72','#007364','#AA4829','#E9F0F5'
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="940" viewBox="0 0 1140 940">',
         '<title>ИПВП, цикл 23. Выбор опыта после первого наблюдения</title>']
    def text(x,y,label,size=18,c=navy,w=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}">{label}</text>')
    def box(x,y,w,h,c,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def edge(x,y,a,b):
        out.append(f'<path d="M{x} {y}L{a} {b}" stroke="#7993A5" stroke-width="2"/>')
    def bar(y,label,v,color):
        text(44,y+6,label,18)
        box(530,y-9,426,17,light,4)
        box(530,y-9,426*v,17,color,4)
        text(1090,y+7,f'{100*v:.2f}%'.replace('.',','),20,color,700,'end')
    box(0,0,1140,940,'#FFFFFF')
    text(44,40,'ИПВП    /    ЦИКЛ 23      •      13 ОСНОВНЫХ СИСТЕМ',16,green,700)
    text(44,92,'Как сеть выбирала вторую проверку',37,navy,700)
    text(44,128,'Пример из первой схемы системы 23200000. Числа на цветных плашках – контакты для замыкания.',17,body)
    box(455,158,230,51,navy,10)
    text(570,192,contacts(trace[0,0]),24,'white',700,'middle')
    for j in (0,1):
        segment=trace[trace[:,1]==j]
        x=305+530*j
        edge(570,209,x,253)
        box(x-106,226,212,29,'#FFFFFF',8)
        text(x,247,'Лампа горит' if j else 'Лампа не горит',17,body,400,'middle')
        box(x-96,260,192,49,green,9)
        text(x,292,contacts(segment[0,2]),23,'white',700,'middle')
        for k in (0,1):
            t=x-119+238*k
            edge(x,309,t,343)
            box(t-68,329,136,25,'#FFFFFF')
            text(t,348,'горит' if k else 'не горит',15,body,400,'middle')
            box(t-87,358,174,43,light,7)
            text(t,386,'Модуль '+str(1+segment[segment[:,3]==k,4].item()),18,navy,700,'middle')
    text(44,452,'Как часто удалось однозначно определить причину',24,navy,700)
    text(44,482,'Схемы с развилкой. Угаданные ответы без достаточных оснований исключены.',17,body)
    bar(522,'Одна проверка, выбранная сетью',a['fork_one_identified'],body)
    bar(562,'Две случайные проверки',a['fork_random_pair_identified'],body)
    bar(602,'Предел двух заранее выбранных проверок',.5,navy)
    bar(642,'Вторая проверка зависит от первой',a['fork_active_identified'],green)
    box(44,679,1050,2,light)
    text(44,722,'Когда сеть платила за ещё одну проверку',24,navy,700)
    text(44,752,'В обоих случаях остались две версии. Стоимость пробы – четверть платы за верный диагноз.',17,body)
    bar(796,'Можно различить причины',b['available_buy'],green)
    bar(838,'Различить причины невозможно',b['blocked_buy'],orange)
    text(44,895,'Основные критерии прошли 13 из 13 систем. Условия платной проверки выполнили 2 из 13.',18,navy,700)
    (dest/'actions.svg').write_text('\n'.join(out+['</svg>'])+'\n')
if __name__=='__main__':
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
