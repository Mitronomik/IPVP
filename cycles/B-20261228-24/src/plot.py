"""Empirical results from the 13 primary systems."""
import csv,sys
from pathlib import Path
from cohort import ROOT

def averages(path):
    with path.open() as f:
        return {r['metric']:float(r['mean']) for r in csv.DictReader(f) if r['group']=='16'}

def draw(dest):
    a=averages(dest/'summary.csv')
    b=averages(dest/'adjust_summary.csv')
    ink,grey,navy,green,orange,track='#132F46','#435E72','#386291','#007665','#AD4925','#EAF0F5'
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="938" viewBox="0 0 1160 938">',
         '<title>ИПВП, цикл 24. Различение четырёх причин и выбор действия</title>']
    def label(x,y,s,size=18,c=ink,w=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}">{s}</text>')
    def box(x,y,w,h,c,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def pct(x):
        return f'{100*x:.2f}%'.replace('.',',')
    def bar(x,y,width,v,color):
        box(x,y-8,width,16,track,3)
        box(x,y-8,width*v,16,color,3)
        label(x+width+108,y+6,pct(v),18,color,700,'end')
    box(0,0,1160,938,'white')
    label(44,40,'ИПВП    /    ЦИКЛ 24       •       13 ОСНОВНЫХ СИСТЕМ',16,green,700)
    label(44,90,'Когда сети стоило остановиться',36,ink,700)
    label(44,126,'На каждой задаче первые два показания расходятся. Решение опирается на 48 прошлых случаев.',18,grey)
    label(44,185,'Причина и полезный выход',18,ink,700)
    label(421,185,'Причина распознана¹',18,navy,700)
    label(786,185,'Выход выбран верно',18,green,700)
    box(44,204,1072,2,track)
    for i,(k,name,act) in enumerate([('D','Мало наблюдений','Повторить измерение'),
                                     ('S','Неисправен прибор','Перейти на резервный'),
                                     ('M','Устарела модель','Обновить модель'),
                                     ('U','Истина недоступна','Отказаться от расхода')]):
        y=248+73*i
        label(44,y-2,name,19,ink,700)
        label(44,y+22,act,16,grey)
        bar(421,y,209,a['read_'+k+'_'+k],navy)
        bar(786,y,209,a['act_'+k+'_'+k],green if i!=3 else orange)
    label(44,532,'¹ Причину определял внешний классификатор по состоянию сети. Он не влиял на выбор действия.',16,grey)
    box(44,558,1072,2,track)
    label(44,600,'Как часто удалось избежать бесполезных действий',25,ink,700)
    label(44,634,'Дополнительная серия 24R на новых задачах с недоступной истиной. Целевой минимум – 80%.',17,grey)
    label(421,684,'48 прошлых случаев',17,ink,700)
    label(786,684,'192 прошлых случая',17,ink,700)
    for j,(k,name) in enumerate([('original','Исходная сеть'),('adjusted','После калибровки'),('empirical','Простой подсчёт прошлой платы')]):
        y=726+52*j
        label(44,y+6,name,18)
        for x,n in [(421,48),(786,192)]:
            v=b[f'{k}_{n}_U']
            bar(x,y,209,v,green if v>=.8 else orange)
    box(44,866,1072,2,track)
    label(44,903,'При 192 случаях весь набор условий 24R выполнили 7 из 13, 9 из 13 и 13 из 13 систем соответственно.',17,ink,700)
    (dest/'choices.svg').write_text('\n'.join(out+['</svg>'])+'\n')
if __name__=='__main__':
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
