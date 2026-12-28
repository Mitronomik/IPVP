"""Use the first main run for the signal maps and all primary runs for the bars."""
import sys,csv
from pathlib import Path
import numpy as np
from cohort import ROOT,POOL
from learner import read

def mean(dest,prefix):
    with (dest/(prefix+'summary.csv')).open() as f:
        return {r['metric']:float(r['mean']) for r in csv.DictReader(f) if r['group']=='16'}

def draw(dest):
    base=mean(dest,'')
    gen=mean(dest,'generated_')
    geom=mean(dest,'geometry_')
    seed=POOL[7]['seed']
    _,d=read(ROOT/f'artifacts/learned_{seed}.zip')
    code=.5*np.tanh(d['theta'][:,:40].reshape(2,8,5))
    ink,grey,navy,green,orange,track='#132F46','#435E72','#386291','#007665','#AD4925','#EAF0F5'
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="1120" viewBox="0 0 1160 1120">',
         '<title>ИПВП, цикл 25. Обучение различающим пробам и границы исправления</title>']
    def text(x,y,s,size=18,c=ink,w=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}">{s}</text>')
    def box(x,y,w,h,c,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def pct(x):
        return f'{100*x:.2f}%'.replace('.',',')
    def bar(y,name,v,c):
        text(44,y+6,name,18)
        box(532,y-9,440,18,track,3)
        if v:
            box(532,y-9,440*v,18,c,3)
        text(1112,y+7,pct(v),20,c,700,'end')
    box(0,0,1160,1120,'white')
    text(44,40,'ИПВП    /    ЦИКЛ 25       •       13 ОСНОВНЫХ СИСТЕМ',16,green,700)
    text(44,91,'Как сеть научилась проверять свои звенья',35,ink,700)
    text(44,130,'Система '+str(seed)+'. Восемь проб идут сверху вниз. Цвет и число показывают силу и знак воздействия.',17,grey)
    for k,(title,a) in enumerate([('До обучения',code[1]),('После обучения',code[0])]):
        x=44+553*k
        text(x,176,title,22,ink,700)
        for j,s in enumerate(['Закон','Прибор','Память','Вес','Доверие']):
            text(x+49+101*j,207,s,16,grey,400,'middle')
        for i,row in enumerate(a):
            for j,v in enumerate(row):
                fill=np.array([5,104,96] if v>=0 else [167,61,24])
                color=np.rint(245.+(fill-245.)*(abs(v)*2)).astype(int)
                box(x+101*j,220+36*i,98,33,'#%02x%02x%02x'%tuple(color),3)
                txt=f'{v:+.2f}'.replace('.',',').replace('-','−')
                text(x+49+101*j,243+36*i,txt,17,'white' if abs(v)>.295 else ink,400,'middle')
    text(44,549,'Как часто удалось исправить внутренний сбой',24,ink,700)
    text(44,583,'В серии 25G важно выбрать независимый канал, изменить нужное звено и сохранить прежние навыки.',17,grey)
    bar(624,'Выученная программа и выбор канала',gen['active_success'],green)
    bar(665,'Случайный канал',gen['random_success'],navy)
    bar(706,'Сбой вдвое слабее',gen['weak_success'],orange)
    bar(747,'Свидетель повторяет ту же ошибку',gen['hidden_clean'],orange)
    box(44,779,1068,2,track)
    text(44,822,'Что даёт форма сигналов при одинаковой энергии',24,ink,700)
    text(44,855,'В серии 25R канал всегда независим. Для трёх программ используется один способ расшифровки.',17,grey)
    bar(898,'Случайные знаки',geom['random_success'],navy)
    bar(939,'Выученная программа',geom['learned_success'],green)
    bar(980,'Ортогональные сигналы',geom['orthogonal_success'],navy)
    box(44,1017,1068,2,track)
    text(44,1059,'Все критерии прошли '+str(round(base['pass']*13))+' из 13 систем в серии 25 и '+str(round(gen['pass']*13))+' из 13 в серии 25G. Порог каждой серии – 10.',18,ink,700)
    text(44,1090,'Критерии учитывают также лишние проверки и ошибочные изменения исправной модели.',16,grey)
    (dest/'checks.svg').write_text('\n'.join(out+['</svg>'])+'\n')
if __name__=='__main__':
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
