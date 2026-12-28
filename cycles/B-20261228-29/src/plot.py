"""Rebuild the figure from summary tables."""
import csv,sys
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
def rows(name):
    with (dest/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

data=[r for r in rows('trajectory') if r['group']=='main' and r['origin']=='16']
def sample(step,k):
    return mean(float(r[k]) for r in data if int(r['step'])==step)

diag={(float(r['offset']),r['metric']):float(r['mean']) for r in rows('diagnostic_summary')
      if r['group']=='16' and r['scale']=='linear'}
scores={r['metric']:float(r['mean']) for r in rows('summary') if r['group']=='16'}
ink,gray,green,rust,blue='#152b3c','#4b6170','#00776e','#b44227','#2c56a0'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="664" viewBox="0 0 1160 664">',
     '<rect width="1160" height="664" fill="#fafaf7"/>','<g font-family="DejaVu Sans,sans-serif">']
def txt(x,y,s,size=16,c=ink,w=400,a='start'):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{a}">{escape(s)}</text>')
def line(x,y,end,v,c='#d8dfe0',width=1,dash='none'):
    out.append(f'<path d="M{x} {y} L{end} {v}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
def series(xs,ys,c,dots=False):
    points=' '.join(f'{x:.2f},{y:.2f}' for x,y in zip(xs,ys))
    out.append(f'<polyline points="{points}" stroke="{c}" stroke-width="3.5" stroke-linejoin="round" fill="none"/>')
    if dots:
        for x,y in zip(xs,ys):
            out.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}"/>')
def num(v,n=1):
    return f'{v:.{n}f}'.replace('.',',')

txt(44,40,'ИПВП    /    ЦИКЛ 29    •    13 ОСНОВНЫХ СИСТЕМ',15,green,700)
txt(44,88,'Сеть освоила смену знака. Сдвиг нуля даётся труднее.',32,ink,700)
txt(44,127,'Слева показана точность с доступной опорой на двух новых шкалах. Справа – отдельная линейная проверка.',17,gray)
line(44,156,1116,156,ink)
txt(44,196,'Как менялись решения',22,ink,700)
txt(615,196,'Что происходит при сдвиге шкалы',22,ink,700)
txt(44,225,'29   /   Средняя точность, %',16,gray)
txt(615,225,'29А   /   Средняя точность, %',16,gray)
left,right=93,663
def y(v): return 492-v*230
for a in [left,right]:
    for v in [0,.25,.5,.75,1]:
        line(a,y(v),a+427,y(v))
        txt(a-13,y(v)+5,str(int(v*100)),14,gray,400,'end')
def X(k): return left+427*k/416
line(X(96),255,X(96),492,rust,1.8,'6 4')
txt(X(96)+12,405,'Шкала начинает',15,rust)
txt(X(96)+12,425,'менять знак',15,rust)
steps=list(range(0,417,8))
series([X(t) for t in steps],[y(sample(t,'forced')) for t in steps],green)
for t in [0,96,176,256,336,416]:
    txt(X(t),517,str(t),15,gray,400,'middle')
txt(left+214,545,'Пакеты обучения',16,ink,400,'middle')
offsets=[0,.5,1,1.5,2]
xs=[right+427*b/2 for b in offsets]
for x,b in zip(xs,offsets): txt(x,517,num(b).removesuffix(',0'),15,gray,400,'middle')
for k,c in [('acc',green),('moving',blue)]:
    series(xs,[y(diag[b,k]) for b in offsets],c,True)
txt(right+427,247,'Все случаи  '+num(100*diag[2,'acc'])+'%',16,green,700,'end')
txt(right+427,369,'Только движение  '+num(100*diag[2,'moving'])+'%',16,blue,700,'end')
txt(right+214,545,'Величина сдвига в обе стороны',16,ink,400,'middle')
line(44,570,1116,570)
txt(44,606,'Внутреннее представление осталось чувствительным к шкале',20,ink,700)
txt(44,638,'Отношение расстояний R снизилось с '+num(scores['warm_z_R'],3)+' до '+num(scores['final_z_R'],3)+'. При пороге 0,35 полный зачёт прошли 0 из 13 систем.',17,rust)
out.append('</g></svg>')
(dest/'representation.svg').write_text('\n'.join(out)+'\n')
