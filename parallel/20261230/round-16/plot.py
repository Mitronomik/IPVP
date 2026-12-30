"""Rebuild the signed gain and the counts in a self-contained accessible SVG."""
from pathlib import Path
import json


def render(data):
    life = data['life']
    c = life['counts']
    m = life['main']['immediate']
    def format_gain(x):
        return f'{1.e6*x:+.2f}'.replace('.',',').replace('-','−')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 454" role="img" aria-labelledby="title desc">',
             '<title id="title">Решения о росте и цена проверки</title>',
             '<desc id="desc">Число ситуаций по типу проверки и средний выигрыш в миллионных долях потери. Интервал чистой разности включает ноль.</desc>',
             '<rect width="960" height="454" fill="#fafaf7"/>',
             '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#16293a">']
    def label(x,y,t,size=17,weight=400,anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{t}</text>')
    def rect(x,y,w,h,col):
        parts.append(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{col}"/>')
    label(32,41,'Когда сеть запрашивала данные',26,700)
    label(928,40,'96 линий × 8 сценариев',17,400,'end')
    x = 32
    total = data['lines']*data['scenarios_per_line']
    for pos,key,name,col in [(32,'immediate','Сразу','#233e60'),(302,'observed','Только наблюдение','#5786b6'),
                             (648,'tested','Проба на копиях','#087c71')]:
        w = 896*c[key]/total
        rect(x,65,w,28,col)
        rect(pos,113,13,13,col)
        label(pos+22,125,f"{name} · {c[key]}",17,600)
        x += w
    rect(32,150,896,1,'#c7cfd2')
    label(32,190,'Что дал пересмотр решения',26,700)
    label(32,219,'Средний выигрыш против немедленного выбора, миллионные доли потери')
    zero,scale = 582,9
    for y,t,gain in [(258,'Смена действия',life['decision_gain']),
                     (307,'Расход ресурса',life['resource_effect']),
                     (356,'Итог',m['mean'])]:
        dx = gain*1.e6*scale
        label(32,y+6,t,18,600)
        rect(zero+min(0,dx),y-11,abs(dx),22,'#087c71' if dx>=0 else '#be5639')
        label(926,y+6,format_gain(gain),18,700,'end')
        if t=='Итог':
            a,b = [zero+m[k]*1.e6*scale for k in ('low','high')]
            rect(a,y-1,b-a,2,'#172c41')
            for pos in (a,b):
                rect(pos-1,y-7,2,14,'#172c41')
            parts.append(f'<circle cx="{zero+dx:.3f}" cy="{y}" r="5" fill="#087c71"/>')
    rect(zero-.5,236,1,145,'#516676')
    label(zero,400,'0',15,400,'middle')
    label(32,434,'Отрезок показывает 95% интервал итога от '+format_gain(m['low'])+' до '+format_gain(m['high'])+'.',16)
    return '\n'.join(parts+['</g>','</svg>',''])


if __name__=='__main__':
    print(render(json.loads(Path(__file__).with_name('summary.json').read_text())),end='')
