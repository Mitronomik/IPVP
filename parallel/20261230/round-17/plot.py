"""Plot actual losses with a common zero baseline in each cohort."""
from pathlib import Path
import json


def render(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-labelledby="ttl info">',
           '<title id="ttl">Цена решения о росте на первой развилке</title>',
           '<desc id="info">В двух выборках перенос весов уменьшил потерю после роста. Сохранение ширины без пробы дало меньшую потерю.</desc>',
           '<rect width="960" height="470" fill="#fafaf8"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#16293a">']
    def label(x,y,t,size=17,weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{t}</text>')
    label(30,40,'Что дал перенос весов после пробы',26,700)
    label(30,73,'Средняя потеря за четыре поколения. Меньше — лучше.',17)
    for offset,cohort,title in [(110,'test','Первая проверка'),(282,'confirm','Подтверждение')]:
        q = data['cohorts'][cohort]
        label(30,offset,title+' · '+str(q['n'])+' линий',18,700)
        s = q['report']
        first = s['paired_loss']
        # Fixed F belongs to a different action, reconstructed from its own panel.
        rows = [('Рост со сбросом',first[1],'#a54a38'),
                ('Рост с переносом',first[2],'#137668'),
                ('Прежняя ширина без пробы',q['fixed_loss'],'#304f74')]
        for i,(tag,value,color) in enumerate(rows):
            y = offset+31+38*i
            label(30,y+6,tag,16)
            svg.append(f'<rect x="311" y="{y-11}" height="22" width="{value*3050:.3f}" fill="{color}"/>')
            label(844,y+6,f'{value:.5f}'.replace('.',','),17,600)
    label(30,450,'Одинаковый лимит на развилку. В каждой группе использованы одни и те же линии.',16)
    return '\n'.join(svg+['</g>','</svg>',''])


if __name__=='__main__':
    print(render(json.loads(Path(__file__).with_name('summary.json').read_text())),end='')
