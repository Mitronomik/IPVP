"""Accessible comparison of matched counts. Groups share the same 72 test lines."""
from pathlib import Path
import json


def render(data):
    q = data['diagnostic']
    colors = ['#486684','#06765d']
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="498" viewBox="0 0 980 498" role="img">',
            '<title>Как изменилась частота роста в дополнительном опыте Life-H15-M</title>',
            '<rect width="980" height="498" fill="#f8fafc" rx="14"/>',
            '<g font-family="Arial, sans-serif" fill="#182e41">']
    def label(x,y,msg,size=17,weight=400,color='#182e41',anchor='start'):
        body.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{msg}</text>')
    def rect(x,y,width,height,color):
        body.append(f'<rect x="{x}" y="{y}" width="{width:.3f}" height="{height}" rx="4" fill="{color}"/>')
    label(30,43,'Когда контроллер выбирал рост',27,700)
    label(30,74,'Доля решений о расширении при одинаковом доступном бюджете. 72 новые линии, 360 ситуаций.',16)
    for i,(x,name) in enumerate(((30,'Исходные цели обучения'),(385,'Цели с учётом дополнительных шагов'))):
        rect(x,100,23,14,colors[i])
        label(x+32,113,name,16,600)
    for i,(k,name) in enumerate((('benefit','Рост выгоден'),('harm','Рост проигрывает'),('uncertain','Знак неустойчив'))):
        y = 156+i*90
        label(30,y+22,name,19,600)
        for j,mode in enumerate(('before','after')):
            r = q[mode]['counts'][k]
            n,total = r['growth'],r['n']
            rect(262,y+30*j,470,21,'#e1e9ee')
            rect(262,y+30*j,470*n/total,21,colors[j])
            value = f'{n} / {total}  ·  {n/total:.1%}'.replace('.',',')
            label(947,y+17+30*j,value,17,600,colors[j],'end')
        label(30,y+47,f'{total} ситуаций',16,400,'#4e6478')
    rect(30,414,917,1,'#cbd7e0')
    label(30,445,'Оценщик определял пользу по всем шести поколениям и отдельно по последним трём.',16)
    label(30,473,'Контроллер принимал решение до наблюдения этих результатов.',16)
    return '\n'.join(body+['</g></svg>'])+'\n'


if __name__=='__main__':
    print(render(json.loads(Path(__file__).with_name('summary.json').read_text())),end='')
