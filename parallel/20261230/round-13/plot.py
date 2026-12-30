"""Descriptive forest plot. Each experiment has its own scale and units."""
import json
from pathlib import Path
from html import escape


def render(s):
    time=s['D-temporal-13']['estimates']['strong']
    depth=s['B-depth-13']['families']
    route=s['D-routing-13']['gains']
    graph=[
        ('Длина памяти', 'изменение точности, п. п.',100,
         [('Новый порядок против возврата',time['stay_vs_from_return']),
          ('Возврат против нового порядка',time['return_vs_from_stay']),
          ('Помеха против её отсутствия',time['noise_vs_from_stay'])]),
        ('Использование опыта', 'изменение отдачи × 10⁶ на случай',1e6,
         [('Выбор порога против сохранения',depth['archive']['G']),
          ('Пробы против парной перестановки',depth['probes']['matched']),
          ('Пробы против запрета покупки',depth['probes']['off'])]),
        ('Смена способа поиска', 'снижение потери × 10⁶ на зачётное окно',1e6,
         [('Вклад прогноза знака',route['noQ']),
          ('Вклад оценки величины',route['noM']),
          ('Выбор против перестановки',route['permutation'])])]
    pieces=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="778" viewBox="0 0 1040 778" role="img">',
            '<title>Этап 13. Средние парные разности и 95% интервалы</title>',
            '<rect width="1040" height="778" rx="14" fill="#f7f8fb"/>',
            '<g font-family="Arial, sans-serif" fill="#1e3347">']
    def label(x,y,msg,sz=17,anchor='start',weight=400,color='#1e3347'):
        pieces.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{sz}" fill="{color}">{escape(msg)}</text>')
    def line(x1,x2,y1,y2,c,t):
        pieces.append(f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" stroke="{c}" stroke-width="{t}" stroke-linecap="round"/>')
    label(30,40,'ИПВП   /   Этап 13',26,weight=700)
    label(1010,38,'Положительная разность означает выигрыш сети',17,'end')
    y=67
    for name,unit,factor,rows in graph:
        line(32,1008,y,y,'#ced8e2',1)
        label(32,y+33,name,21,weight=700)
        label(1008,y+32,unit,16,'end',color='#4b6175')
        y+=62
        bound=max(abs(r[k]) for _,r in rows for k in ('low','high'))*1.07 or 1
        factorx=165/bound
        line(562,562,y-4,y+43*len(rows)-13,'#8293a5',1.5)
        label(562,y-9,'0',14,'middle',color='#6b8090')
        def val(x):
            return f'{x*factor:+.3f}'.replace('.',',') if factor==100 else f'{x*factor:+.2f}'.replace('.',',')
        for title,r in rows:
            c='#126a60' if r['low']>0 else '#ae4625' if r['high']<0 else '#546b83'
            label(32,y+14,title,16)
            line(562+r['low']*factorx,562+r['high']*factorx,y+8,y+8,c,4)
            pieces.append(f'<circle cx="{562+r["mean"]*factorx:.2f}" cy="{y+8}" r="6.8" fill="{c}" stroke="white" stroke-width="1.5"/>')
            label(1008,y+14,f'{val(r["mean"])}  [{val(r["low"])} … {val(r["high"])}]',15,'end',600,c)
            y+=43
        y+=15
    label(32,728,'В каждой группе своя шкала. Показаны обычные парные 95% интервалы.',16,color='#44596b')
    label(32,755,'Поправки на несколько сравнений и условия зачёта приведены в отчёте.',16,color='#44596b')
    return '\n'.join(pieces+['</g></svg>'])+'\n'


if __name__=='__main__':
    print(render(json.loads(Path(__file__).with_name('summary.json').read_text())),end='')
