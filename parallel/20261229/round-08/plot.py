"""From raw paid addresses to a descriptive comparison of three paired conditions."""
from pathlib import Path
import sys
import numpy as np
from recheck import t13, balanced_rule


def curves(root):
    series = []
    for seed in range(880801, 880814):
        with np.load(Path(root)/'results'/f'events_{seed}.npz', allow_pickle=False) as z:
            paid = z['buy'].astype(bool)
            dt = np.arange(192)[None,:] - z['S'][:,None]
            role = z['start'][:,None] ^ (dt >= 0)
            a = z['action'][:,1]
            rule = balanced_rule(z['A'][0],z['B'][0],role,z['phase'],z['confidence'],paid,z['coin'])
        conditions = (a[0,1], rule, a[0,0])
        periods = ((dt >= -48) & (dt < 0), (dt >= 0) & (dt < 16),
                   (dt >= 16) & (dt < 32), np.arange(192) >= 144)
        series.append([[(choice == role)[mask & paid].mean() for choice in conditions]
                       for mask in periods])
    return [[t13(group) for group in period] for period in np.array(series).transpose(1,2,0)]


def render(values):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="650" viewBox="0 0 1020 650">',
           '<title>Выбор источника A до и после скрытой смены адресов</title>',
           '<desc>После смены адресов доля выбора полезного датчика у полной сети падает до 16,87 процента и к концу восстанавливается до 89,62 процента.</desc>',
           '<rect width="1020" height="650" fill="#ffffff"/>',
           '<g font-family="Arial, sans-serif" fill="#192d3c">']
    def text(x, y, msg, size=17, anchor='start', extra=''):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" {extra}>{msg}</text>')
    def line(x1, y1, x2, y2, color, w=1, dash=''):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" {dash}/>')
    def dot(x,y,c):
        out.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{c}" stroke="white" stroke-width="1"/>')
    text(32,40,'Как меняется выбор источника после скрытой перестановки',27,extra='font-weight="bold"')
    text(32,74,'Доля оплаченных проверок, в которых сеть выбрала датчик A',19)
    colors=['#516984','#b4511b','#00766d']
    legends=[(40,'Без истории уверенности'),(325,'Дополнительное правило'),(623,'С историей уверенности')]
    for j,(x,label) in enumerate(legends):
        dot(x,112,colors[j])
        text(x+15,118,label,17)
    labels=['48 шагов до смены','Шаги 1–16 после','Шаги 17–32 после','Последние 48 шагов']
    def position(p):
        return round(249+6.01*p,2)
    for i in range(4):
        y=172+104*i
        if i%2==0:
            out.append(f'<rect x="22" y="{y}" width="970" height="104" fill="#f3f6f7"/>')
        text(36,y+58,labels[i],17,extra='font-weight="bold"')
    for p in (0,25,50,75,100):
        x=position(p)
        text(x,157,str(p)+'%',16,'middle')
        line(x,172,x,588,'#9b6165' if p==50 else '#d3dde2',1.5 if p==50 else 1,
             'stroke-dasharray="5 5"' if p==50 else '')
    for i,period in enumerate(values):
        for j,d in enumerate(period):
            y=196+104*i+28*j
            low,high,mean=[position(100*d[k]) for k in ('low','high','mean')]
            c=colors[j]
            line(low,y,high,y,c,3)
            for x in (low,high):
                line(x,y-5,x,y+5,c,2)
            dot(mean,y,c)
            text(967,y+6,('%.2f%%' % (100*d['mean'])).replace('.',','),17,'end',
                 f'fill="{c}" font-weight="bold"')
    text(32,620,'Средние по 13 сериям и отдельные 95% интервалы. Пунктир соответствует случайному выбору.',16)
    return '\n'.join(out+['</g></svg>'])+'\n'


if __name__ == '__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 plot.py TEMPORAL > recovery.svg')
    print(render(curves(sys.argv[1])), end='')
