from pathlib import Path
import csv
rows=[x for x in csv.DictReader(open("results/curves.csv")) if x['policy']=='native']
S=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="765" viewBox="0 0 1040 765">',
'<rect width="1040" height="765" fill="#fafbfc"/>','<g font-family="DejaVu Sans,sans-serif">']
def txt(x,y,text,size=16,col='#1d3044',weight=400,anchor='start'):
    S.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{col}" font-weight="{weight}">{text}</text>')
def line(a,b,c,d,color,width=1):
    S.append(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{color}" stroke-width="{width}"/>')
txt(54,39,'ИПВП   /   D-trust-01     •     2 048 потоков, среднее трёх сетей',17,'#485c75')
txt(54,83,'Когда сеть решает перепроверить источник',31,weight=700)
colors={'switch':'#00796c','placebo':'#3456b5','silent':'#c44c28','weak':'#8362a8'}
for x,(name,col) in zip([55,280,495,748],colors.items()):
    line(x,120,x+27,120,col,4)
    txt(x+34,125,dict(switch='Смена лидера',placebo='Ложная тревога',silent='Тихая смена',weak='Слабый сигнал')[name])
def x(t):return 96+(t+6)*44
for base,key,title in [(190,'paid','Доля оплаченных проверок'),(460,'choose_best','Доля решений в пользу более надёжного источника')]:
    txt(54,base-17,title,19,weight=600)
    def y(z):return base+188-188*z
    for v in (0,.25,.5,.75,1):
        txt(82,y(v)+5,str(int(v*100))+'%',14,anchor='end')
        line(x(-6),y(v),x(14),y(v),'#d5dee5')
    for t in range(-6,15,2):
        txt(x(t),y(0)+22,str(t),14,anchor='middle')
    line(x(0),base,x(0),y(0),'#596777',1.5)
    for k,color in colors.items():
        points=[]
        for t in range(-6,15):
            values=[float(r[key]) for r in rows if r['world']==k and int(r['t'])==t]
            assert len(values)==3
            points.append(f'{x(t)},{y(sum(values)/3):.3f}')
        S.append('<polyline points="'+' '.join(points)+'" fill="none" stroke="'+color+'" stroke-width="3" stroke-linejoin="round"/>')
txt(54,707,'Шаг 0 – скрытое событие. При ложной тревоге меняется только цитирование.',16)
txt(54,735,'При тихой смене меняется только надёжность. На верхнем графике некоторые линии совпадают.',16)
S.append('</g></svg>')
Path('results/dynamics.svg').write_text(''.join(S))
