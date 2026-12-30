import csv
from pathlib import Path
rows=list(csv.DictReader(open("results/metrics.csv")))
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="620" viewBox="0 0 1040 620">',
'<rect width="1040" height="620" fill="#f8fafc"/>',
'<g font-family="DejaVu Sans, sans-serif" fill="#102b40">']
def txt(x,y,t,size=17,weight=400,color='#102b40',anchor='start'):
    parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{t}</text>')
def line(x,y,x2,y2,c='#d8e2eb',w=1):
    parts.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')
txt(44,40,'ИПВП   /   D-lineage-01     •     8 192 парных эпизода в каждом режиме',16,600,'#435f75')
txt(44,84,'Кого сеть выбирает для проверки',33,700)
txt(44,118,'Доля запросов к независимому датчику с точностью 70%. Каждая точка – одна сеть.',18)
for v in [0,25,50,75,100]:
    x=284+v*5.25
    line(x,162,x,510,'#d58b39' if v==25 else '#dae3eb',2 if v==25 else 1)
    txt(x,154,str(v)+'%',15,600,'#975610' if v==25 else '#4c6576','middle')
for i,(k,name) in enumerate(zip(['0','4','6','8','10','stale'],['0% общей ошибки','40% · новый режим','60%','80% · новый режим','100% · копии','100% · роли сменились'])):
    y=188+58*i
    vals=[float(d['useful'])*100 for d in rows if d['case']==k]
    txt(44,y+6,name,17,600)
    line(284,y,284+5.25*min(vals),y,'#bdd6e2',6)
    for j,v in enumerate(vals):
        parts.append(f'<circle cx="{284+5.25*v}" cy="{y+9*(j-1)}" r="4.3" fill="#006b73"/>')
    txt(846,y+6,('%.1f–%.1f%%'%(min(vals),max(vals))).replace('.',','),18,700)
txt(44,546,'25% – случайный выбор. При 0% выгоднее спросить один из двух датчиков с точностью 80%.',16,500,'#744611')
txt(44,580,'Процент слева – доля общих измерений четырёх источников до отбора согласных ответов.',16)
parts.append('</g></svg>')
Path('results/choices.svg').write_text(''.join(parts))
