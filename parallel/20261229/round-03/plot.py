"""Generate the two aligned response curves in depth.svg. No plotting libraries required."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

d=json.loads(Path(__file__).with_name('summary.json').read_text())['depth']
ink='#1a2e44'
muted='#465c71'
navy='#145ea7'
rust='#b44616'
gray='#647387'
print('''<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="465" viewBox="0 0 1040 465" role="img">
<title>Число проходов при потере и восстановлении связи с исходом</title>
<desc>В начале сбоя оранжевая линия дольше сохраняет прежнюю глубину, чем синяя. При восстановлении она медленнее возвращается к большой глубине. Без ответов глубина почти не меняется.</desc>
<rect width="1040" height="465" fill="#ffffff"/>
<g font-family="Arial, Helvetica, sans-serif">''')
def text(x,y,value,size=16,colour=ink,weight=400,anchor='start'):
    print(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{colour}" font-weight="{weight}">{escape(str(value))}</text>')
def line(x,y,end,height,col,width=1,dash='none'):
    print(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{height}" stroke="{col}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
text(34,37,'Как быстро сеть меняет число проходов',26,ink,700)
text(34,65,'B-depth-03   /   Средняя глубина по 624 семействам эпизодов. Окно оценки с 17-го по 24-й ход выделено.',16,muted)
for col,(tag,title) in enumerate([('loss_curve','После потери связи с ответом'),('restore_curve','После восстановления связи')]):
    left=78+col*507
    x=lambda j:left+17.6*j
    y=lambda v:329-99*(v-1)
    text(left,105,title,20,ink,700)
    print(f'<rect x="{x(15.5)}" y="131" width="{17.6*7.5}" height="198" fill="#eaf3f8"/>')
    for v in [1,1.5,2,2.5,3]:
        text(left-12,y(v)+5,str(v).replace('.',','),14,muted,400,'end')
        line(left,y(v),x(23),y(v),'#d9e3ea')
    for j in (0,3,7,11,15,19,23):
        text(x(j),353,j+1,14,muted,400,'middle')
    for name,color,dash in (('none',gray,'4 5'),('full',navy,'none'),('both',rust,'none')):
        coords=' '.join(f'{x(i):.1f},{y(v):.2f}' for i,v in enumerate(d[name][tag]))
        print(f'<polyline points="{coords}" stroke="{color}" stroke-width="3.5" stroke-dasharray="{dash}" stroke-linejoin="round" fill="none"/>')
        for j in (0,23):
            print(f'<circle cx="{x(j)}" cy="{y(d[name][tag][j])}" r="4" fill="{color}"/>')
text(520,387,'Ход с начала перемены. Первый ответ по новым условиям доступен не раньше следующего хода.',15,muted,400,'middle')
for left,colour,key,dash in [(69,navy,'Все ответы на следующем ходу','none'),(405,rust,'25% ответов через семь ходов','none'),(759,gray,'Ответов нет','5 4')]:
    line(left,423,left+34,423,colour,4,dash)
    text(left+45,429,key,16,ink)
print('</g></svg>')
