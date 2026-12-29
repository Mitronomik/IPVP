"""Generate the paired depth plot from the published summary. Writes SVG on stdout."""
import json
from pathlib import Path

d=json.loads(Path(__file__).with_name('summary.json').read_text())['depth']['profile']
ink='#112d41'
muted='#50677a'
teal='#007872'
rust='#ad5027'
print('''<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="408" viewBox="0 0 1040 408" role="img">
<title>Число проходов после потери и восстановления связи с исходом</title>
<desc>416 парных эпизодов. Слева глубина падает с 2,67 до 1,24. Справа она растёт с 1,26 до 2,59. Парные контроли остаются примерно на исходном уровне.</desc>
<rect width="1040" height="408" fill="#ffffff"/>
<g font-family="Arial, Helvetica, sans-serif">''')
def text(x,y,value,size=16,colour=ink,weight=400,anchor='start'):
    print(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{colour}" font-weight="{weight}">{value}</text>')
def line(x,y,end,height,col,width=1,dash='none'):
    print(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{height}" stroke="{col}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
text(34,37,'Сколько проходов сеть тратит на один ответ',25,ink,700)
text(34,65,'B-depth-02   /   Средние по 416 парным эпизодам. В каждой паре показания датчиков одинаковы.',16,muted)
for col,(tag,base,title,legend) in enumerate([('loss','never','Связь с исходом пропала','Связь сохранилась'),('return','lasting','Связь с исходом вернулась','Сбой продолжился')]):
    left=78+col*507
    x=lambda j:left+26.6*j
    y=lambda v:309-87*(v-1)
    text(left,105,title,20,ink,700)
    for v in [1,1.5,2,2.5,3]:
        text(left-12,y(v)+5,str(v).replace('.',','),14,muted,400,'end')
        line(left,y(v),x(15),y(v),'#d9e3ea')
    for j in (0,3,7,11,15):
        text(x(j),332,j+1,14,muted,400,'middle')
    for name,color,dash in ((base,rust,'7 5'),(tag,teal,'none')):
        coords=' '.join(f'{x(i):.1f},{y(v):.2f}' for i,v in enumerate(d[name]))
        print(f'<polyline points="{coords}" stroke="{color}" stroke-width="3.5" stroke-dasharray="{dash}" stroke-linejoin="round" fill="none"/>')
        for j in (0,15):
            print(f'<circle cx="{x(j)}" cy="{y(d[name][j])}" r="4.3" fill="{color}"/>')
    line(left,360,left+30,360,teal,3.5)
    text(left+38,365,'Смена режима',15)
    line(left+180,360,left+210,360,rust,3.5,'7 5')
    text(left+218,365,legend,15)
text(520,394,'Номер хода от начала перемены. Первый ответ дан до получения обратной связи.',15,muted,400,'middle')
print('</g></svg>')
