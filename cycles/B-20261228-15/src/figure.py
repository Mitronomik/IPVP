"""One fixed paired observation from the archive, with the controller's actual estimates."""
import ast,csv,sys,html
from pathlib import Path
r=next(csv.DictReader(open('results/main/examples.csv')))
read=lambda k:ast.literal_eval(r[k])
normal,bad=read('measure')
active=read('active_p')
up=read('upstream_p')
pause=read('sealed_p')
assert normal[0]==bad[0] and up[0]==up[1] and up[1]==active[0]
blue='#1b5b89';ink='#122e41';muted='#465f70';line='#d6e1e4'
paper='#fafbf9';red='#b23b29';green='#006e5b'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="832" viewBox="0 0 1150 832" font-family="DejaVu Sans,sans-serif">','<title>Как одинаковые показания расходятся после физического разворота</title>']
def rect(x,y,w,h,fill):s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}"/>')
def text(x,y,label,size=19,color=ink,bold=0,anchor='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}">{html.escape(label)}</text>')
def num(x):return ('%.2f'%x).replace('.',',').replace('-','−')
def pct(x):return ('%.1f'%(x*100)).replace('.',',')+'%'
rect(0,0,1150,832,paper)
text(38,40,'ИПВП   /   15     •     ПЕРВАЯ ПАРА ИСПЫТАНИЙ     •     СЕТЬ '+r['seed'],16,muted,1)
text(36,94,'Одинаковые показания, разные причины',36,ink,1)
text(38,134,'Все три экрана подключены к одному прибору. Показана первая из двух меток.',20,muted)
for col,title,val in [(0,'Исправный прибор',normal[0]),(1,'Общая ошибка +1',bad[0]-1)]:
    xx=40+col*548
    rect(xx,165,514,136,'#e5f0f3')
    text(xx+22,199,title,23,ink,1)
    text(xx+22,232,'Истинное значение '+num(val)+' скрыто от сети',17,muted)
    for k in range(3):
        rect(xx+22+k*160,249,146,38,'#ffffff')
        text(xx+95+k*160,276,num(normal[0]),22,blue,1,'middle')
text(38,356,'Сеть выбирает кнопки',22,ink,1)
for k,a in enumerate(read('path')):
    rect(336+65*k,324,52,45,blue)
    text(362+65*k,355,str(a+1),23,'white',1,'middle')
text(746,352,'Нумерация кнопок от 1 до 3',17,muted)
text(38,414,'Условия проверки',18,muted,1)
text(526,414,'Исправный',18,muted,1,'middle')
text(747,414,'Ошибка +1',18,muted,1,'middle')
text(984,414,'Вывод сети',18,muted,1,'middle')
for j,(name,obs,values,result,color) in enumerate([
    ('Разворот до ошибки',[normal[2],bad[2]],active,'Различает',green),
    ('Тракт закрыт',None,pause,'Воздержание',muted),
    ('Ошибка до разворота',[normal[2]]*2,up,'Пропуск ошибки',red)]):
    y=438+j*97
    rect(38,y-4,1066,1,line)
    text(38,y+45,name,21,ink,1)
    for col,p in enumerate(values):
        xx=526+col*221
        text(xx,y+35,num(obs[col]) if obs else 'Без разворота',20,ink,1,'middle')
        text(xx,y+64,'p = '+pct(p),18,color,0,'middle')
    text(984,y+45,result,19,color,1,'middle')
rect(38,724,1066,1,line)
text(38,765,'p означает прогноз сигнала после снятия объекта. Сам этот сигнал в тесте недоступен.',18,muted)
text(38,798,'В интервале от 25 до 75% ответ считается неопределённым. Это правило задано заранее.',18,muted)
s.append('</svg>')
Path(sys.argv[1] if len(sys.argv)>1 else 'results/example.svg').write_text('\n'.join(s)+'\n')
