"""Generate the figure from the long-run census, one equal-width square per model."""
from pathlib import Path
import csv
rows=list(csv.DictReader(open('long/results/summary.csv')))
assert len(rows)==7 and all(float(x['forced'])==1 for x in rows)
p=['''<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="660" viewBox="0 0 1040 660" role="img">
<title>Как исчезает готовность платить за сведения</title>
<desc>В начале 16 сетей выбирали скрытый сигнал. После 307 200 эпизодов ни одна его не покупала. При предоставлении сигнала все сети по-прежнему прогнозировали точно.</desc>
<rect width="1040" height="660" fill="#f7fafb" rx="18"/>
<g font-family="DejaVu Sans,Arial,sans-serif" fill="#122f40">''']
def label(x,y,msg,size=17,weight=400,anchor='start',color='#122f40'):
    p.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{msg}</text>')
def rect(x,y,w,h,c):p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{c}"/>')
label(35,51,'Как долго сети платили за знания после отмены выгоды',28,700)
label(35,86,'За верный прогноз больше не платили. Каждое чтение по-прежнему стоило 0,04 балла.',18)
label(35,144,'Эпизодов после',16,700)
label(35,165,'смены условий',16,700)
label(205,144,'Сколько сетей выбрали скрытый сигнал',17,700)
label(205,165,'Каждый квадрат соответствует одной сети',15,400,'start','#496578')
label(900,144,'Точность, если',16,700,'middle')
label(900,165,'сигнал дан',16,700,'middle')
for j,r in enumerate(rows):
    y=188+j*49
    n=int(r['always_new'])
    assert n+int(r['always_skip'])==16
    label(161,y+21,f"{int(r['episodes']):,}".replace(',',' '),18,500,'end')
    for k in range(16):rect(205+31*k,y,26,27,'#00776e' if k<n else '#d9e5e9')
    label(794,y+21,f'{n} / 16',18,700,'end')
    label(900,y+21,'100%',18,600,'middle','#365679')
p.append('<path d="M34 535 H1006" stroke="#bed1d9"/>')
rect(35,556,19,19,'#00776e')
label(67,572,'Покупка',16)
rect(188,556,19,19,'#d9e5e9')
label(220,572,'Отказ',16)
label(350,572,'Во всех семи срезах проверялись те же 16 сетей.',16)
label(35,610,'При проверке каждая сеть выбирала самое вероятное действие. Точные моменты смены поведения',16,400,'start','#425f71')
label(35,635,'между срезами неизвестны. Во время обучения отдельные случайные пробы сохранялись.',16,400,'start','#425f71')
p.append('</g></svg>')
Path('long/results/persistence.svg').write_text('\n'.join(p)+'\n')
