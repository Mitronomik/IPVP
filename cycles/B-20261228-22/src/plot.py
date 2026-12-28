"""Reproduce the two primary contrasts using only aggregate tables."""
from pathlib import Path
import csv,sys,html
from cohort import ROOT

def read(name):
    with (ROOT/'results'/name).open() as f:
        return {r['metric']:[float(r[x]) for x in ('mean','lo','hi')]
                for r in csv.DictReader(f) if r['group']=='16'}

def draw(dest):
    main=read('summary.csv')
    fork=read('forks_summary.csv')
    extra=read('integration_summary.csv')
    ink,muted,teal,blue,rust='#152F46','#496176','#00786D','#315B99','#AD4B25'
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="864" viewBox="0 0 1160 864">',
         '<title>ИПВП, цикл 22. Доля оптимальных действий по 13 системам.</title>',
         '<rect width="1160" height="864" fill="#ffffff"/>']
    def text(x,y,s,size=18,color=ink,bold=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-weight="{bold}" font-size="{size}" fill="{color}">{html.escape(s)}</text>')
    def line(x,y,a,b,color,width=1):
        out.append(f'<path d="M{x} {y}L{a} {b}" stroke="{color}" stroke-width="{width}"/>')
    def axis(y):
        for i in range(5):
            text(419+138*i,y,str(i*25)+'%',14,muted,400,'middle')
    def row(y,label,v,color):
        text(44,y+6,label,18)
        avg,l,h=v
        line(419,y,971,y,'#EDF2F5',15)
        line(419,y,419+552*avg,y,color,15)
        x1,x2=[419+552*x for x in (l,h)]
        line(x1,y,x2,y,ink,2)
        for x in (x1,x2):
            line(x,y-6,x,y+6,ink,2)
        text(1112,y+7,f'{100*avg:.2f}%'.replace('.',','),20,color,700,'end')
    text(44,40,'ИПВП   /   ЦИКЛ 22      •      13 ОСНОВНЫХ СИСТЕМ',16,teal,700)
    text(44,90,'Когда сеть выбирает лучшее действие',36,ink,700)
    text(44,124,'Оптимальный выбор даёт наибольший шанс достичь цели. Из-за шума результат не гарантирован.',18,muted)
    line(44,149,1116,149,'#D6E0E7',2)
    text(44,186,'Одна кнопка и три звена',23,ink,700)
    axis(213)
    for i,(label,key,color) in enumerate([
        ('С независимыми пробами','state_best',teal),
        ('С общим сигналом','passive_best',blue),
        ('Диагноз отключён','state_off_best',blue),
        ('Изменён диагноз первого звена','state_swap_best',rust),
        ('Изменён диагноз вне пути','state_dummy_best',teal)]):
        row(239+40*i,label,main[key],color)
    line(44,433,1116,433,'#D6E0E7',2)
    text(44,473,'Две кнопки и скрытая схема',23,ink,700)
    text(44,505,'Здесь сеть предсказывает следующий такт только по начальным состояниям и кнопкам.',17,muted)
    axis(535)
    for i,(label,v,color) in enumerate([
        ('И / ИЛИ  ·  связи восстановлены',fork['gate_deep_graph'],blue),
        ('И / ИЛИ  ·  оптимальный выбор',fork['gate_deep_best'],rust),
        ('И / ИЛИ  ·  с учётом всех состояний',extra['gate_deep_dist_all_best'],teal),
        ('Различие  ·  связи восстановлены',fork['xor_deep_graph'],blue),
        ('Различие  ·  оптимальный выбор',fork['xor_deep_best'],rust),
        ('Различие  ·  с учётом всех состояний',extra['xor_deep_dist_all_best'],teal)]):
        row(557+36*i+(i>=3)*13,label,v,color)
    line(44,779,1116,779,'#D6E0E7',2)
    text(44,810,'Усы показывают 95% интервалы по системам. Для связей требуется совпадение всей схемы.',16,muted)
    text(44,838,'Перебор состояний выполнен после испытания на тех же весах. Зачёт определён по исходным решениям.',16,muted)
    (dest/'actions.svg').write_text('\n'.join(out+['</svg>'])+'\n')

if __name__=='__main__':
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
