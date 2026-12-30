"""Descriptive timing sensitivity of first registered witness. No winner selection."""
from analyze import *
def main():
    squares=rows('squares')
    if not squares:
        print('No witness');return
    sq=squares[0]
    row=next(r for r in rows('crosses') if r['witness']=='True')
    assert all(row[k]==sq[k] for k in ('seed','gen','row'))
    with gzip.open('raw/values'+row['seed']+'.json.gz','rt') as f:raw=json.load(f)['genotypes']
    gains={};traces=[];obj={}
    for label,code in [('ancestor',row['ancestor']),('L',row['P']),('R',row['Q']),*[(p,sq[p]) for p in ['g11','g10','g01','g00']]]:
        g=rule(tuple(map(int,code.split())))
        gains[label]={};obj[label]={}
        for t in (128,*ALL):
            m,w=events(g[0],t);v=Q(w,10*UNIT)
            gains[label][t]=v;obj[label][t]=ratio(v)
            traces.append(dict(role=label,genes=code,date=t,open=float(v),before=sum(m[:t])/UNIT,after=sum(m[t:])/UNIT))
        assert (324*gains[label][128]+sum(gains[label][t] for t in ALL))/405==Q(*map(int,raw[code][1]))
    checks=[]
    for t in ALL:
        def fixed(a):return (4*gains[a][128]+gains[a][t])/5
        d=fixed('g11')-max(fixed('L'),fixed('R'))
        checks.append(dict(tau=t,advantage=float(d),win=d>0,tie=d==0))
    write('example_dates',traces);write('example_contrasts',checks)
    with gzip.open('raw/example.json.gz','xt') as f:json.dump(obj,f)
    print(sum(r['win'] for r in checks),'of 81 strictly ahead of both on O with single restoration date and 80% noise')
if __name__=='__main__':main()
