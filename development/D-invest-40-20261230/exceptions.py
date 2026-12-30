"""Descriptive breakdown of the original diagnostic grid. No model calls."""
from trials import *
check()
g=read('grid');k,q=g['k'],g['q'];out=[]
for a,s in itertools.product(LEARN,SEEDS):
    z=read('probe'+name(a,s))
    for lex,mode,stage,kk,qq in itertools.product(LEX,('own','key'),MAIN,range(3),range(3)):
        if kk==qq:continue
        ix=(k==kk)&(q==qq)
        pred=z[lex+mode+stage][ix].argmax(1)
        target=kk if stage in ('G','Return') else qq
        out.append(dict(arm=a,seed=s,lex=lex,mode=mode,stage=stage,k=kk,q=qq,n=len(pred),errors=(pred!=target).sum(),
                        choose_k=(pred==kk).sum(),choose_q=(pred==qq).sum(),other=((pred!=qq)&(pred!=kk)).sum()))
write('by_source',out)
for r in out:
    if r['arm']=='FreeCut' and r['errors'] and r['lex']=='old':print(r)
