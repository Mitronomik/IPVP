"""Descriptive illustration only. First Rel37 K6 exact pair decoded in both directions."""
from trials import *
import json
a,s,K='Rel',37,6
d=read('templatesRel6');r=read('pairRel37_6');ix=read('indexRel37_6')
t,l,u=(ix[k] for k in ('template','left','right'))
i=np.flatnonzero(ix['same']&ix['conflict']&(r['score'][t,l]>0)&(r['score'][t,u]<0))[0]
b=int(t[i]);act=d['op'][b]
ex=dict(arm=a,seed=s,K=K,template=b,operations=''.join('FI'[j] for j in act),history=[])
for w in (l[i],u[i]):
    ex['history'].append(dict(word=int(w),payoffs=''.join('-+'[y] for y in d['word'][w])+'+'*K,
      delta=int(d['delta'][b,w]),external_inputs=r['inputs'][b,w].tolist(),O='FI'[r['o'][b,w]],H='FI'[r['l'][b,w]],
      decode_score=r['score'][b,w],choices=['FI'[v] for v in r['live'][0,:,b,w]],pF=r['live_pf'][:,b,w].tolist()))
print(json.dumps(ex,indent=2))
