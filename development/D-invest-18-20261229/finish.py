"""Preserve C401/R401. Use the matched U401 first block to restore B401 first block."""
from search import *
w=read('world401')
search(401,'U',w['k'],w['valid'])
search(401,'B',w['k'],w['valid'],read('U401'))
print(401,'completed from saved worlds and matching first block',flush=True)
for s in list(SEEDS)[1:]:
    g=stream(s,1)
    ts,worlds=map(np.stack,zip(*(maps(g,80) for _ in range(15))))
    vt,valid=maps(stream(s,5),320)
    save('world'+str(s),tau=ts,k=worlds,vt=vt,valid=valid)
    for a in METHODS:search(s,a,worlds,valid)
    print(s,'four tournaments complete',flush=True)
