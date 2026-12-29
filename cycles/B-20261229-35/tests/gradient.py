"""Independent central differences before the fit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from circuit import np,loss_grad,init,prefixes
rng=np.random.default_rng(180)
x=rng.normal(size=(11,6))
target=rng.normal(size=11)
p={k:v[:2] for k,v in init(rng).items()}
def loss():
    return loss_grad(x,target,p,.67)[0]
_,grad=loss_grad(x,target,p,.67)
errors=[]
for k in p:
    for i in np.ndindex(p[k].shape):
        old=p[k][i]
        p[k][i]=old+1e-5
        plus=loss()
        p[k][i]=old-1e-5
        minus=loss()
        p[k][i]=old
        errors.append(abs((plus-minus)/2e-5-grad[k][i]))
assert max(errors)<1.e-7
print('gradient components',len(errors),'max abs error',max(errors))
