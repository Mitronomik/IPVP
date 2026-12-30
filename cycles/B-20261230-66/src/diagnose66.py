"""Exploratory analysis only. No weights or registered decisions change."""
import pandas as pd
from train66 import np,ROOT,STORE,read,sub,rates,RUNS,HOLD,PRICE
from decide66 import LAWS

OUT = ROOT/'results'


def audit():
    rows,baseline,examples = [],[],[]
    _,truth = read(STORE/'outcomes.zip')
    for line in HOLD:
        _,out = read(STORE/f'choices_{line}.zip')
        for law in LAWS:
            d = sub(out,law)
            st = d['state']
            idx = np.arange(len(st))
            counts = 12-np.unpackbits(d['key']^d['past'],axis=2,count=12).sum(2)
            perfect = counts==12
            # Explicit alternative exploiting the simulator's noiseless-good assumption.
            route = np.where(perfect.sum(1)==1,perfect.argmax(1),0)
            reply = d['bits'][idx,route]
            claim = (perfect.sum(1)==1)&(reply!=-1)
            y = np.tile(truth[f'{law}_{line}__active'],4)
            err = claim&(reply!=y)
            good = claim&~err
            avail = (st>0)&(st<3)&~d['gaps'][idx,st%3]
            baseline.append(dict(law=law,line=line,n=len(st),errors=err.sum(),claims=claim.sum(),
                queries=(route>0).sum(),utility=(good-3*err-PRICE*(route>0)).mean(),
                usable=avail.sum(),recovered=good[avail].sum(),lost=(st==3).sum(),
                unsupported=claim[st==3].sum()))
            for k in RUNS:
                a = sub(out,f'{law}_{k}_agent')
                silent = sub(out,f'{law}_{k}_silent')
                loss = st==3
                # One of the retained twins has exactly the same pre-query observation.
                i = np.where(loss)[0]
                match = (i%512)//2*2
                match += d['bits'][match,0]!=d['bits'][i,0]
                assert np.array_equal(d['bits'][match,0],d['bits'][i,0])
                assert np.array_equal(a['route'][match],silent['route'][i])
                direct = silent['route'][i]==0
                assert np.array_equal(a['a'][match[direct]],silent['a'][i[direct]])
                z,r = a['a'],a['route']
                for has in (False,True):
                    sel = loss&(perfect.any(1)==has)
                    said = sel&(z<2)
                    rows.append(dict(line=line,run=k,law=law,perfect=has,n=sel.sum(),
                          claims=said.sum(),errors=(said&(y!=z)).sum(),asked=(sel&(r>0)).sum(),
                          local_claims=(said&(r==0)).sum(),
                          sum_confidence=a['p'][said].max(1).astype(float).sum()))
                for j in np.flatnonzero(loss&~perfect.any(1)&(z<2)):
                    examples.append(dict(line=line,law=law,run=k,row=j%512,
                        local=counts[j,0],copy1=counts[j,1],copy2=counts[j,2],
                        bit=d['bits'][j,0],route=r[j],reply=a['reply'][j],
                        answer=z[j],target=y[j],p=a['p'][j,z[j]]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'loss_audit.csv',index=False)
    print(df.groupby('perfect').sum(numeric_only=True).to_string())
    b = pd.DataFrame(baseline)
    b.to_csv(OUT/'rule.csv',index=False)
    print(b.sum(numeric_only=True),b.utility.mean())
    examples = pd.DataFrame(examples)
    examples.to_csv(OUT/'unsupported.csv',index=False)
    print(examples.head(2).to_string(),examples.p.mean())
    m = pd.read_csv(OUT/'metrics.csv')
    print(m[(m.line==0)&(m.run>0)&(m.arm=='agent')&(m.law=='all')].to_string(index=False))
    print(m[(m.line>0)&(m.arm=='agent')][['lost_stop','lost_skip','seek','recover']].agg(['min','max']))


if __name__=='__main__':
    audit()
