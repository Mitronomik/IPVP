from source import *
import csv
def run():
    rows=[]
    for i in range(16):
        d=legacy(i)
        native=d['native'][0]==2
        y=d['code']%2
        a=(d['ok/continuous'][0]==2).mean()
        b=(d['bad/continuous'][0]==2).mean()
        rows.append(dict(g=vintage(i),native_buy=native.mean(),native_change=0.,
            native_acc_ok=(d['ok/answer']==y).mean(),native_acc_bad=(d['bad/answer']==y).mean(),
            carry_buy_ok=a,carry_buy_bad=b,drop=a-b,passed=int(a>=.10 and a-b>=.20)))
        record(Path(f'artifacts/old_{vintage(i)}.zip'),dict(g=vintage(i),rng=seed(i)+1,fee=.20),d)
    with open('results/legacy.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print({k:np.mean([r[k] for r in rows]) for k in rows[0]})
if __name__=='__main__':run()
