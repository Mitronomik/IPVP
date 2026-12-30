"""Descriptive retention counts by realized value for locked paths."""
from analyze import *
def main():
    report=[]
    for k in WIDTH:
        with gzip.open(f'results/decisions{k}.csv.gz','rt') as f:rr=list(csv.DictReader(f))
        for mode in ('N','Greedy','Return'):
            for good in (0,1):
                group=[r for r in rr if r['policy']==mode]
                cnt=np.zeros(9,int)
                for r in group:
                    path=np.fromstring(r['path'],dtype=int,sep=' ')
                    reps=np.bincount(path[path>=0],minlength=k)
                    kind=np.zeros(k,bool)
                    if int(r['plus']):kind[int(r['slot'])]=True
                    cnt+=np.bincount(reps[kind==good],minlength=9)
                tested=cnt[1:].sum()
                assert tested==sum(int(r['good_test' if good else 'bad_test']) for r in group)
                passed=sum(int(r['good_pass' if good else 'bad_pass']) for r in group)
                report.append(dict(k=k,policy=mode,profitable=good,tested=tested,passed_first=passed,again=cnt[2:].sum(),
                    **{'doses'+str(i):int(n) for i,n in enumerate(cnt)}))
    write('funding',report)
if __name__=='__main__':main()
