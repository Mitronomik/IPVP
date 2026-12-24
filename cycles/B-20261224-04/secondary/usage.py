"""Descriptive link between the decision to check and a functional six-step program."""
from pathlib import Path
import numpy as np
from extend import *
from evaluate import decisions,write
import csv
def main():
    with open('results/extra-programs.csv') as f:programs=list(csv.DictReader(f))
    gates=[];usage=[]
    for f in sorted([*Path('artifacts').glob('*.zip'),*Path('secondary/artifacts').glob('*.zip')]):
        with zipfile.ZipFile(f) as z:
            m=json.loads(z.read('metadata.json'))
            stage=m['stage'];base=m['base']
            log=arr(z,'log');size=len(log)//4
            for j in range(4):
                rr=log[j*size:(j+1)*size]
                count=int((((rr>>6)&3)==2).sum())
                usage.append(dict(stage=stage,base=base,quarter=j+1,probes=count,episodes=rr.size,rate=count/rr.size))
            for role in ['agent','observer']:
                net=load(z,'final',role,Agent(1))
                d=decisions(net)
                rows=[r for r in programs if r['stage']==stage and int(r['base'])==base and r['role']==role]
                assert len(rows)==53
                for history in ['1100','0011']:
                    choose=d[history]['gate']==2
                    count=sum(int(r['valid']) for r in rows)
                    beyond=sum(int(r['valid']) for r in rows if r['possible_in_two']=='0')
                    gates.append(dict(stage=stage,base=base,role=role,history=history,purchase=int(choose),
                         total=53,functional_if_asked=count,executed=count*choose,beyond_if_asked=beyond,
                         executed_beyond=beyond*choose))
    write('deployment',gates);write('usage',usage)
    for s in ['changed','greedy','longer','longer_greedy']:
        data=[i for i in gates if i['stage']==s and i['role']=='agent']
        print(s,'executed',sum(i['executed'] for i in data),'of',sum(i['total'] for i in data),'beyond',sum(i['executed_beyond'] for i in data))
if __name__=='__main__':main()
