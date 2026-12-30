"""Saved-table completion for the missing json import. No model or test set generation."""
import json
from analyze import rows,decide
if __name__=='__main__':
    data=rows('operands')
    for row in data:row['diff']=float(row['diff'])
    tests,dec=decide(data)
    assert [{k:str(v) for k,v in r.items()} for r in tests]==rows('tests')
    with open('results/decision.json','x') as out:json.dump(dec,out,indent=2)
    print(len(tests),'tests reproduced from saved operands. All fields match.')
    print(dec)
