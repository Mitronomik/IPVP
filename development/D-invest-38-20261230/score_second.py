"""CSV-only repair: take the union of columns for S and MS."""
import score
from model import check, write

def union_csv(name,data):
    if name=='diagnostic':
        fields=dict.fromkeys(k for row in data for k in row)
        data=[{k:row.get(k,'') for k in fields} for row in data]
    write(name,data)

if __name__=='__main__':
    check()
    score.write=union_csv
    score.verdict(score.diag(),score.native())
