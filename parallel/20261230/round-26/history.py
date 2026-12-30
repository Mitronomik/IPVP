"""Verify the 130 B and D-invest sources in a clone with full history."""
import csv
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent


def clean(text):
    text = re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',text)
    return ' '.join(text.replace('**','').replace('`','').strip('# ').split())


def excerpt(text):
    parts = text.split('\n\n')
    question = clean(parts[0].splitlines()[0])
    for p in parts[1:]:
        if p.startswith(('#','!','|','[','---','>')) or p.count('](')>2:
            continue
        if len(clean(p))>=85 and not (' · ' in p and '2026' in p[:50] and not p.startswith('**')):
            return question,clean(p)
    raise ValueError(question)


def verify():
    with (ROOT/'history.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if [r['id'] for r in rows]!=[k+str(j+1) for k,n in [('B',80),('D',50)] for j in range(n)]:
        raise ValueError('Missing record')
    for r in rows:
        key = r['ref']+':'+r['path']
        sha = subprocess.check_output(['git','rev-parse',key],cwd=ROOT).decode().strip()
        body = subprocess.check_output(['git','show',key],cwd=ROOT).decode()
        if sha!=r['sha'] or excerpt(body)!=(r['title'],r['extract']):
            raise ValueError(r['id'])
    print(len(rows),'source reports verified')


if __name__=='__main__':
    verify()
