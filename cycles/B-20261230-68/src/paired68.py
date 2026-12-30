"""Descriptive within-line differences on the preregistered equal mixture."""
from pathlib import Path
import pandas as pd
out = Path(__file__).resolve().parents[1]/'results'
df = pd.read_csv(out/'episodes.csv')
df = df[df.world.isin(['clean','noise','blind'])].copy()
df['net'] = (df.answers-4*df.errors-.12*df.requests-.5*df.audits)/df.n
z = df.pivot(index=['line','law','run','episode','world'],columns='policy',values='net')
assert z.shape==(1200,6) and z.notna().all().all()
z = z.groupby(level=['line','law','run','episode']).mean()
result = z.groupby(level='line').mean()
for col in ['keep','reopen','free','always','swap']:
    result['gain_'+col] = result.agent-result[col]
result.to_csv(out/'paired.csv')
print(result.agg(['min','max','mean']).T)
print('Advantage over mandatory checking by line:',(result.gain_always>0).sum())
