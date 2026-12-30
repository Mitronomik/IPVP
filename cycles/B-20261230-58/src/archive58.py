"""Reconcile proposed changes with actual old-generator calls in B57A."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
src = root.parent/'B-20261230-57/A/results'
clean = pd.read_csv(src/'cases.csv').query("group=='clean'")
observed = pd.read_csv(src/'queries.csv').query("arm=='learned'").merge(
    clean[['seed','index','learned_proposed','learned_installed']],on=['seed','index'])
assert len(observed)==clean.learned_calls.sum()==3
assert clean.learned_proposed.sum()==clean.learned_installed.sum()==0
assert observed.previous.eq(1).all() and observed.failure.eq(0).all()
cases = pd.read_csv(root/'results/cases.csv.gz').query("split=='archive' and cause=='clean'")
keys = ['seed','index']
expected = clean.query('learned_calls==0')[keys].sort_values(keys,ignore_index=True)
pd.testing.assert_frame_equal(cases[keys].sort_values(keys,ignore_index=True),expected)
observed.to_csv(root/'audit/correction57.csv',index=False)
print('B57A clean',len(clean),'cases with calls',(clean.learned_calls>0).sum(),
      'total calls',len(observed),'eligible silent',len(cases))
