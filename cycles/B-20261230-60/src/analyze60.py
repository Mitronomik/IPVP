"""Descriptive comparisons after disclosure. No changes to the policies."""
from score60 import load_cases,OUT,net,pd,np

data = load_cases()
idx = ['seed','episode']
s,c,p = [data[data.branch==branch].set_index(idx).sort_index() for branch in net.HISTORIES]
pd.testing.assert_index_equal(s.index,p.index)
for col in ['active_id','fault','current','greedy','possible']+[k+'_'+v for k in 'RSV' for v in ['m','j','code']]:
    pd.testing.assert_series_equal(s[col],p[col])
pd.testing.assert_series_equal(s.intent,c.intent)
paired = pd.DataFrame(dict(same_start_end_diff=s.revise!=c.revise,
                  original_intent=s.intent,limited_intent=p.intent,original_action=s.revise,
                  limited_action=p.revise,old_correct=s.revise_hit,new_correct=p.revise_hit,
                  different_intent=s.intent!=p.intent,different_action=s.revise!=p.revise))
paired.to_csv(OUT/'history.csv.gz',compression=dict(method='gzip',mtime=0))
print('Same initial intention, paired worlds yield different actions:',paired.same_start_end_diff.sum())
print('Same endpoint, differing previews')
print(pd.crosstab(paired.different_intent,paired.different_action))
print('Among different intentions')
print(pd.crosstab(s.loc[paired.different_intent,'revise_hit'],p.loc[paired.different_intent,'revise_hit']))
data.query('harm==1 or (opportunity==1 and saved==0)').to_csv(OUT/'failures.csv',index=False)
data.query('seed==39100000 and episode==10').to_csv(OUT/'example.csv',index=False)
x = c[c.surprise==1]
print('Transition table among unexpected cases')
print(pd.crosstab(x.intent,x.revise))
print('By availability of a working plan')
print(x.groupby(['possible','changed']).agg(n=('intent','size'),saved=('saved','sum'),loss=('harm','sum')))
print('Excluding active faults at length 8')
print(x[x.fault!=8][['opportunity','saved','harm','keep_hit','revise_hit']].sum())
print('Failure modes')
print(data.groupby('branch').agg(n=('intent','size'),working=('keep_hit','sum'),
      possible=('possible','sum'),saved=('saved','sum'),harm=('harm','sum'),success=('revise_hit','sum')))
print('Mixture sensitivity by replacement frequency, descriptive only')
lines = pd.read_csv(OUT/'lines.csv')
stable = lines.query("subset=='stable'").pivot(index='seed',columns='arm',values='success')
change = lines.query("subset=='change'").pivot(index='seed',columns='arm',values='success')
pd.DataFrame([dict(probability=b,**((1-b)*stable+b*change).mean().to_dict())
              for b in [0,.01,.05,.1,.2,.5,1]]).to_csv(OUT/'frequency.csv',index=False)
