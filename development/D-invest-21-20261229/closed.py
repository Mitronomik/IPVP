"""Descriptive coverage of the available actions in the old failures."""
from learn import *
def main():
    report=[]
    for b in (424,426,430):
        with np.load(OLD/f'raw/X{b}.npz') as u:
            gap=u['gaps'][5:];rew=u['reward'][5:].sum(-1)
        p=read(f'transfer{b}')
        for t in range(10):
            eligible=rew[t]<rew[t].max()
            assert rew[t].max()==0
            closed=gap[t,:,1,99]<=128
            opened=gap[t,:,0,99]<=128
            nominated=[p[str(s)+'_pre_chall'][t] for s in SEEDS]
            chosen=[p[str(s)+'_decision_N'][t] for s in SEEDS]
            report.append(dict(start=b,generation=t+6,eligible=int(eligible.sum()),
                closed=int((closed&eligible).sum()),open_only=int((opened&~closed&eligible).sum()),
                closed_nominated=int(closed[nominated].sum()),closed_chosen=int(closed[chosen].sum())))
    write('closed_candidates',report)
    for k in list(report[0])[2:]:print(k,sum(a[k] for a in report))
    print('panels with eligible open only',sum(a['open_only']>0 for a in report))
if __name__=='__main__':main()
