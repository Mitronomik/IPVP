"""Descriptive decomposition after registration. No effect on thresholds or admission."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


MODES = ('full','blank','shuffle','direct','fixed')
CODES = (0,2,3,6,7)


def export(life,results,out):
    with np.load(life/'test.npz',allow_pickle=False) as data:
        raw = data['log'][:,CODES]
        law,gap,seeds = data['law'],data['gap'],data['seeds']
    loss = .8*raw[...,9]+.2*raw[...,10]+5.e-10*raw[...,11]
    with np.load(results/'paired.npz',allow_pickle=False) as pair:
        i = np.arange(len(seeds))[:,None]
        np.testing.assert_array_equal(pair['ids'],seeds)
        np.testing.assert_array_equal(pair['loss'],loss.swapaxes(1,2)[i,pair['slot']])
    out.mkdir(exist_ok=False)
    with (out/'cases.csv').open('x',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        header = ['source','line','slot','previous_law','current_law','change','gap','read_at',
                  'read_age','read_gap_updates','read_trial','read_same_law','write','width','final_width',
                  'shuffle_key','shuffle_value','shuffle_displaced']
        for policy in MODES:
            header += [policy+'_'+suffix for suffix in ('arm','action','mac','loss')]
        writer.writerow(header)
        for i,ids in enumerate(seeds):
            for t in range(1,5):
                step = raw[i,:,t]
                key = int(step[0,5])
                if key>=0:
                    read = [key,t-key,gap[i,key+1:t+1].sum(),int(raw[i,0,key,2]==2),
                            int(law[i,key]==law[i,t])]
                else:
                    read = ['']*5
                q,s = step[2,5:7].astype(int)
                row = [*ids,t,law[i,t-1],law[i,t],int(law[i,t]!=law[i,t-1]),gap[i,t],
                       *read,*step[0,[4,0,1]].astype(int),q,s,int(q!=s)]
                for j,r in enumerate(step):
                    row.extend(['FGT'[int(r[2])],'FG'[int(r[3])],int(r[11]),loss[i,j,t]])
                writer.writerow(row)

    changes = np.diff(law,axis=1)!=0
    age = np.arange(5)-raw[:,0,:,5].astype(int)
    valid = raw[:,0,:,5]>=0
    report = {}
    for duration in [1,4]:
        eligible = gap==duration
        read = eligible & valid
        i,t = np.nonzero(read)
        key = raw[i,0,t,5].astype(int)
        data = dict(n=int(eligible.sum()),reads=int(read.sum()),
                    age=[int((read&(age==j)).sum()) for j in range(1,5)],
                    trial_source=int((raw[i,0,key,2]==2).sum()),
                    same_law=int((law[i,key]==law[i,t]).sum()))
        comparisons = {}
        for j,policy in enumerate(MODES[1:],1):
            delta = raw[:,j]-raw[:,0]
            advantage = loss[:,j]-loss[:,0]
            effect = delta[eligible][:,[9,10,11]].mean(axis=0)*np.array([.8,.2,5.e-10])
            np.testing.assert_allclose(effect.sum(),advantage[eligible].mean(),rtol=0,atol=1.e-14)
            comparisons[policy] = dict(current=effect[0],old=effect[1],expense=effect[2],
                    total=advantage[eligible].mean(),
                    same=advantage[:,1:][eligible[:,1:]&~changes].mean(),
                    change=advantage[:,1:][eligible[:,1:]&changes].mean(),
                    different_arm=int((delta[eligible][:,2]!=0).sum()),
                    different_action=int((delta[eligible][:,3]!=0).sum()),
                    different_steps=int((delta[eligible][:,12]!=0).sum()))
        report[str(duration)] = dict(observed=data,comparisons=comparisons)
    (out/'diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('512 rows and 8 decompositions exported')


if __name__=='__main__':
    if len(sys.argv)!=4:
        raise SystemExit('python3 -B diagnostic17.py LIFE_RESULTS RESULTS NEWDIR')
    export(*map(Path,sys.argv[1:]))
