"""Follow-up, same frozen readers, explicit external removal of overwritten events."""
from train62 import ROOT,load,load_models,net,effective,sel,execute,np
from decide62 import STORE,RUNS,HOLD,read,unpack,GROUPS,policy,seal,sys
import pandas as pd

OUT = ROOT/'results'
OFFSETS = [0,8,16,24,32,39,47,55]


def analyse(mode):
    trial = pd.read_csv(OUT/'trials.csv.gz')
    reader = load_models()['reader']
    models = [load(k) for k in RUNS]
    shifts,trim = [],[]
    archive = {}
    for line in HOLD:
        _,arrays = read(STORE/f'choices_{line}.zip')
        for name in GROUPS:
            d = unpack(arrays,name)
            s,c,q,m = [d[k] for k in ('s','c','q','m')]
            key = f'l{line}_{name}'
            active = trial[(trial.line==line)&(trial.group==name)].sort_values('episode').active.to_numpy()
            eq = np.testing.assert_array_equal
            e = effective(s,c,m)
            hit = e==q[:,None]
            pos = np.arange(s.shape[1])
            last = np.where(hit&(c!=2),pos,-1).max(1)
            kept = hit&(pos>=last[:,None])
            eq(execute(np.where(kept,e,(q[:,None]+1)%3),c,q),active)
            archive[key+'_suffix'] = np.packbits(kept,axis=1)
            answers = []
            for i,run in enumerate(RUNS):
                w = models[i][0]
                new = sel.act(w,c,kept)
                answers.append(new)
                selected = np.unpackbits(d['mask'][i],axis=1,count=s.shape[1]).astype(bool)
                k = selected.sum(1)
                trim.append(dict(line=line,run=run,group=name,steps=s.shape[1],
                        selected=k.mean(),sufficient=kept.sum(1).mean(),
                        overwritten=(selected&~kept).sum(1).mean(),extra_rows=(selected&~kept).any(1).mean(),
                        new=(active==d['new'][i]).mean(),suffix=(active==new).mean(),
                        policy=(active==d['policy'][i]).mean(),mac_always=(k*16+8).mean(),
                        uses_old=(~d['use'][i]).mean()))
            archive[key+'_answer'] = np.stack(answers)
            if name!='early':
                continue
            for offset in OFFSETS:
                order = np.r_[pos[9:9+offset],pos[:9],pos[9+offset:]]
                u,v = s[:,order],c[:,order]
                eq(execute(u,v,q),active)
                if offset<=39:
                    eq(u[:,-16:],s[:,-16:])
                    eq(v[:,-16:],c[:,-16:])
                old = net.remember(u,v,q,reader).argmax(1).astype('i1')
                label = key+'_'+str(offset)
                archive[label+'_old'] = old
                decisions = []
                for i,run in enumerate(RUNS):
                    w,route,_ = models[i]
                    a,use,p = policy(w,route,reader,u,v,q,m)
                    if offset<=39:
                        eq(p,d['value'][i])
                    if offset in (0,55):
                        check = unpack(arrays,'late' if offset else 'early')
                        eq(old,check['old'])
                        eq(a,check['policy'][i])
                    shifts.append(dict(line=line,run=run,offset=offset,tail=55-offset,
                        old=(active==old).mean(),forecast=p[:,0].mean(),use=use.mean(),
                        policy=(active==a).mean()))
                    decisions.append(np.column_stack((a,use)))
                archive[label+'_policy_use'] = np.stack(decisions)
    print(seal('extra',archive,dict(offsets=OFFSETS,runs=RUNS),mode))
    for k,items,g in [('offset',shifts,'offset'),('suffix',trim,'group')]:
        table = pd.DataFrame(items)
        table.to_csv(OUT/(k+'.csv'),index=False)
        avg = table.drop(columns=['line','run']).groupby(g).mean()
        print(avg.round(6).to_string())


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    analyse(sys.argv[1])
