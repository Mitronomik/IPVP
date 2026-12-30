"""Audit matched pairs, reconstruct hidden state backwards and recompute physical outcomes."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run61 import ROOT,STORE,SPLIT,TRAIN,HOLD,bank,net,load_models,read,filehash,np
from decide61 import GROUPS,ARMS
from score61 import groupdata


def backward(slots,commands,query):
    state = []
    for s,c,q in zip(slots,commands,query):
        parity = 0
        base = 0
        for op in c[s==q][::-1]:
            if op!=2:
                base = int(op)
                break
            parity = 1-parity
        state.append((base+parity)%2)
    return np.array(state)


def probe(z,m,j):
    x = (np.arange(m)+.5)/m
    mask = np.tanh(np.outer(x,z[:8])+z[8:16])@z[16:32].reshape(8,2)+z[-2:]>0
    return int(not mask.any(0).all())+2*int(mask[j].all()),mask[j]/np.maximum(mask.sum(0),1)


def check():
    eq = np.testing.assert_array_equal
    assert not set(TRAIN)&set(HOLD)
    for a,b in [('fit','replay'),('decide','decide_replay')]:
        log = ROOT/f'audit/{a}.log'
        assert log.read_bytes()==(ROOT/f'audit/{b}.log').read_bytes()
        for line in log.read_text().splitlines():
            tag,n,sha = line.split()
            file = STORE/(tag+'.zip')
            assert filehash(file)==sha and len(read(file)[1])==int(n)
    print('Reproduction logs and archive checksums OK',flush=True)
    banks = {seed:bank(seed) for seed in SPLIT}
    checked = 0
    for b in banks.values():
        for i,j in b['pairs']:
            assert not probe(b['weights'][i],*b['tests'][j])[0]
            checked += 1
        for z,plan in zip(b['weights'],b['tests']):
            assert probe(z,*plan)[0]>0
    print('Physical cross-tests',checked,'all off-diagonal responses negative',flush=True)
    trained = 0
    models = load_models()
    for part in ('train','gate'):
        for file in sorted(STORE.glob(part+'_*.zip')):
            h,d = read(file)
            assert all(h['parents'][str(s)]==banks[s]['parent'] for s in TRAIN)
            assert set(d['seeds'])<=set(TRAIN)
            state = backward(d['slots'],d['commands'],d['query'])
            assert np.all(d['obs'][:,:3].argmax(1)==d['query'])
            if part=='train':
                eq(d['actions'],d['draw'])
            else:
                eq(d['actions'],net.act(d['obs'],d['slots'],d['commands'],d['draw'].astype(bool),models)[1])
            for i,s in enumerate(d['seeds']):
                b = banks[s]
                obj,trial = d['pairs'][i,state[i]],d['pairs'][i,d['actions'][i]]
                code,res = probe(b['weights'][obj],*b['tests'][trial])
                assert code==d['code'][i]
                assert max(abs(res-d['responses'][i,-1]))<1e-12
            trained += len(state)
    print('Single observed training outcomes verified',trained,flush=True)
    episodes = pd.read_csv(ROOT/'results/episodes.csv.gz')
    assert not episodes.duplicated(['seed','group','episode']).any()
    total = pairs = 0
    stats = []
    for seed in HOLD:
        h,data = read(STORE/f'decisions_{seed}.zip')
        assert h['parent']==banks[seed]['parent'] and h['models']==filehash(STORE/'models.zip')
        for key in ('slots','query','offers','commands','pairs'):
            eq(data['natural_'+key],data['visible_'+key])
        for g,tag in enumerate(GROUPS):
            d = groupdata(data,tag)
            rows = episodes[(episodes.seed==seed)&(episodes.group==tag)].sort_values('episode')
            rep = 2 if g<4 else 1
            q = d['query'].repeat(rep)
            slots = d['slots'].repeat(rep,0)
            cmd = d['commands']
            active = backward(slots,cmd,q)
            eq(active,rows.active)
            eq(active,d['oracle'])
            eq(d['obs'],net.observation(q,active if g==5 else np.full(len(q),2)))
            v,access = net.route(d['obs'],models['gate'])
            eq(v,d['route_prob'])
            eq(access,d['read'])
            eq(access,rows['read'])
            if g<4:
                assert d['obs'][::2].tobytes()==d['obs'][1::2].tobytes()
                eq(active[::2],1-active[1::2])
                eq(cmd[::2,-3:],cmd[1::2,-3:])
                eq(np.sort(slots[::2]*3+cmd[::2],axis=1),np.sort(slots[1::2]*3+cmd[1::2],axis=1))
                eq((cmd[::2]!=cmd[1::2]).sum(1),np.full(len(q)//2,2))
                p = net.probabilities(d['offers']/255.,models['actor'])
                gaps = []
                for i,query in enumerate(d['query']):
                    pos = np.flatnonzero(d['slots'][i]==query)
                    assert pos[-1]<9
                    if g==1:
                        assert len(pos)==3 and (cmd[2*i:2*i+2,pos[-1]]==2).all()
                    gaps.append(slots.shape[1]-1-pos[-1])
                    for j in range(2):
                        expected = net.sample(p[i,pos],d['query_uniforms'][i,j,:len(pos)])
                        eq(expected,cmd[2*i+j,pos])
                assert min(gaps)>=3
                stats.append(dict(seed=seed,group=tag,pairs=len(gaps),min_gap=min(gaps),
                      max_gap=max(gaps),draws=d['attempts'].sum(),identical_inputs=len(gaps)))
                pairs += len(gaps)
            for tag2 in ARMS:
                eq(d[tag2],rows[tag2])
                assert set(d[tag2])<={0,1}
                actual = np.where(d[tag2]==0,rows.a_code,rows.b_code)
                eq(actual>0,active==d[tag2])
            total += len(q)
    assert total==len(episodes)
    pd.DataFrame(stats).to_csv(ROOT/'results/pair_audit.csv',index=False)
    print('Test episodes',total,'matched pairs',pairs,'same observation, same counts and opposite tests OK')
    print('Actions sampled by actor, recall choice, counterfactuals and ordinary trajectories OK')


if __name__=='__main__':
    check()
