"""Structural diagnostic. Reconstruct the frozen graph predictor without importing Life."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def reorder(node, edge):
    """Reverse active neurons, preserving padding. Apply the same permutation to both axes."""
    n = int(node[:, 12].sum())
    assert n in (3, 6, 9)
    np.testing.assert_array_equal(node[:, 12], np.arange(9) < n)
    assert not edge[n:, :].any() and not edge[:, n:].any()
    order = np.r_[np.arange(n)[::-1], np.arange(n, 9)]
    return node[order], edge[np.ix_(order, order)]


def diagnostics(ref, together, edges_only, gap, width):
    """Predictions have axes line, decision, ensemble member, alternative."""
    original = ref.mean(axis=-2)
    changed = edges_only.mean(axis=-2)
    difference = changed[..., 0]-original[..., 0]
    stable = np.abs(ref-together).max()
    assert stable <= 1.e-12
    robust = original-.5*ref.std(axis=-2)
    altered = changed-.5*edges_only.std(axis=-2)
    def advice(y):
        return y[..., 0] > 0
    def route(y):
        return np.concatenate([np.zeros((*y.shape[:-1],1)), y],axis=-1).argmax(axis=-1)
    def describe(mask):
        before = advice(robust)[mask]
        after = advice(altered)[mask]
        effect = gap[mask]
        return dict(n=int(mask.sum()), moved=int((np.abs(difference[mask]) > 1e-12).sum()),
                    absolute_shift=float(np.abs(difference[mask]).mean()),
                    direct_switch=int((before != after).sum()),
                    route_switch=int((route(robust)[mask] != route(altered)[mask]).sum()),
                    mse_original=float(np.square(original[...,0][mask]-effect).mean()),
                    mse_altered=float(np.square(changed[...,0][mask]-effect).mean()),
                    gain_original=float((before*effect).mean()),
                    gain_altered=float((after*effect).mean()))
    return dict(max_joint_gap=float(stable), eligible=describe(width<9),
                width3=describe(width == 3), width6=describe(width == 6))


def geometry(node, edge, packed):
    """Match graph coordinates to A, B, C and b of the actual pre-decision D0."""
    n = int(node[:,12].sum())
    a, b, c, bias, _ = np.split(packed, [4*n,4*n+n*n,6*n+n*n,7*n+n*n])
    np.testing.assert_array_equal(node[:n,:4], a.reshape(n,4))
    np.testing.assert_array_equal(edge[:n,:n], b.reshape(n,n))
    np.testing.assert_array_equal(node[:n,4:6], c.reshape(2,n).T)
    np.testing.assert_array_equal(node[:n,6], bias)
    assert not node[n:].any()
    return n


def evaluate(node, edge, context, model, mode):
    """Unpadded evaluation. Act on channel vectors before propagating messages."""
    n = int(node[:,12].sum())
    embedding = np.zeros(8)
    if mode != 'scalar':
        values = np.tanh(model['a'].T @ node[:n,:12].T + model['b'][:,None])
        own = model['self'].T @ values
        if mode == 'full':
            adjacency = edge[:n,:n]
            own += model['into'].T @ values @ adjacency.T
            own += model['out'].T @ values @ adjacency
        embedding = np.tanh(own + model['bias'][:,None]).mean(axis=1)
    hidden = np.tanh(model['p'].T @ np.r_[context, embedding]+model['q'])
    return (model['r'].T @ hidden+model['s']) / 100 - model['offset'][n//3]


def replay(root, part, models):
    with np.load(root/f'{part}.npz', allow_pickle=False) as z:
        variants = z['variants'].tolist()
        targets = {k:z['predictions'][:,:,variants.index(k)] for k in models}
        panel = z['panel'][:,:,0]
        width = z['log'][:,z['modes'].tolist().index('full'),:,2]
    with np.load(root/f'{part}-weights.npz', allow_pickle=False) as z:
        packed = np.concatenate((z['start'][:,None],z['full'][:,:-1]),axis=1)
    with np.load(root/f'{part}-graph.npz', allow_pickle=False) as z:
        nodes, edges = z['node'], z['edge']
        features = np.concatenate([z[k] for k in ('x','world','history')],axis=-1)
    assert nodes.shape == (128,4,9,13) and edges.shape == (128,4,9,9)
    assert features.shape == (128,4,27) and packed.shape == (128,4,230)
    joint = np.empty((128,4,3,2))
    broken = np.empty_like(joint)
    ref = {k:np.empty_like(joint) for k in models}
    for i,t in np.ndindex(128,4):
        x, edge, ctx = nodes[i,t], edges[i,t], features[i,t]
        n = geometry(x,edge,packed[i,t])
        assert n == width[i,t] and ctx[0] == n/12.
        other, reordered = reorder(x,edge)
        for k,members in models.items():
            for j,model in enumerate(members):
                ref[k][i,t,j] = evaluate(x,edge,ctx,model,k)
                if k == 'full':
                    joint[i,t,j] = evaluate(other,reordered,ctx,model,k)
                    broken[i,t,j] = evaluate(x,reordered,ctx,model,k)
    for k in models:
        np.testing.assert_allclose(ref[k], targets[k], atol=1e-12, rtol=0, equal_nan=False)
    losses = ((4*panel[...,0]+panel[...,1])/5 + panel[...,2]/2e9).mean(axis=-1)
    gap = np.where(width<9,losses[...,0]-losses[...,1],0.)
    report = diagnostics(ref['full'],joint,broken,gap,width)
    report['max_forecast_gap'] = {k:float(np.abs(a-targets[k]).max()) for k,a in ref.items()}
    for key in ('full','joint','broken'):
        values = {'full':ref['full'],'joint':joint,'broken':broken}[key]
        assert np.isfinite(values).all()
    return report, {f'{part}_{k}':v for k,v in dict(**ref,joint=joint,broken=broken).items()}


def run(root, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    with np.load(root/'models.npz',allow_pickle=False) as z:
        state = dict(z)
    models = {}
    for mode in ('full','nodes','scalar'):
        members = []
        for j in range(3):
            prefix = f'{mode}_{j}_'
            members.append({k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)})
        models[mode] = members
    snapshots, result = {}, {}
    sources = ['models.npz']
    for part in ('test','confirm'):
        result[part], values = replay(root,part,models)
        snapshots.update(values)
        sources.extend(part+k+'.npz' for k in ('','-weights','-graph'))
        print(part, '512 states and 9216 forecasts verified, joint permutation consistent')
    result['input_sha256'] = {k:sha256((root/k).read_bytes()).hexdigest() for k in sources}
    out.mkdir(exist_ok=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'predictions.npz',**snapshots)
    print('PASS. Numerical tolerance 1e-12.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('life_results',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run(args.life_results,args.output)
