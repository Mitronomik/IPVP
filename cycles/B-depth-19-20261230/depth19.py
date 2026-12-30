"""B-depth-19. Does a learned graph of the network improve forecasts and growth choices?"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def family(rows):
    """Two-sided paired t-tests on line summaries, with Holm correction."""
    report = {}
    for key, delta in rows.items():
        assert delta.ndim == 1 and len(delta) >= 4 and len(delta) % 4 == 0
        assert np.isfinite(delta).all()
        df = len(delta) - 1
        series = delta.reshape(4, -1).mean(axis=1)
        if np.ptp(delta) == 0:
            effect, half, p = float(delta[0]), 0., float(delta[0] == 0.)
        else:
            effect = float(delta.mean())
            se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
            half = float(t.ppf(.975, df) * se)
            p = float(2 * t.sf(abs(effect) / se, df))
        report[key] = dict(mean=effect, low=effect-half, high=effect+half, p=p,
                           series=series.tolist(), positive=int((delta > 0).sum()))
    floor = 0.
    for i, row in enumerate(sorted(report.values(), key=lambda x: x['p'])):
        floor = max(floor, min(1., (len(rows)-i) * row['p']))
        row.update(holm=floor, passed=bool(floor <= .05 and row['low'] > 0
                                         and sum(x > 0 for x in row['series']) >= 3))
    return report


def table(path, rows):
    rows = list(rows)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_weights(n, seed):
    """Resample complete lines, preserving the four series and all intra-line decisions."""
    assert n >= 4 and n % 4 == 0
    size = n // 4
    indices = np.random.default_rng(seed).integers(size, size=(2000, 4, size))
    indices += np.arange(4)[None, :, None]*size
    weights = np.zeros((2000, n), int)
    np.add.at(weights, (np.arange(2000)[:,None], indices.reshape(2000,n)), 1)
    return weights


def fraction(hits, base, weights):
    """A missing denominator is never silently counted as an error or as zero."""
    good = hits.sum(axis=1)
    all_cases = base.sum(axis=1)
    assert not (hits & ~base).any()
    num, den = weights @ good, weights @ all_cases
    active = den > 0
    p = float(good.sum() / all_cases.sum()) if all_cases.sum() else None
    low = high = None
    if active.sum() >= .95*len(weights) and np.count_nonzero(all_cases) >= 2:
        low, high = map(float, np.quantile(num[active]/den[active], [.025, .975]))
    return dict(value=p, low=low, high=high, draws=int(active.sum()))


SOURCES = {'test': 191101, 'confirm': 191201}


MODELS = ('full', 'nodes', 'scalar')


def read(path, first_seed):
    with np.load(path, allow_pickle=False) as z:
        ids, law, warm, modes = (z[k] for k in ('seeds', 'law', 'warm', 'modes'))
        assert modes.tolist().count('full') == 1
        idx = modes.tolist().index('full')
        log, ledger = z['log'][:, idx], z['ledger'][:, idx]
        variants = z['variants'].tolist()
        assert len(set(variants)) == len(variants)
        v = [variants.index(k) for k in MODELS]
        pred, score = z['predictions'][:, :, v], z['scores'][:, :, v]
        panel = z['panel']
    expected = [(s, j) for s in range(first_seed, first_seed+4) for j in range(32)]
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(warm, np.where(ids[:, 1]//2 % 2, 160, 12))
    assert law.shape == (128, 4) and np.isin(law, [0, 1]).all()
    assert log.shape == (128, 4, 10) and np.isfinite(log).all()
    assert score.shape == (128, 4, 3, 3) and ledger.shape == (128, 4, 4, 4)
    assert pred.shape == (128, 4, 3, 3, 2) and np.isfinite(pred).all()
    assert np.isfinite(score).all() and (score[..., 0] == 0).all()
    assert panel.shape == (128, 4, 2, 2, 4, 4)
    assert np.isfinite(panel).all() and (panel >= 0).all()
    route, act, width, post, prior, fee, control = np.moveaxis(log[..., :7], -1, 0)
    assert np.isin(width, [3, 6, 9]).all() and np.isin(act, [0, 1]).all()
    assert np.isin(route, [0, 1, 2]).all() and np.isin(prior, [0, 1]).all()
    np.testing.assert_array_equal(width[:, 0], 3+3*(ids[:, 1] % 2))
    np.testing.assert_array_equal(width[:, 1:], post[:, :-1])
    np.testing.assert_array_equal(post, width+3*act)
    assert (post <= 9).all() and (control == 12000).all()
    ok = width < 9
    assert (route[~ok] == 0).all() and (act[route != 2] == route[route != 2]).all()
    robust = pred.mean(axis=3) - .5*pred.std(axis=3)
    np.testing.assert_allclose(score[ok, :, 1:], robust[ok], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(score[ok, :, 1:] > 0, robust[ok] > 0)
    np.testing.assert_array_equal(prior, ok & (score[:, :, 0, 1] > 0))
    np.testing.assert_array_equal(route[ok], score[ok, 0].argmax(axis=-1))
    w = width.astype(int)
    u, v = w*(w+6), (w+3)*(w+9)
    trial = 1360*(u+v)+240*u+480*np.where(w == 3, 3, 2)*u
    np.testing.assert_array_equal(fee, trial*(route == 2))
    for paid, a in np.ndindex(2, 2):
        data = panel[:, :, paid, a]
        valid = ok if paid or a else np.ones_like(ok)
        assert (data[~valid] == 0).all()
        unit = 1200*(v if a else u)[..., None]
        charge = (control + paid*trial)[..., None] * np.array([1, 0, 0, 0])
        steps = (810000-charge)//unit
        np.testing.assert_array_equal(data[valid, :, 3], steps[valid])
        np.testing.assert_array_equal(data[valid, :, 2], (charge+steps*unit)[valid])
        deployed = ((route == 2) == bool(paid)) & (act == a)
        np.testing.assert_allclose(data[deployed], ledger[deployed], atol=1e-12, rtol=0)
    meta = dict(ids=ids, warm=warm, law=law, width=w, available=ok,
                predictions=pred[..., 0], models=np.array(MODELS))
    return meta, panel[:, :, 0]


def effects(meta, panel):
    """Use a single pair of outcomes for all three counterfactual recommendations."""
    valid, pred = meta['available'], meta['predictions']
    loss = (.8*panel[..., 0]+.2*panel[..., 1]+5e-10*panel[..., 2]).mean(axis=-1)
    gap = np.where(valid, loss[..., 0]-loss[..., 1], 0.)
    mean = pred.mean(axis=-1)
    spread = pred.std(axis=-1)
    choice = valid[..., None] & (mean-.5*spread > 0)
    err = np.where(valid[..., None], (mean-gap[..., None])**2, 0.)
    value = gap[..., None]*choice
    curves = dict(gap=gap, mean=mean, spread=spread, choice=choice, sqerr=err, value=value)
    lines = dict(vs_F=value[..., 0].mean(axis=1), vs_G=(value[..., 0]-gap).mean(axis=1))
    for j, name in enumerate(MODELS[1:], 1):
        lines['mse_'+name] = (err[..., j]-err[..., 0]).mean(axis=1)
        lines['gain_'+name] = (value[..., 0]-value[..., j]).mean(axis=1)
    old = panel[..., 2:, 1].mean(axis=-1)
    retention = dict(F=float(old[..., 0].mean()),
                     full=float(np.where(choice[..., 0], old[..., 1], old[..., 0]).mean()))
    retention['passed'] = retention['full'] <= 1.05*retention['F']
    return curves, lines, retention


def describe(mask, gap, pick, mean, spread, indices):
    take = mask & pick
    useful = mask & (gap > 0)
    hits = take & useful
    def avg(a, valid):
        return float(a[valid].mean()) if valid.any() else None
    return dict(eligible=int(mask.sum()), useful=int(useful.sum()), chosen=int(take.sum()),
                hits=int(hits.sum()), missed=int((useful & ~take).sum()),
                false_growth=int((take & ~useful).sum()),
                lines_G=int(take.any(axis=1).sum()), lines_F=int((mask & ~take).any(axis=1).sum()),
                precision=fraction(hits, take, indices), recall=fraction(hits, useful, indices),
                mse=avg((mean-gap)**2, mask), spread=avg(spread, mask),
                forecast_G=avg(mean, take), actual_G=avg(gap, take),
                gain=float(np.where(take, gap, 0.).mean()))


def summarize(meta, curves, lines, old):
    main = family({k: v for k, v in lines.items() if not k.startswith('vs_')})
    controls = family({k: lines[k] for k in ('vs_F', 'vs_G')})
    weights = bootstrap_weights(len(meta['ids']), int(meta['ids'][0, 0]))
    groups = dict(all=meta['available'], width3=meta['width'] == 3, width6=meta['width'] == 6)
    by_width = {}
    for j, name in enumerate(MODELS):
        x = [curves[k][..., j] for k in ('choice', 'mean', 'spread')]
        by_width[name] = {k: describe(mask, curves['gap'], *x, weights) for k, mask in groups.items()}
    row = by_width['full']['all']
    coverage = min(row['lines_F'], row['lines_G']) >= 12
    primary = all(r['passed'] for r in main.values())
    practical = primary and all(r['passed'] for r in controls.values()) and old['passed'] and coverage
    return dict(primary=primary, practical=practical, main=main, controls=controls,
                coverage=coverage, old=old, by_width=by_width)


def analyze(source, name, out):
    meta, panel = read(source, SOURCES[name])
    curves, lines, old = effects(meta, panel)
    report = summarize(meta, curves, lines, old)
    report['input_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    np.savez_compressed(out/f'effects_{name}.npz', **meta, **curves)
    table(out/f'lines_{name}.csv', (dict(source=s, line=j, **{k: v[i] for k, v in lines.items()})
                                    for i, (s, j) in enumerate(meta['ids'])))
    return report


def run(root, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(exist_ok=False)
    result = {k: analyze(root/f'{k}.npz', k, out) for k in SOURCES}
    result['passed'] = all(r['practical'] for r in result.values())
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('B-depth-19', result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('life_results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.life_results, args.output)
