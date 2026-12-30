"""B-depth-18. Value of a pre-trial growth forecast at different horizons."""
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


def matched_rates(width, available, grow):
    """Expected choice under all permutations within each (line, pre-decision width)."""
    assert width.ndim == 2 and width.shape == available.shape == grow.shape
    assert not (grow & ~available).any()
    rates = np.zeros_like(width, dtype=float)
    varying_groups = 0
    for size in np.unique(width):
        group = available & (width == size)
        count = group.sum(axis=1, keepdims=True)
        chosen = (group & grow).sum(axis=1, keepdims=True)
        varying_groups += int(((chosen > 0) & (chosen < count)).sum())
        rates += group * (chosen / np.maximum(count, 1))
    np.testing.assert_allclose(rates.sum(axis=1), grow.sum(axis=1), rtol=0, atol=1e-12)
    return rates, varying_groups


def contrasts(f, g, available, grow, rates):
    """Both losses have axes line, decision, horizon. Missing G falls back to F."""
    assert f.shape == g.shape and f.ndim == 3 and f.shape[:2] == available.shape
    assert grow.shape == rates.shape == available.shape
    assert np.isfinite(f).all() and np.isfinite(g[available]).all()
    gap = np.where(available[..., None], f-g, 0.)
    vs_f = gap * grow[..., None]
    vs_g = vs_f - gap
    timing = (grow.astype(float)-rates)[..., None] * gap
    return dict(loss_F=f, loss_G=f-gap, loss_pick=f-vs_f, growth=gap,
                vs_F=vs_f, vs_G=vs_g, timing=timing)


def count_choices(available, grow, gap):
    useful = (gap > 0) & available
    return dict(eligible=int(available.sum()), useful=int(useful.sum()),
                taken=int((grow & useful).sum()), missed=int((~grow & useful).sum()),
                false_growth=int((grow & ~useful).sum()),
                held=int((available & ~grow & ~useful).sum()),
                tied=int((available & (gap == 0)).sum()))


def summarize(curves, old_f, old_g, available, grow, varied):
    half = curves['growth'].shape[-1] // 2
    assert half > 0
    lines = {k: v.mean(axis=(1, 2)) for k, v in curves.items()}
    for key in ('vs_F', 'vs_G', 'timing'):
        lines[key + '_late'] = curves[key][..., -half:].mean(axis=(1, 2))
    main = family({k: lines[k] for k in ('vs_F', 'vs_G', 'vs_F_late', 'vs_G_late')})
    controls = family({k: lines[k] for k in ('timing', 'timing_late')})
    old = dict(F=float(old_f.mean()), G=float(np.where(available, old_g, old_f).mean()),
               pick=float(np.where(grow, old_g, old_f).mean()))
    old['passed'] = old['pick'] <= 1.05 * min(old['F'], old['G'])
    gap = curves['growth']
    first, late = gap[..., 0], gap[..., -half:].mean(axis=-1)
    horizons = {k: count_choices(available, grow, x)
                for k, x in [('first', first), ('full', gap.mean(axis=-1)), ('late', late)]}
    changes = dict(gained=int(((first <= 0) & (late > 0)).sum()),
                   lost=int(((first > 0) & (late <= 0)).sum()))
    primary = all(row['passed'] for row in main.values())
    practical = primary and old['passed'] and all(row['passed'] for row in controls.values())
    summary = dict(primary=primary, practical=practical, main=main, controls=controls,
                   old=old, means={k: float(v.mean()) for k, v in lines.items()},
                   horizons=horizons, changes=changes, varying_groups=varied)
    return lines, summary


SOURCES = {'test': 181101, 'confirm': 181201}


def read(path, first_seed):
    with np.load(path, allow_pickle=False) as z:
        ids, law, warm, modes = (z[k] for k in ('seeds', 'law', 'warm', 'modes'))
        assert modes.tolist().count('full') == 1
        idx = modes.tolist().index('full')
        log, score, ledger = (z[k][:, idx] for k in ('log', 'scores', 'ledger'))
        panel = z['panel']
    expected = [(s, j) for s in range(first_seed, first_seed+4) for j in range(32)]
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(warm, np.where(ids[:, 1]//2 % 2, 160, 12))
    assert law.shape == (128, 4) and np.isin(law, [0, 1]).all()
    assert log.shape == (128, 4, 10) and np.isfinite(log).all()
    assert score.shape == (128, 4, 3) and ledger.shape == (128, 4, 4, 4)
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
    assert np.isfinite(score[ok, :2]).all()
    np.testing.assert_array_equal(prior[ok], np.argmax(score[ok, :2], axis=-1))
    grow = ok & (prior == 1)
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
    meta = dict(ids=ids, warm=warm, law=law, width=w, available=ok, grow=grow,
                scores=np.where(ok[..., None], score[..., :2], 0.))
    return meta, panel[:, :, 0]


def trajectory(meta, curves):
    ok, grow = meta['available'], meta['grow']
    groups = dict(all=np.ones_like(ok), eligible=ok, pick_F=ok & ~grow, pick_G=grow,
                  width3=meta['width'] == 3, width6=meta['width'] == 6,
                  warm12=ok & (meta['warm'][:, None] == 12),
                  warm160=ok & (meta['warm'][:, None] == 160))
    for key, mask in groups.items():
        if mask.any():
            for h in range(4):
                yield dict(group=key, generation=h+1, n=int(mask.sum()),
                           **{k: arr[mask, h].mean() for k, arr in curves.items()})


def analyze(source, name, out):
    meta, panel = read(source, SOURCES[name])
    ok, grow = meta['available'], meta['grow']
    rate, varied = matched_rates(meta['width'], ok, grow)
    loss = .8*panel[..., 0]+.2*panel[..., 1]+5e-10*panel[..., 2]
    curves = contrasts(loss[:, :, 0], loss[:, :, 1], ok, grow, rate)
    old = panel[:, :, :, 2:, 1].mean(axis=-1)
    lines, report = summarize(curves, old[..., 0], old[..., 1], ok, grow, varied)
    report['input_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    np.savez_compressed(out/f'effects_{name}.npz', **meta, rates=rate, **curves)
    table(out/f'lines_{name}.csv', (dict(source=s, line=j, **{k: v[i] for k, v in lines.items()})
                                    for i, (s, j) in enumerate(meta['ids'])))
    table(out/f'trajectory_{name}.csv', trajectory(meta, curves))
    return report


def run(root, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(exist_ok=False)
    result = {k: analyze(root/f'{k}.npz', k, out) for k in SOURCES}
    result['passed'] = all(r['practical'] for r in result.values())
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('B-depth-18', result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('life_results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.life_results, args.output)
