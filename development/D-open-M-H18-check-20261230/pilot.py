"""Open-M-P18. Run the unchanged Open-M code on a disjoint test key."""
import base64
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import struct
import sys

import torch

from agent import BASELINES, MODES
from bridge import PARENT
from evaluate import compare
import run
import simulator

HERE = Path(__file__).resolve().parent
SEEDS = (2910101, 2910102, 2920101, 2920102, 2930101, 2930102)
SCENARIOS = ('S', 'L', 'X')
INDEX = 101
METHODS = BASELINES + MODES
ARCHIVE = 'c4d4578ea14723cd0c5bd41ec131ebd9e6e085e87bf5a4898bc16f93306fe3f8'
PRIOR = 'b7bcdda87999970cb1e09db13d4cd9a8014842634b4ecb9c1b5266cf75e2767e'


def check_sources():
    for path, digest in [(HERE/'ORIGINAL-SHA256SUMS', ARCHIVE), (PARENT/'SHA256SUMS', PRIOR)]:
        manifest = path.read_bytes()
        if sha256(manifest).hexdigest() != digest:
            raise ValueError('Different version of ' + path.name)
        for line in manifest.decode().splitlines():
            expected, name = line.split('  ', 1)
            if sha256((path.parent / name).read_bytes()).hexdigest() != expected:
                raise ValueError('Changed ' + name)
    reserved = {simulator._key(seed, split, j)
                for seed in simulator.original.JOBS
                for split, length in [('train', 64), ('test', 16), ('probe', 4),
                                      ('old', 4), ('current', 4)]
                for j in range(length)}
    test = {simulator._key(s, 'test', INDEX) for s in SEEDS}
    if len(test) != len(SEEDS) or test & reserved or len(reserved) != 30*92:
        raise ValueError('Unexpected key collision')
    print(len(reserved), 'reserved keys disjoint from', len(test), 'pilot keys', flush=True)


def compress_weights(rows):
    # The original tensors are float32. Check the lossless round trip of both heads.
    for event in rows:
        plan = event['plan']
        if plan:
            a, b = plan.pop('weights')
            flat = a+b
            fmt = '<' + 'f'*len(flat)
            blob = struct.pack(fmt, *flat)
            if len(a) != len(b) or list(struct.unpack(fmt, blob)) != flat:
                raise ValueError('Cannot preserve attention weights')
            plan['weights_f32le'] = base64.b64encode(blob).decode('ascii')


def save_trace(out, stem, records):
    payload = json.dumps(records, separators=(',', ':'), allow_nan=False).encode()
    binary = gzip.compress(payload, compresslevel=6, mtime=0)
    # Chunk only the compressed transport, not decisions or numerical values.
    for part, offset in enumerate(range(0, len(binary), 800000)):
        suffix = '' if len(binary) <= 800000 else f'.part{part:02}'
        with (out / (stem + '.json.gz' + suffix)).open('xb') as f:
            f.write(binary[offset:offset+800000])


def one(job):
    out, seed = job
    torch.set_num_threads(1)
    model_file = out/f'model-{seed}.json'
    run.write(model_file, run.fit(seed, 64))
    net, meta = run.load(model_file)
    boundaries = simulator.cuts(seed, 'test', INDEX)
    rows = []
    for path in SCENARIOS:
        tape = simulator.make_tape(seed, 'test', INDEX, path)
        traces = {}
        for mode, (stats, trace) in compare(seed, net, tape, boundaries,
                                            METHODS, diagnose=path == 'S'):
            rows.append(dict(seed=seed, path=path, mode=mode, **stats))
            compress_weights(trace)
            traces[mode] = trace
        # Only the evaluator sees potential replies and clean losses after all paths.
        external = [dict(majority=int(x.desc[0]), clean=x.clean.tolist(),
                         replies=[x.check(0), x.check(1)], tie=int(x.tie)) for x in tape]
        record = dict(seed=seed, path=path, index=INDEX, cuts=boundaries,
                      external=external, traces=traces)
        save_trace(out, f'decisions-{seed}-{path}', record)
    print(seed, meta['examples'], 'training targets,', len(rows), 'trajectories', flush=True)
    return rows


def summary(rows):
    ref = {(v['seed'],v['mode'],v['path']):v for v in rows}
    if len(rows) != len(ref) or len(ref) != len(SEEDS)*len(SCENARIOS)*len(METHODS):
        raise ValueError('Invalid panel')
    means, contrasts = {}, {}
    for mode in METHODS:
        means[mode] = [mean(ref[s,mode,p]['J'] for p in SCENARIOS) for s in SEEDS]
    means['same_cost_window'] = [
        mean(ref[s,'full',p]['same_cost_window']['J'] for p in SCENARIOS)
        for s in SEEDS]
    for mode, values in means.items():
        if mode == 'full':
            continue
        diffs = [v-f for v,f in zip(values,means['full'],strict=True)]
        contrasts[mode] = dict(diffs=diffs, gain=mean(diffs),
                               wins=sum(x>0 for x in diffs), ties=diffs.count(0.0))
    forks = {}
    for key in ('purchase_gain','record_gain','journal_gain','gain'):
        group = 'revision_fork' if key == 'gain' else 'paid_fork'
        data = [ref[s,'full','S'][group] for s in SEEDS]
        eff = [x[key] for x in data if x is not None]
        forks[key] = dict(n=len(eff), mean_all=sum(eff)/len(SEEDS),
                          mean_observed=mean(eff) if eff else None)
    return dict(seeds=SEEDS,index=INDEX,scenarios=SCENARIOS,rows=len(rows),
                loss={m:mean(v) for m,v in means.items()}, contrasts=contrasts, forks=forks,
                full_extra=sum(r['extra'] for r in rows if r['mode']=='full'),
                full_revisions=sum(r['revisions'] for r in rows if r['mode']=='full'))


def main(out):
    check_sources()
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [r for part in pool.map(one, [(out,s) for s in SEEDS]) for r in part]
    run.write(out/'metrics.json', rows)
    run.write(out/'summary.json', summary(rows))
    print('Archived 6 models and 144 trajectories, no formal verdicts.')


if __name__ == '__main__':
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit('python3 -B pilot.py NEW_RESULTS')
    main(Path(sys.argv[1]))
