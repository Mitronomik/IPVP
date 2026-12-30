"""Rebuild only the missing JSON from hash-checked event inputs, without training or sampling."""
from pathlib import Path
import hashlib
import json
import numpy as np
import time10 as experiment


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    root = Path(__file__).resolve().parent
    original = (root/'registered/time10.py').read_bytes()
    assert hashlib.sha256(original).hexdigest() == '69b8d6cf26f444172a12304b0dae723190947fe0dcc548b8eec2ceadc3d8a497'
    before = b'        checks[w] = check\n'
    after = b'        checks[w] = {k: bool(v) for k, v in check.items()}\n'
    assert original.count(before)==1 and (root/'time10.py').read_bytes()==original.replace(before,after)
    records = (root/'before-recovery.sha256').read_text().splitlines()
    assert len(records)==30
    for line in records:
        sha,name = line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    folder = root/'results'
    rows,lines = [],[]
    for seed in experiment.SEEDS:
        with np.load(folder/f'events_{seed}.npz',allow_pickle=False) as z:
            detail,score = experiment.summarize(seed,dict(z))
        rows.extend(detail)
        lines.extend(score)
    experiment.nine.write_table(folder/'lines.csv',lines,True)
    experiment.nine.write_table(folder/'metrics.csv',rows,True)
    result = experiment.combine(lines)
    dest = folder/'summary.json'
    body = json.dumps(result,indent=2,allow_nan=False)+'\n'
    if dest.exists():
        assert dest.read_text()==body
    else:
        with dest.open('x') as out:
            out.write(body)
    print("All 30 original hashes and two regenerated tables match. Only JSON bool conversion changed.")
    print("SHA256 summary.json",hashlib.sha256(body.encode()).hexdigest())
    print({k:v for k,v in result.items() if k not in ('cells','shortening')})


if __name__=='__main__':
    main()
