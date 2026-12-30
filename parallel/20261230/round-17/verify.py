"""Run from a complete IPVP clone, or supply four exported directories."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from collect import collect
from plot import render

ROOT = Path(__file__).resolve().parent
ORDER = ['Life-H17','D-routing-17','D-temporal-17','B-depth-17']


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check(folder,expected=None):
    raw = (folder/'SHA256SUMS').read_bytes()
    if expected and digest(raw)!=expected:
        raise ValueError('Manifest mismatch')
    seen = set()
    for line in raw.decode().splitlines():
        sha,name = line.split('  ',1)
        p = folder/name
        if name in seen or '..' in Path(name).parts or Path(name).is_absolute() or p.is_symlink():
            raise ValueError('Invalid path '+name)
        if digest(p.read_bytes())!=sha:
            raise ValueError('Changed '+name)
        seen.add(name)
    if not seen:
        raise ValueError('Empty manifest')
    return seen


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def materialize(info,dest):
    root,tip = info['folder'],info['report']
    def fetch(commit,name):
        return git('show',commit+':'+root+'/'+name)
    doc = fetch(tip,'SHA256SUMS')
    if digest(doc)!=info['manifest_sha256']:
        raise ValueError('Invalid study pin')
    names = [s.split('  ',1)[1] for s in doc.decode().splitlines()]
    names.append('SHA256SUMS')
    # Compare historical Git blob identities, including logs, before using data.
    def listing(commit):
        tree = git('ls-tree','--full-tree','-r','-z',commit+':'+root)
        records = [row.split(b'\t',1) for row in tree.split(b'\0') if row]
        return {key.decode():meta for meta,key in records}
    final = listing(tip)
    if set(names)!=set(final):
        raise ValueError('Unexpected files in '+root+': '+str(sorted(set(names)^set(final))[:8]))
    for key in ('protocol','code','results','addonplan','addoncode','addonraw'):
        if key in info:
            older = listing(info[key])
            if not older or any(final.get(k)!=v for k,v in older.items()):
                raise ValueError('Changed history '+key)
            if key=='results' and set(older)!={k for k in final if k.startswith('results/') or
                                                k in ('run.log',*info['protocol_files'],*info['code_files'])}:
                raise ValueError('Incomplete primary archive')
            if key=='addonraw':
                expected = set(listing(info['results'])) | {'runtime.py','probe_cost/PROTOCOL.md',
                           'probe_cost/measure.py','probe_cost/run.log','probe_cost/results/records.npz',
                           'probe_cost/results/summary.json'}
                if set(older)!=expected:
                    raise ValueError('Incomplete supplemental archive')
    for name in names:
        if '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError(name)
        p = dest/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(fetch(tip,name))


def audit(roots):
    life = roots[0]
    def run(script,*folders):
        subprocess.run([sys.executable,'-B',script,*folders],check=True)
    run(life/'audit17.py',life/'results')
    for branch in roots[1:]:
        run(branch/'audit17.py',life/'results',branch/'results')
    run(life/'probe_cost/audit.py',life/'probe_cost/results')
    for folder in (life,life/'probe_cost'):
        rows = subprocess.check_output([sys.executable,'-B',life/'export.py',folder/'results'])
        if rows!=(folder/'cases.csv').read_bytes():
            raise ValueError('Cases differ')
    summary = collect(roots)
    if json.loads((ROOT/'summary.json').read_text())!=summary:
        raise ValueError('Summary changed')
    if render(summary)!=(ROOT/'choices.svg').read_text():
        raise ValueError('Figure changed')
    print('Summary, 1280 sequential decisions, 128 matched-cost cases and figure verified')


def main(args):
    if len(args) not in (0,4) or not __debug__:
        raise SystemExit('python3 -B verify.py [LIFE ROUTING TEMPORAL DEPTH]')
    print('Round 17:',len(check(ROOT)),'files verified',flush=True)
    info = json.loads((ROOT/'studies.json').read_text())
    plan = json.loads((ROOT/'sources.json').read_text())['studies']
    if [q['id'] for q in info]!=ORDER:
        raise ValueError('Unexpected studies')
    with tempfile.TemporaryDirectory() as tmp:
        roots = []
        for i,s in enumerate(info):
            if s['protocol']!=plan[i]['plan'] or s['code']!=plan[i]['code']:
                raise ValueError('Design changed')
            root = Path(args[i]).resolve() if args else Path(tmp)/s['id']
            if not args:
                materialize(s,root)
            if len(check(root,s['manifest_sha256']))+1!=s['files']:
                raise ValueError('Wrong file count')
            print(s['id'],s['files'],'files including manifest',flush=True)
            roots.append(root)
        audit(roots)


if __name__=='__main__':
    main(sys.argv[1:])
