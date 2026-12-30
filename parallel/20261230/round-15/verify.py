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
ORDER = ['Life-H15','D-routing-15','D-temporal-15','B-depth-15']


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
    for key in ('protocol','code','results','diagnostic','paired'):
        if key in info:
            older = listing(info[key])
            if not older or any(final.get(k)!=v for k,v in older.items()):
                raise ValueError('Changed history '+key)
            if key=='results' and set(older)!={k for k in final if k.startswith('results/') or
                                                k in ('run.log',*info['protocol_files'],*info['code_files'])}:
                raise ValueError('Incomplete primary archive')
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
    run(life/'audit15.py',life/'results')
    run(life/'audit_matched.py',life/'matched')
    for branch in roots[1:]:
        run(branch/'audit15.py',life/'results',branch/'results')
    with tempfile.TemporaryDirectory() as work:
        clone = Path(work)
        for path in ('decompose.py','matched/test.npz','matched/summary.json','matched/decisions.npz'):
            (clone/path).parent.mkdir(exist_ok=True)
            (clone/path).write_bytes((life/path).read_bytes())
        run(clone/'decompose.py')
        for path in ('decomposition.json','matched_cases.csv'):
            if (clone/path).read_bytes()!=(life/path).read_bytes():
                raise ValueError(path)
    summary = collect(roots)
    if json.loads((ROOT/'summary.json').read_text())!=summary:
        raise ValueError('Summary changed')
    if render(summary)!=(ROOT/'choices.svg').read_text():
        raise ValueError('Figure changed')
    print('Summary, decomposition, 360 cases and figure verified')


def main(args):
    if len(args) not in (0,4) or not __debug__:
        raise SystemExit('python3 -B verify.py [LIFE ROUTING TEMPORAL DEPTH]')
    print('Round 15:',len(check(ROOT)),'files verified',flush=True)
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
