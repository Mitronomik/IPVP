"""Run from a complete IPVP clone, or supply five exported directories."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from collect import collect
from plot import render

ROOT = Path(__file__).resolve().parent
ORDER = ['Life-H16','D-routing-16','D-temporal-16','B-depth-16']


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
    for key in ('protocol','code','results'):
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
    run(life/'audit16.py',life/'results')
    for branch in roots[1:]:
        run(branch/'audit16.py',life/'results',branch/'results')
    from cases import export
    if export(life/'results')!=(life/'cases.csv').read_text():
        raise ValueError('Cases differ')
    from diagnostics import describe
    if json.loads((ROOT/'diagnostics.json').read_text())!=describe(life/'results'):
        raise ValueError('Descriptive analysis changed')
    summary = collect(roots)
    if json.loads((ROOT/'summary.json').read_text())!=summary:
        raise ValueError('Summary changed')
    if render(summary)!=(ROOT/'choices.svg').read_text():
        raise ValueError('Figure changed')
    print('Summary, 768 cases and figure verified')


def main(args):
    if len(args) not in (0,5) or not __debug__:
        raise SystemExit('python3 -B verify.py [LIFE ROUTING TEMPORAL DEPTH SIGNAL]')
    print('Round 16:',len(check(ROOT)),'files verified',flush=True)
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
        extra = json.loads((ROOT/'signal.json').read_text())
        if extra['base']!=info[0]['report'] or extra['branch']!=info[0]['branch']:
            raise ValueError('Supplement does not follow H16')
        signal = Path(args[4]).resolve() if args else Path(tmp)/extra['id']
        if not args:
            materialize(extra,signal)
        if len(check(signal,extra['manifest_sha256']))+1!=extra['files']:
            raise ValueError('Wrong supplemental file count')
        subprocess.run([sys.executable,'-B',signal/'audit_signal.py',roots[0]/'results',signal/'results'],check=True)
        for script,source,dest in [('inspect_signal.py','results','cases.csv'),
                                   ('sensitivity.py','cases.csv','sensitivity.json')]:
            out = subprocess.check_output([sys.executable,'-B',signal/script,signal/source])
            if out!=(signal/dest).read_bytes():
                raise ValueError('Difference in '+dest)
        print(extra['id'],extra['files'],'files verified, including 2048 cases')


if __name__=='__main__':
    main(sys.argv[1:])
