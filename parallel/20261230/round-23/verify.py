"""Run from a complete IPVP clone, or supply four exported directories plus H21 and H22 results."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from collect import collect

ROOT = Path(__file__).resolve().parent
ORDER = ['Life-H23','D-routing-23','D-temporal-23','B-depth-23']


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
            keys = ['protocol_files','code_files','result_files']
            limit = ('protocol','code','results').index(key)
            if set(older)!=set().union(*(info[k] for k in keys[:limit+1])):
                raise ValueError('Incorrect archive at '+key)
    if info.get('original'):
        first = listing(info['original'])
        if first['life23.py']!=final['life23_v1.py'] or first['PROTOCOL.md']!=final['PROTOCOL.md']:
            raise ValueError('Original Life code not preserved')
    for name in names:
        if '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError(name)
        p = dest/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(fetch(tip,name))


def audit(roots,models):
    life = roots[0]
    def run(script,*folders):
        subprocess.run([sys.executable,'-B',script,*folders],check=True)
    run(life/'audit23.py',life/'results')
    run(life/'physics23.py',life/'results')
    run(life/'replay23.py',life/'results',*models)
    for branch in roots[1:3]:
        run(branch/'audit23.py',life/'results',branch/'results')
    run(roots[3]/'audit23.py',roots[3]/'results')
    run(ROOT/'check_shift.py',ROOT/'shift',*models,life/'results')
    from effect import report as effects
    if effects(life/'results')!=json.loads((ROOT/'effect.json').read_text()):
        raise ValueError('One-step consequences changed')
    if json.loads((ROOT/'summary.json').read_text())!=collect(roots):
        raise ValueError('Summary changed')
    print('Verified four studies and H23-S including 1474560 and 221184 decisions')


def main(args):
    if len(args) not in (0,6) or not __debug__:
        raise SystemExit('python3 -B verify.py [LIFE ROUTING TEMPORAL DEPTH LIFE21_RESULTS LIFE22_RESULTS]')
    print('Round 23:',len(check(ROOT)),'files verified',flush=True)
    info = json.loads((ROOT/'studies.json').read_text())
    source = json.loads((ROOT/'sources.json').read_text())
    plan = source['studies']
    if [q['id'] for q in info]!=ORDER:
        raise ValueError('Unexpected studies')
    with tempfile.TemporaryDirectory() as tmp:
        roots = []
        for i,s in enumerate(info):
            if s['protocol']!=plan[i]['plan'] or s.get('original',s['code'])!=plan[i]['code']:
                raise ValueError('Design changed')
            root = Path(args[i]).resolve() if args else Path(tmp)/s['id']
            if not args:
                materialize(s,root)
            if len(check(root,s['manifest_sha256']))+1!=s['files']:
                raise ValueError('Wrong file count')
            print(s['id'],s['files'],'files including manifest',flush=True)
            roots.append(root)
        if args:
            models = [Path(p).resolve() for p in args[4:]]
        else:
            models = []
            for n,ref in [(21,source['prior'][0]['base']),(22,info[0]['base'])]:
                directory = Path(tmp)/str(n)
                directory.mkdir()
                (directory/'models.npz').write_bytes(git('show',ref+f':imports/life-h{n}/20261230/results/models.npz'))
                models.append(directory)
            from references import report
            if report()!=json.loads((ROOT/'references.json').read_text()):
                raise ValueError('Parallel sources changed')
            print('Source tables from D45 and B75 verified')
        audit(roots,models)


if __name__=='__main__':
    main(sys.argv[1:])
