"""Verify frozen studies and recompute the summary. No branch switch or network calls."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check(read,expected=None,out=None):
    raw=read('SHA256SUMS')
    if expected and digest(raw)!=expected:
        raise ValueError('Manifest mismatch')
    seen=set()
    for line in raw.decode('utf-8').splitlines():
        sha,name=line.split('  ',1)
        if name in seen or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError(name)
        seen.add(name)
        content=read(name)
        if digest(content)!=sha:
            raise ValueError('Checksum mismatch for '+name)
        if out and name.startswith('results/'):
            dest=out/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(content)
    if not seen:
        raise ValueError('Empty manifest')
    return len(seen)


def local(base):
    return lambda n: (base/n).read_bytes()


def git(commit,folder):
    def read(name):
        return subprocess.check_output(['git','show',f'{commit}:{folder}/{name}'],cwd=ROOT)
    return read


def compare(x,y):
    if isinstance(y,dict):
        return x.keys()==y.keys() and all(compare(x[k],v) for k,v in y.items())
    if isinstance(y,list):
        return len(x)==len(y) and all(compare(a,b) for a,b in zip(x,y))
    if isinstance(y,float):
        return abs(x-y)<1e-10
    return x==y


def validate_recovery(read):
    old = read('registered/time10.py')
    patch = b'        checks[w] = check\n'
    replacement = b'        checks[w] = {k: bool(v) for k, v in check.items()}\n'
    if old.count(patch)!=1 or old.replace(patch,replacement)!=read('time10.py'):
        raise ValueError('Change outside JSON conversion')
    before = read('before-recovery.sha256').decode().splitlines()
    if len(before)!=30 or len(set(before))!=30:
        raise ValueError('Original outputs missing')
    for line in before:
        sha,name = line.split('  ',1)
        if not name.startswith('results/') or '..' in name or digest(read(name))!=sha:
            raise ValueError('Data changed during recovery')
    if digest(read('results/summary.json')).encode() not in read('recovery.log'):
        raise ValueError('Rebuilt summary changed')


def main(args):
    if len(args) not in (0,3) or not __debug__:
        raise SystemExit('python3 verify.py [ROUTING TEMPORAL DEPTH]')
    print('round-10',check(local(ROOT)),'files verified')
    from recheck import recalc
    info=json.loads((ROOT/'studies.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        dirs=[]
        for i,s in enumerate(info):
            dest=Path(tmp)/s['id']
            read=local(Path(args[i])) if args else git(s['report'],s['folder'])
            n=check(read,s['manifest_sha256'],dest)
            if n+1!=s['files']:
                raise ValueError('File count mismatch for '+s['id'])
            if 'repair' in s:
                validate_recovery(read)
            if not args:
                archived=git(s['results'],s['folder'])
                for name in ['run.log']+[str(f.relative_to(dest)) for f in (dest/'results').rglob('*') if f.is_file()]:
                    if archived(name)!=read(name):
                        raise ValueError('Raw file changed after results commit: '+name)
                for key in ('protocol','code','evidence','repair'):
                    if key not in s:
                        continue
                    earlier=git(s[key],s['folder'])
                    for name in s[key+'_files']:
                        target = 'registered/'+name if key=='code' and 'repair' in s else name
                        if earlier(name)!=read(target):
                            raise ValueError('Changed after registration: '+name)
            print(s['id'],n,'files verified')
            dirs.append(dest)
        computed=recalc(dirs)
        if not compare(computed,json.loads((ROOT/'summary.json').read_text())):
            raise ValueError('Results differ from summary.json')
        print('Primary arrays reproduce summary.json')
        from compare_scores import compare_scores
        compare_scores(computed,dirs)
        print('Branch verdicts and specified comparisons match')
        from aligned import aligned
        if not compare(aligned(dirs[1]),json.loads((ROOT/'aligned.json').read_text())):
            raise ValueError('Aligned temporal windows differ from aligned.json')
        print('Matched-window diagnostics agree')
        from plot import render, curves
        if render(curves(dirs[1])) != (ROOT/'recovery.svg').read_text():
            raise ValueError('Comparison plot changed')
        print('Paired rewards reproduce recovery.svg')


if __name__=='__main__':
    main(sys.argv[1:])
