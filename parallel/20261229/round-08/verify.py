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
        if out and (name.startswith('results/') or name in ('rule.npz','rule.json')):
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


def main(args):
    if len(args) not in (0,3) or not __debug__:
        raise SystemExit('python3 verify.py [ROUTING TEMPORAL DEPTH]')
    print('round-08',check(local(ROOT)),'files verified')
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
            if not args:
                archived=git(s['results'],s['folder'])
                for name in ['run.log']+[str(f.relative_to(dest)) for f in (dest/'results').rglob('*') if f.is_file()]:
                    if archived(name)!=read(name):
                        raise ValueError('Raw file changed after results commit: '+name)
                for key in ('protocol','code'):
                    earlier=git(s[key],s['folder'])
                    for name in s[key+'_files']:
                        if earlier(name)!=read(name):
                            raise ValueError('Changed after registration: '+name)
            print(s['id'],n,'files verified')
            dirs.append(dest)
        assert (dirs[1]/'rule.json').is_file() and (dirs[1]/'rule.npz').is_file()
        computed=recalc(dirs)
        if not compare(computed,json.loads((ROOT/'summary.json').read_text())):
            raise ValueError('Results differ from summary.json')
        print('Primary arrays reproduce summary.json')
        from compare_scores import compare_scores
        compare_scores(computed,dirs)
        print('Branch verdicts and specified comparisons match')
        from periods import calculate
        split = calculate(dirs[1])
        assert compare(split,json.loads((ROOT/'periods.json').read_text()))
        assert compare(split['estimates']['overall'],computed['D-temporal-08']['posthoc']['matched_change']['full_minus_rule'])
        print('Post hoc contributions sum to the reward gap')
        from plot import render, curves
        if render(curves(dirs[1])) != (ROOT/'recovery.svg').read_text():
            raise ValueError('Recovery plot changed')
        print('Paired source selections reproduce recovery.svg')


if __name__=='__main__':
    main(sys.argv[1:])
