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


def check(read,expected=None,out=None,manifest='SHA256SUMS'):
    raw=read(manifest)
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
        if out and name.startswith(('results/','paired/')):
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
    if len(args) not in (0,4) or not __debug__:
        raise SystemExit('python3 verify.py [ROUTING TEMPORAL DEPTH LIFE]')
    print('round-14',check(local(ROOT)),'files verified')
    from recheck import recalc
    info=json.loads((ROOT/'studies.json').read_text())
    if [x['id'] for x in info]!=['D-routing-14','D-temporal-14','B-depth-14','Life-H14']:
        raise ValueError('Study order or coverage changed')
    with tempfile.TemporaryDirectory() as tmp:
        dirs=[]
        for i,s in enumerate(info):
            dest=Path(tmp)/s['id']
            read=local(Path(args[i])) if args else git(s['report'],s['folder'])
            n=check(read,s['manifest_sha256'],dest)
            if n+1!=s['files']:
                raise ValueError('File count mismatch for '+s['id'])
            if s['id']=='Life-H14':
                if read('first-run.log')!=read('run.log'):
                    raise ValueError('First Life journal differs')
                if check(lambda name: read(name if name=='FIRST.sha256' else 'results/'+name),
                         manifest='FIRST.sha256')!=51:
                    raise ValueError('Incomplete initial Life manifest')
                if not args:
                    for key in ('first','diagnostic','paired'):
                        origin=git(s[key],s['folder'])
                        for name in s[key+'_files']:
                            if origin(name)!=read(name):
                                raise ValueError('Life diagnostic history changed: '+name)
            if not args:
                archived=git(s['results'],s['folder'])
                for name in ['run.log']+[str(f.relative_to(dest)) for f in (dest/'results').rglob('*') if f.is_file()]:
                    if archived(name)!=read(name):
                        raise ValueError('Raw file changed after results commit: '+name)
                for key in ('protocol','code'):
                    if key not in s:
                        continue
                    earlier=git(s[key],s['folder'])
                    for name in s[key+'_files']:
                        if earlier(name)!=read(name):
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
        from paired_check import verify_paired
        verify_paired(dirs[-1])
        print('Matched Life continuations verified')
        from plot import render
        if render(computed) != (ROOT/'effects.svg').read_text():
            raise ValueError('Plot changed')
        print('Reported effects reproduce effects.svg')


if __name__=='__main__':
    main(sys.argv[1:])
