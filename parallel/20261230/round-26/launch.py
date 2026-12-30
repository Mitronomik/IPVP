"""Run H26 in a new directory. Life supplies the same records to two parallel analyses."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

NAMES = ('Life-H26','D-routing-26','D-temporal-26','B-depth-26')
SCRIPTS = ('life26.py','route26.py','time26.py','depth26.py')


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('choice',type=Path)
    parser.add_argument('life21',type=Path)
    parser.add_argument('life22',type=Path)
    parser.add_argument('life25',type=Path)
    parser.add_argument('depth21',type=Path)
    parser.add_argument('depth22',type=Path)
    parser.add_argument('depth23',type=Path)
    parser.add_argument('depth24',type=Path)
    parser.add_argument('depth25',type=Path)
    parser.add_argument('folders',type=Path,nargs=4,metavar='SOURCE')
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--in-place',action='store_true')
    destination.add_argument('--output',type=Path)
    args = parser.parse_args()
    roots = [f.resolve() for f in args.folders]
    hub = args.output.resolve() if args.output else Path(__file__).resolve().parent
    dest = [hub/name for name in NAMES] if args.output else roots
    if args.output:
        hub.mkdir(parents=True,exist_ok=False)
        for folder in dest:
            folder.mkdir()
    if (hub/'run.json').exists():
        raise ValueError('Refuse to replace an existing run')
    for folder,script,d in zip(roots,SCRIPTS,dest):
        if not args.output and script=='depth26.py':
            continue
        if not (folder/script).is_file() or any((d/f).exists() for f in ('results','run.log')):
            raise ValueError('Check paths or use a new directory')
    threads = dict.fromkeys(('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'),'1')
    threads['KMP_USE_SHM']='0'
    env = {**os.environ,**threads}
    journal = dict(python=sys.version.split()[0],threads=threads,runs={})
    start = time.monotonic()
    for stage in (((0,3) if args.output else (0,)),(1,2)):
        active = {}
        for j in stage:
            name = NAMES[j]
            source = dest[0]/'results' if j in (1,2) else args.choice.resolve()
            command = [sys.executable,'-B',SCRIPTS[j],str(source),str(dest[j]/'results')]
            if j in (0,3):
                command.insert(-1,str((args.life21 if j==0 else args.depth21).resolve()))
                command.insert(-1,str((args.life22 if j==0 else args.depth22).resolve()))
            if j==3:
                command.insert(-1,str(args.depth23.resolve()))
                command.insert(-1,str(args.depth24.resolve()))
                command.insert(-1,str(args.depth25.resolve()))
            if j==0:
                command.insert(-1,str(args.life25.resolve()))
            journal['runs'][name] = dict(started=stamp())
            with (dest[j]/'run.log').open('xb') as log:
                active[name] = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=roots[j],env=env)
            print('started',name,flush=True)
        while active:
            for name,p in list(active.items()):
                code = p.poll()
                if code is not None:
                    journal['runs'][name].update(ended=stamp(),code=code)
                    print(name,'exit',code,flush=True)
                    del active[name]
            time.sleep(.1)
        if any(a['code'] for a in journal['runs'].values()):
            break
    journal['elapsed_seconds'] = round(time.monotonic()-start,3)
    (hub/'run.json').write_text(json.dumps(journal,indent=2)+'\n')
    if any(a['code'] for a in journal['runs'].values()):
        raise SystemExit('Inspect run.log')


if __name__=='__main__':
    main()
