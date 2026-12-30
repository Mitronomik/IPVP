"""Run sequential H20 paths and reserved confirmation once, then run all three transfer tests concurrently."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

NAMES = ('Life-H20','D-routing-20','D-temporal-20','B-depth-20')
SCRIPTS = ('life20.py','route20.py','time20.py','depth20.py')


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs=4,metavar='SOURCE')
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--in-place',action='store_true')
    destination.add_argument('--output',type=Path)
    parser.add_argument('--workers',type=int,default=3)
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
        if not (folder/script).is_file() or any((d/f).exists() for f in ('results','run.log')):
            raise ValueError('Check paths or use a new directory')
    threads = dict.fromkeys(('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'),'1')
    threads['KMP_USE_SHM']='0'
    env = {**os.environ,**threads}
    journal = dict(python=sys.version.split()[0],threads=threads,workers=args.workers,runs={})
    start = time.monotonic()
    for stage in ((0,),(1,2,3)):
        active = {}
        for j in stage:
            name = NAMES[j]
            command = [sys.executable,'-B',SCRIPTS[j]]
            if j:
                command.append(str(dest[0]/'results'))
            command.append(str(dest[j]/'results'))
            if not j:
                command.extend(['--workers',str(args.workers)])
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
