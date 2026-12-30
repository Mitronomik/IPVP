"""Run four studies in parallel, in order ROUTING TEMPORAL DEPTH LIFE. Use --output NEW_DIRECTORY for repeats."""
import argparse, datetime, json, os, subprocess, sys, time
from pathlib import Path

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies',nargs=4,type=Path,metavar='STUDY')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output',type=Path)
    group.add_argument('--in-place',action='store_true')
    args=parser.parse_args()
    scripts={'D-routing-14':'route14.py','D-temporal-14':'time14.py','B-depth-14':'depth14.py','Life-H14':'life14.py'}
    threads=dict.fromkeys(('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'),'1')
    threads['KMP_USE_SHM']='0'
    roots=dict(zip(scripts,[p.resolve() for p in args.studies]))
    loc=args.output.resolve() if args.output else Path(__file__).resolve().parent
    dest={k:loc/k if args.output else v for k,v in roots.items()}
    if args.output:
        loc.mkdir(parents=True,exist_ok=False)
        for folder in dest.values():
            folder.mkdir()
    if (loc/'run.json').exists():
        raise SystemExit('Run receipt already exists')
    for k,v in roots.items():
        if not (v/scripts[k]).is_file() or any((dest[k]/f).exists() for f in ('results','run.log')):
            raise SystemExit('Check script and destination for '+k)
    runs,active={},{}
    start=time.monotonic()
    for k,v in roots.items():
        cmd=[sys.executable,'-B',scripts[k],str(dest[k]/'results')]
        with (dest[k]/'run.log').open('xb') as log:
            runs[k]=dict(script=scripts[k],started_utc=stamp())
            active[k]=subprocess.Popen(cmd,cwd=v,env={**os.environ,**threads},stdout=log,stderr=subprocess.STDOUT)
        print(k,'started',flush=True)
    while active:
        for k,job in list(active.items()):
            code=job.poll()
            if code is not None:
                runs[k].update(ended_utc=stamp(),exit_code=code)
                print(k,'exit',code,flush=True)
                del active[k]
        time.sleep(.2)
    receipt=dict(threads=threads,python=sys.version.split()[0],runs=runs,elapsed_seconds=round(time.monotonic()-start,2))
    with (loc/'run.json').open('x') as out:
        print(json.dumps(receipt,indent=2),file=out)
    if any(v['exit_code'] for v in runs.values()):
        raise SystemExit('Inspect each run.log')

if __name__=='__main__':
    main()
