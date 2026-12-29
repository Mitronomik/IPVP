"""Verify the three study manifests and replay the comparison without training.
Default: read pinned commits from the local IPVP clone, without switching branches.
Optional: pass paths to the three extracted study folders, in table order.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STUDIES = {
    "route": [
        "d6b17331961f401a65609f0cf325dad31d7f6d2d",
        "development/D-routing-01-20261229",
        "1b109ef3dee0da271d3792a6c7ef5e81f725488c6c60e874b650f501793bd0f5"
    ],
    "time": [
        "4f4d551dd2ce8636f0c0b8a3448127d58fe2efed",
        "development/D-temporal-01-20261229",
        "de62b51de94abb6b4be50b91f96f573cd9b86396f78200c9d2016403b04b9747"
    ],
    "depth": [
        "df28f2bbade0eab650051ccf3b97afb0560d317d",
        "cycles/B-depth-01-20261229",
        "631f372adbd5113f4286a1983ac9bf22376055884690f3da0c69d5600dc82519"
    ]
}
TABLES = {'route': ['tasks.csv'], 'time': ['metrics.csv','decisions.csv'], 'depth': ['scores.csv']}

def check(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch for {name}')

def verify(get, expected, wanted=(), output=None):
    raw = get('SHA256SUMS')
    check(raw, expected, 'SHA256SUMS')
    seen=set()
    for line in raw.decode().splitlines():
        sha, name = line.split('  ',1)
        if name in seen or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError(name)
        seen.add(name)
        data = get(name)
        check(data,sha,name)
        if name in wanted:
            (output/name).write_bytes(data)
    if not seen or not set(wanted).issubset(seen):
        raise ValueError('Missing files')
    return len(seen)

def local(folder):
    return lambda name: (folder/name).read_bytes()

def pinned(commit, folder):
    def get(name):
        return subprocess.check_output(['git','show',f'{commit}:{folder}/{name}'],cwd=ROOT)
    return get

def main(args):
    if len(args) not in (0,3):
        raise SystemExit("python3 reproduce.py [ROUTE_DIR TIME_DIR DEPTH_DIR]")
    checks=ROOT/'checks'
    check((checks/'IPVP_Methods_20261229.zip').read_bytes(), '8fcf4dd3dc36e3ddeb2c7ea7514171e5e15cb2d3a2e444a40e462edea4f43ef6', 'archive')
    print('checks',verify(local(checks),'a05b90c6d134b2606c89b904080c861868f037dfe7a25a8e498454c6267fed45'),'files and original ZIP verified')
    with tempfile.TemporaryDirectory() as tmp:
        dirs=[]
        for i,(name,(commit,folder,expected)) in enumerate(STUDIES.items()):
            get = local(Path(args[i])) if args else pinned(commit, folder)
            base = Path(tmp)/name
            (base/'results').mkdir(parents=True)
            count = verify(get,expected,['results/'+f for f in TABLES[name]],base)
            print(name,count,'files verified')
            dirs.append(base)
        output=subprocess.check_output([sys.executable,ROOT/'compare.py',*dirs])
        if json.loads(output)!=json.loads((ROOT/'summary.json').read_bytes()):
            raise ValueError('Different numerical results. Check Python version and compare the two summaries.')
        print('summary.json reproduced from the four tables')

if __name__=='__main__':
    main(sys.argv[1:])
