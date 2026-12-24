"""Check the frozen dataset plus append-only local imports. Run from any directory."""
from pathlib import Path
import hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
def verify(manifest):
 count=0
 seen=set()
 for line in manifest.read_text('utf-8').splitlines():
    sha,rel=line.split('  ',1)
    p=manifest.parent/rel
    if p.resolve()!=p or not p.is_relative_to(manifest.parent) or p in seen or not p.is_file():raise ValueError('Bad path '+rel)
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError('Changed '+rel)
    count+=1;seen.add(p)
 if not count:raise ValueError('Empty manifest')
 return count
if __name__=='__main__':
 for path in [ROOT/'SHA256SUMS',*sorted(ROOT.glob('imports/*/*/SHA256SUMS'))]:
    print(path.relative_to(ROOT),verify(path),'files OK')
