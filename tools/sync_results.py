"""Append one reviewed set of final research files from a local project to a separate IPVP clone."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fail(reason):raise ValueError(reason)
def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def read_set(source,manifest):
    # The file list is an explicit input. No directory scan or automatic publication.
    files={}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        sha,sep,rel=line.partition('  ')
        q=Path(rel)
        if not sep or not re.fullmatch('[a-f0-9]{64}',sha) or not rel or '\\' in rel or q.as_posix()!=rel or q.is_absolute() or any(v.startswith('.') or v in ('__pycache__','node_modules','venv') for v in q.parts) or any(ord(c)<32 for c in rel):
            fail('Invalid manifest entry or hidden file')
        if re.search(r'(?i)(?:token|password|credential|private.key|secret|id_rsa|cookies|\.pem$|\.key$|\.lock$|\.tmp$|\.part$)',rel):
            fail('Sensitive or unfinished path '+rel)
        path=source/q
        if path.resolve()!=path or not path.is_file() or path.stat().st_size>=100*1024*1024:fail('Blocked symlink, missing or oversized file '+rel)
        if digest(path)!=sha:fail('Source changed '+rel)
        if rel in files:fail('Duplicate '+rel)
        files[rel]=sha
    if not files:fail('Empty manifest')
    return files

def copy_verified(source,dest,files):
    if dest.exists() or dest.is_symlink():fail('Refusing to overwrite an existing snapshot')
    dest.mkdir(parents=True,exist_ok=False)
    for rel,sha in files.items():
        p=dest/'data'/rel;p.parent.mkdir(parents=True,exist_ok=True)
        with (source/rel).open('rb') as a,p.open('xb') as b:shutil.copyfileobj(a,b)
        if digest(p)!=sha:fail('Source changed while copying '+rel)
    (dest/'SHA256SUMS').write_text(''.join(f'{files[f]}  data/{f}\n' for f in sorted(files)),encoding='utf-8')

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',required=True,type=Path)
    a.add_argument('--manifest',required=True,type=Path,help='Reviewed SHA-256 manifest, two spaces before each relative path')
    a.add_argument('--label',required=True)
    a.add_argument('--push-reviewed',action='store_true',help='Append to a separate clean main checkout of the public Mitronomik/IPVP repository')
    opt=a.parse_args()
    src=opt.source.resolve()
    if not src.is_dir() or ROOT.is_relative_to(src) or src.is_relative_to(ROOT):fail('Use disjoint project and publishing directories')
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,80}',opt.label):fail('Invalid snapshot label')
    files=read_set(src,opt.manifest)
    coded=json.dumps(files,sort_keys=True,ensure_ascii=False).encode()
    name='imports/'+opt.label+'/'+hashlib.sha256(coded).hexdigest()[:20]
    dest=ROOT/name
    print(name,len(files),'verified source files')
    if not opt.push_reviewed:
        print('Preview only. No project, repository or server changes.');return
    targets={'https://github.com/Mitronomik/IPVP','https://github.com/Mitronomik/IPVP.git','git@github.com:Mitronomik/IPVP.git','ssh://git@github.com/Mitronomik/IPVP.git'}
    for flag in [[],['--push']]:
        if git('remote','get-url',*flag,'--all','origin') not in targets:fail('Unexpected remote URL')
    if git('branch','--show-current')!='main' or git('status','--porcelain'):fail('Use a clean dedicated main checkout')
    git('fetch','origin','main')
    if git('rev-list','origin/main..HEAD'):fail('Local commits waiting for review. Resolve before syncing.')
    git('merge','--ff-only','origin/main')
    if dest.resolve()!=dest:fail('Destination contains symlink')
    if dest.exists():
        if not (dest/'SHA256SUMS').is_file():fail('Partial snapshot')
        for rel,sha in files.items():
            f=dest/'data'/rel
            if f.resolve()!=f or digest(f)!=sha:fail('Existing snapshot differs')
        print('Identical snapshot already present');return
    copy_verified(src,dest,files)
    git('add','--force','--',name)
    staged=set(git('-c','core.quotePath=false','diff','--cached','--name-only','-z').strip(chr(0)).split(chr(0)))
    expected={name+'/data/'+f for f in files}|{name+'/SHA256SUMS'}
    if staged!=expected:fail('Unexpected staging area. Review before publishing.')
    # Refuse filters that alter the bytes during git add.
    for rel in expected:
        p=ROOT/rel
        if git('rev-parse',':'+rel)!=git('hash-object','--no-filters',str(p)):fail('Staged content differs '+rel)
    git('commit','-m','Append verified research snapshot '+name,'--',name)
    expected_head=git('rev-parse','HEAD')
    git('push','origin','HEAD:refs/heads/main')
    sha=git('ls-remote','origin','refs/heads/main').split()[0]
    if sha!=expected_head:fail('Remote advanced. Reconcile before retrying.')
    print('Verified origin/main',sha)
if __name__=='__main__':main()
