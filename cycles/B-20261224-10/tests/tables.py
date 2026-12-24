"""Recalculate the study summaries, including the display-only export correction, in a work copy."""
from pathlib import Path
import subprocess,sys,hashlib
def index():
    return {f:hashlib.sha256(f.read_bytes()).hexdigest() for folder in ('results','update/results','audit') for f in Path(folder).iterdir() if f.suffix in ('.csv','.svg','.json')}
original=index()
for folder,cmd in [('.', ['src/score.py','pilot']),('.', ['src/score.py','main']),
                   ('.',['tests/exports.py']),('update',['recover.py']),('.', ['tests/tensors.py']),('.', ['src/figure.py'])]:
    subprocess.run([sys.executable,*cmd],cwd=folder,check=True,stdout=subprocess.DEVNULL)
assert index()==original
print(len(original),'derived files identical')
