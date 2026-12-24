"""Recompute both frozen analyses in isolated imports and compare files byte for byte."""
import subprocess,sys,tempfile
from pathlib import Path
for work,src,mod in [('.', 'src','score'), ('link','.','assess')]:
    with tempfile.TemporaryDirectory() as name:
        fn=f"import sys;sys.path.insert(0,'{src}');from pathlib import Path;from {mod} import compute;compute(dest=Path(sys.argv[1]))"
        subprocess.run([sys.executable,'-c',fn,name],cwd=work,check=True)
        for file in sorted(Path(name).iterdir()):
            frozen=Path(work)/'results'/file.name
            assert frozen.read_bytes()==file.read_bytes(),frozen
            print(frozen,'identical')
