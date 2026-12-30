"""Integrity check and isolated technical tests. No Open-M research runs."""
from hashlib import sha256
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import tempfile

CURRENT = 'D-open-memory-20261230'
PARENT = 'D-open-34-20261229'
PINS = {
    CURRENT: 'c4d4578ea14723cd0c5bd41ec131ebd9e6e085e87bf5a4898bc16f93306fe3f8',
    PARENT: 'b7bcdda87999970cb1e09db13d4cd9a8014842634b4ecb9c1b5266cf75e2767e',
}


def verify(directory):
    manifest = (directory / 'SHA256SUMS').read_bytes()
    if sha256(manifest).hexdigest() != PINS[directory.name]:
        raise ValueError('Different snapshot ' + directory.name)
    files = set()
    for line in manifest.decode().splitlines():
        expected, name = line.split('  ', 1)
        p = directory / name
        if p.resolve() != p or not p.is_relative_to(directory) or name in files:
            raise ValueError('Invalid entry')
        if sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError('Changed ' + name)
        files.add(name)
    print(directory.name, len(files), 'files OK, manifest SHA256', PINS[directory.name], flush=True)
    return files


def main(development):
    source = development.resolve()
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve() / 'development'
        root.mkdir()
        (root.parent / "tools").mkdir()
        shutil.copyfile(source.parent / "tools/verify.py", root.parent / "tools/verify.py")
        known = ['D-20261228-01', 'D-open-20261228', CURRENT]
        known += [f'D-open-{i:02d}-202612{28 if i < 19 else 29}' for i in range(3, 35)]
        for name in known:
            shutil.copytree(source / name, root / name, symlinks=True,
                            ignore=shutil.ignore_patterns('__pycache__', '.DS_Store', '*.pyc'))
        if any(f.is_symlink() for f in root.rglob('*')):
            raise ValueError('Unexpected symbolic link')
        verify(root / PARENT)
        folder = root / CURRENT
        tracked = verify(folder)
        other = [f for f in folder.rglob('*') if f.is_file()
                 and f.relative_to(folder).as_posix() not in tracked | {'SHA256SUMS'}]
        print('Additional files in Open-M:', len(other), flush=True)
        for key in ('model.json', 'metrics.json', 'decisions.jsonl.gz'):
            print(key, len(list(folder.rglob(key))), flush=True)
        if other:
            raise ValueError('Unexpected snapshot contents')
        env = dict(os.environ, KMP_USE_SHM='0', LC_ALL='C', VECLIB_MAXIMUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        print('Python', platform.python_version(), platform.system(), platform.machine(), flush=True)
        subprocess.run([sys.executable, '-EB', '-c',
                        'import numpy,torch;print("NumPy",numpy.__version__,"PyTorch",torch.__version__)'],
                       check=True, cwd=folder, env=env)
        subprocess.run([sys.executable, '-EB', '-m', 'unittest', 'discover', '-v'],
                       check=True, cwd=folder, env=env)
        verify(folder)
        print('Technical tests only. No scientific series started.', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('python3 -B check.py PATH_TO_DEVELOPMENT')
    main(Path(sys.argv[1]))
