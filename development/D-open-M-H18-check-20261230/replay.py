"""Verify byte-identical independent pilot replicates."""
from hashlib import sha256
from pathlib import Path
import sys


def fingerprints(path):
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(path.iterdir())}


if __name__ == '__main__':
    a, b = map(Path, sys.argv[1:])
    if a.resolve() == b.resolve() or len(list(a.glob('model-*.json'))) != 6:
        raise ValueError('Two different result trees are required')
    left, right = fingerprints(a), fingerprints(b)
    if left != right:
        raise ValueError('Replicates differ')
    print(len(left), 'files, all byte-identical')
    for name, digest in left.items():
        print(digest, name)
