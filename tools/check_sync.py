"""Offline checks for appending files. Never contacts GitHub."""
from sync_results import read_set,copy_verified,digest
from verify import verify
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as d:
    src=Path(d)/'data'; src.mkdir()
    example=src/'проверка опыта.csv';example.write_bytes(b'1,2\r\n')
    m=Path(d)/'manifest'
    m.write_text(digest(example)+'  '+example.name+'\n')
    ready=read_set(src,m)
    dst=Path(d)/'out'
    copy_verified(src,dst,ready)
    assert verify(dst/'SHA256SUMS')==1
    try:copy_verified(src,dst,ready)
    except ValueError:pass
    else:raise AssertionError('overwrite')
    for f in ('../escape','.env','key.pem','results.part','symlink','changed.csv'):
        if f=='symlink':(src/f).symlink_to(example)
        if f=='changed.csv':(src/f).write_text('changed')
        m.write_text(digest(example)+'  '+f+'\n')
        try:read_set(src,m)
        except ValueError:pass
        else:raise AssertionError(f)
print('Append, Unicode, byte identity, duplicate, traversal, secrets, unfinished data, links and changes checked')
