from risk import *
def check_lock():
    for line in Path('LOCK.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
if __name__=='__main__':
    check_lock()
    for b in BLOCK:
        u=read(f'lock{b}')
        idx,a=tapes(b,read(f'bank{b}')['gaps'],u['who'])
        print(b,len(idx),a.shape,flush=True)
