"""Small executable export. One shared 108-bit erase policy, no original event stream retained."""
from train63 import BIND,OP,policy,np
import struct


def export(run):
    return np.packbits(policy(run)['agent'].ravel()).tobytes()


def one_pass(rule,events):
    queues = [bytearray() for _ in range(3)]
    total,peak = 0,6
    for event in events:
        for j,q in enumerate(queues):
            bit = 3*int(event)+j
            if rule[bit//8] & (128>>(bit%8)):
                q.clear()
            if BIND[event,j]:
                q.append(int(OP[event]))
        n = 6+sum(map(len,queues))
        total += n
        peak = max(peak,n)
    return struct.pack('<3H',*map(len,queues))+b''.join(queues),total,peak
