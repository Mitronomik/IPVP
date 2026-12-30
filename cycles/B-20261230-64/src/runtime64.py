"""Standard-library-only deployment of the learned four-code models."""
from pathlib import Path


def fields(n,width,count):
    return tuple((n>>(width*i))&((1<<width)-1) for i in range(count))


class Memory:
    def __init__(self,run=640):
        path = Path(__file__).resolve().parents[1]/'results'/f'rule_{run}.hex'
        data = bytes.fromhex(path.read_text())
        if len(data)!=20:
            raise ValueError('Expected a 20-byte policy')
        self.route = int.from_bytes(data[:14],'little')
        self.input = data[14]
        self.table = int.from_bytes(data[15:19],'little')
        self.head = data[19]

    def event(self,event):
        if not 0<=event<36:
            raise ValueError('Event outside the trained alphabet')
        result = 0
        for slot in range(3):
            token = event%3 if self.route>>(3*event+slot)&1 else 3
            result |= (self.input>>(2*token)&3)<<(2*slot)
        return result

    def merge(self,left,right):
        if not (0<=left<64 and 0<=right<64):
            raise ValueError('Invalid record')
        result = 0
        for j,(a,b) in enumerate(zip(fields(left,2,3),fields(right,2,3))):
            result |= (self.table>>(2*(4*a+b))&3)<<(2*j)
        return result

    def encode(self,events):
        it = iter(events)
        try:
            record = self.event(next(it))
        except StopIteration:
            raise ValueError('Empty block') from None
        for event in it:
            record = self.merge(record,self.event(event))
        return record

    def query(self,record,slot,start):
        if not (0<=record<64 and 0<=slot<3 and start in (0,1)):
            raise ValueError('Invalid record or query')
        code = record>>(2*slot)&3
        return self.head>>(2*code+start)&1
