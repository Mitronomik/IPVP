"""Small standard-library runtime. It retains only a one- or two-byte record per history."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-64'/'src'))
from runtime64 import Memory,fields


class Revised:
    def __init__(self,run=650,law='first'):
        self.old = Memory(640)
        if run not in range(650,655) or law not in ('first','last','same','invert','noise'):
            raise ValueError('Unknown model')
        p = ROOT/'results'/f'rule_{run}_{law}.hex'
        self.data = bytes.fromhex(p.read_text())
        self.route = self.data[0]
        self.width = 1+int(self.route==2)
        if self.route==2:
            self.k = self.data[1]
            self.emb = self.data[2:6]
            self.table = self.data[6:6+self.k**2]
            self.head = self.data[6+self.k**2:]
        elif self.route==1:
            self.read = int.from_bytes(self.data[1:],'little')

    def check(self,blob):
        if len(blob)!=self.width or blob[0]>=64 or (self.width==2 and blob[1]>=self.k**3):
            raise ValueError('This policy requires a complete compatible record')

    def event(self,e):
        b = self.old.event(e)
        if self.route!=2:
            return bytes([b])
        x = 0
        for j in range(3):
            token = e%3 if (self.old.route>>(3*e+j))&1 else 3
            x += self.emb[token]*self.k**j
        return bytes([b,x])

    def merge(self,left,right):
        self.check(left)
        self.check(right)
        b = self.old.merge(left[0],right[0])
        if self.route!=2:
            return bytes([b])
        x = 0
        for j in range(3):
            a,c = left[1]//self.k**j%self.k,right[1]//self.k**j%self.k
            x += self.table[a*self.k+c]*self.k**j
        return bytes([b,x])

    def encode(self,events):
        it = iter(events)
        try:
            state = self.event(next(it))
        except StopIteration:
            raise ValueError('Empty block') from None
        for e in it:
            state = self.merge(state,self.event(e))
        return state

    def query(self,record,slot,start,original=False):
        if original:
            return self.old.query(record[0],slot,start)
        self.check(record)
        if not (0<=slot<3 and start in (0,1)):
            raise ValueError('Invalid question')
        if self.route==0:
            return self.old.query(record[0],slot,start)
        if self.route==1:
            return self.read>>(6*record[0]+2*slot+start)&1
        return self.head[2*(record[1]//self.k**slot%self.k)+start]
