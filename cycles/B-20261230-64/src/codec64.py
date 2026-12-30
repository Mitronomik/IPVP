"""One fixed-size record per episode. Joins consume only two serialized records."""
import numpy as np


class Codec:
    def __init__(self,model,binding,operations):
        emb,self.join,self.head = model
        self.k = len(self.join)
        self.width = ((self.k**3-1).bit_length()+7)//8
        self.factor = self.k**np.arange(3)
        self.primitive = emb[np.where(binding,operations[:,None],3)]

    def pack(self,z):
        x = z @ self.factor
        return (x[:,None]>>(8*np.arange(self.width))).astype('u1')

    def unpack(self,blob):
        assert blob.dtype==np.uint8 and blob.shape[1]==self.width
        x = blob.astype(int)@(256**np.arange(self.width))
        assert np.all(x<self.k**3)
        return (x[:,None]//self.factor%self.k).astype('u1')

    def encode(self,events):
        z = self.primitive[events]
        while z.shape[1]>1:
            stop = z.shape[1]//2*2
            y = self.join[z[:,:stop:2],z[:,1:stop:2]]
            z = y if stop==z.shape[1] else np.concatenate((y,z[:,-1:]),axis=1)
        return self.pack(z[:,0])

    def stream(self,events):
        z = self.primitive[events[:,0]]
        for k in events[:,1:].T:
            z = self.join[z,self.primitive[k]]
        return self.pack(z)

    def merge(self,left,right):
        return self.pack(self.join[self.unpack(left),self.unpack(right)])

    def decode(self,blob):
        return self.head[self.unpack(blob)]


def combine(codec,parts):
    a,b,c,d = [v.copy() for v in parts]
    f = codec.merge
    l,r = f(a,b),f(c,d)
    return dict(main=f(l,r),left=f(f(l,c),d),right=f(a,f(b,r)),swapped=f(r,l),last=d)


def blocks(codec,events):
    return [codec.encode(x) for x in np.split(events,4,axis=1)]
