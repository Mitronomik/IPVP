from paired import *
def check():
    x=np.arange(16,dtype='uint8')
    assert np.array_equal(relabel(relabel(x,1),1),x)
    assert np.array_equal(relabel(x,1)//8,x//8)
    assert np.array_equal(relabel(x,1)%2,x%2)
    for code in CODES:
        mapped=(code&9)|((code&2)<<1)|((code&4)>>1)
        assert mapped not in (10,12) and code%2==code//2%2 and mapped%2==mapped//4%2
        q=np.arange(8,dtype='uint8')
        assert np.array_equal(response(code,q),response(mapped,relabel(q,1)))
    e=testenv(923980);m=State(911);r=Router(912)
    for case in CASES:
        ab=testcase(m,r,e,0,case)
        ac=testcase(m,r,e,1,case)
        assert all(np.array_equal(ab[k],ac[k]) for k in ab)
        assert np.isin(ab['actions'],[0,1,4]).all()
        assert np.all(np.isin(ab['observed'][ab['observed']!=255]%8//2,[0,3]))
    print('Pair symmetry and all six tests passed. No hidden B or C is read.')
if __name__=='__main__':check()
