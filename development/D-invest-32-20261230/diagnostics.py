"""Descriptive analysis on frozen outputs. No training or model evaluation."""
from analyze import get
from exam import *
def main():
    report=[];examples=[]
    for panel,(lens,n,k) in PANEL.items():
        rec=[]
        for block in BLOCKS:
            data=read(str(block))
            for L in lens:
                z=get(data,panel,L);act=z['act'][0];f=signal(z)
                j=z['first'][1].astype(int)-1
                for i in range(n):
                    rec.append((L,(4*j[i])//L,float(f[i,j[i]]),(f[i]>0).sum(),float(act[:,1,i].mean()),float((act[:,0,i]>act[:,1,i]).mean())))
                if block==1701 and L==8:
                    for t in range(L):
                        examples.append(dict(block=block,row=0,phase=t+1,history=z['h'][0],age=z['d'][0],query=z['q'][0],
                                     score=f[0,t],closed=z['src'][0,0,t],temporary=z['src'][1,0,t],
                                     open=int(f[0,t]>0)))
                    print('Example 1701 L8 row0. Full orders, closed then temporary',act[:,:,0])
        arr=np.array(rec)
        for L in lens:
            subset=arr[arr[:,0]==L]
            for variable,ix in [('quarter',1),('positive_strength',2),('openings',3)]:
                if variable=='positive_strength':
                    labels=np.digitize(subset[:,ix],[.1,.25,.5,1,2])
                else:labels=subset[:,ix].astype(int)
                for label in np.unique(labels):
                    group=subset[labels==label]
                    report.append(dict(panel=panel,length=L,variable=variable,index=label,n=len(group),
                                       redundant=group[:,4].mean(),pair=group[:,5].mean()))
        print(panel,'pairs',len(rec),'correct pair count over seeds',round(5*arr[:,5].sum()),'out of',5*len(rec))
    write('example',examples);write('conditional',report)
if __name__=='__main__':main()
