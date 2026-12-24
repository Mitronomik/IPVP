from audit import *
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('probe')
total=[]
for f in sorted(root.glob('probe_*')):
 with np.load(f/'active.npz') as z:p={k:z[k].astype(float) for k in z.files}
 assert np.load(f/'experience.npy',allow_pickle=False).shape==(2400,256)
 for item in read(f/'eval.csv'):
  price=float(item['cost']);cnt=np.zeros(4)
  for s in [0,1]:
   for yy in inputs(4):
    prob=np.where(yy==s,.8,.2).prod()/2
    h=rec(p,np.stack([np.full_like(yy,2*s-1),2*yy-1],axis=1)[:,None,:])
    a=int(np.argmax(sig(np.tanh(h@p['F']+p['f'])@p['R']+p['t'])-[price,price,0]))
    cnt[2 if a==2 else int(a==s)]+=prob
    for m in [0,1]:
     for y in [0,1]:
      w=prob/2*((1-y) if a==2 else (.8 if y==(a if m else s) else .2))
      v=rec(p,np.array([[[0,0] if a==2 else [2*a-1,2*y-1]]]),h)
      regular=np.argmax(get(p,v))==1
      for goal in [0,1]:
       success=(.8 if m or goal==s else .2) if regular else .65
       cnt[3]+=w/2*(success-price*(a!=2))
  assert np.max(abs(cnt-[float(item[k]) for k in ['switch','repeat','skip','utility']]))<1e-10
  print(f.name,price,cnt)
  if price==.02:total.append(cnt)
assert len(total)==5
print('mean',np.mean(total,axis=0))
print('95% descriptive half width',np.std(total,axis=0,ddof=1)*2.7764451051977987/5**.5)
