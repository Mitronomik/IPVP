"""Saved descriptive averages and timing diagnostics."""
import numpy as np,csv
rows=list(csv.DictReader(open('results/summary.csv')))
with open('results/combined.csv','x') as out:
    w=csv.writer(out)
    fields=['queries','cost','observed','useful_edits','harmful_edits']
    w.writerow(['world','method']+fields)
    for world in ['change','stable','return','early','middle','late']:
        for method in dict.fromkeys(r['method'] for r in rows):
            rr=[r for r in rows if r['method']==method and (r['world']==world or world=='change' and r['world'] in ('early','middle','late'))]
            v=[np.mean([float(r[k]) for r in rr]) for k in fields]
            w.writerow([world,method,*v])
            if world in ('change','stable','return') or method=='own':print(world,method,np.round(v,6))
with open('results/windows.csv','x') as out:
    w=csv.writer(out)
    w.writerow(['seed','world','method','from','through','audit_rate','paths_with_audit','paths_with_edit'])
    for s in [41,53,67]:
        u=np.load(f'raw/exam{s}.npz')
        for world in ['early','middle','late','stable','return']:
            for method in ['own','sham','periodic','reactive']:
                for lo,hi in [(1,8),(9,16),(17,24),(25,32),(33,40),(41,48),(9,24),(25,48),(21,28)]:
                    a=u[world+'_'+method][:,lo-1:hi]
                    vals=[s,world,method,lo,hi,(a[:,:,0]>0).mean(),a[:,:,0].any(1).sum(),a[:,:,1].any(1).sum()]
                    w.writerow(vals)
                    if method=='own' and ((world=='middle' and lo==21) or (world=='return' and hi-lo>8)):print(vals)
