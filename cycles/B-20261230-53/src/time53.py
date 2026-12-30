"""One serial timing sample per mode, including verification against stored arrays."""
import csv
from time import perf_counter
from run53 import ROOT,COHORT,job

if __name__=='__main__':
    row = next(r for r in COHORT if r['group']=='main' and r['origin']=='16')
    with (ROOT/'audit/timing.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed','run','wall_seconds','blocks','bits_per_block'])
        for extra in ('','A','B'):
            start = perf_counter()
            report = job((row,'replay',extra))
            elapsed = perf_counter()-start
            writer.writerow([row['seed'],'53'+extra,round(elapsed,4),147456,32])
            print(report)
