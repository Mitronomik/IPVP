from report import report
from split import *
if __name__=='__main__':
    for group in ('pilot','main'):
        report(group,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/split',ALL,lambda i:read(path2(i)),
               [('frozen','frozen_reversed'),('learned','reversed'),('split','split_reversed')])
