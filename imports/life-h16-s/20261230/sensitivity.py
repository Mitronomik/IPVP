"""Exploratory robustness to deleting one whole line. No change to the protocol."""
import csv
import json
import sys
import numpy as np


def derive(path):
    with open(path,newline='') as stream:
        cases = list(csv.DictReader(stream))
    report = {}
    for key in ('parent','hidden','stop'):
        by_line = {}
        for case in cases:
            by_line.setdefault((case['source'],case['line']),[]).append(float(case[key+'_minus_full']))
        assert len(by_line)==256 and all(len(x)==8 for x in by_line.values())
        values = np.asarray(list(by_line.values())).mean(1)
        leave_one_out = (values.sum()-values)/255
        report[key] = dict(positive_lines=int((values>0).sum()),negative_lines=int((values<0).sum()),
                           min_mean=leave_one_out.min(),max_mean=leave_one_out.max())
    return report


if __name__=='__main__':
    print(json.dumps(derive(sys.argv[1]),indent=2,allow_nan=False))
