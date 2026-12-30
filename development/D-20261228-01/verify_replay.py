"""Reproduce the exact JSON values in both committed pilot series."""
import json
from pathlib import Path
from d0 import run
from diagnostic import run as drun
ROOT=Path(__file__).resolve().parent
checked=0
for f in sorted((ROOT/"results").glob("*_*.json")):
    x=json.loads(f.read_text())
    assert x==run(x["seed"],x["mode"]),f
    checked+=1
for f in sorted((ROOT/"diagnostic_results").glob("*_*_*.json")):
    x=json.loads(f.read_text())
    assert x==drun(x["seed"],x["mode"],x["condition"]),f
    checked+=1
assert checked==35
print("Exact JSON value replay",checked,"/35")
