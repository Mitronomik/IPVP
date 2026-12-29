"""Exploratory growth funnel. Not used for registered tests."""

from collections import Counter
import json
from pathlib import Path
import life02 as L

groups = {k: Counter() for k in L.VARIANTS}
for seed, line in L.RUNS:
    doc, _, _ = L.read(Path("raw") / f"{seed}-{line:02}.npz")
    for mode, c in groups.items():
        for ev in doc["events"]:
            d = ev["events"][mode]
            if d["parent_n"] == 12:
                c["full"] += 1
            elif not d["gate"]:
                c["closed"] += 1
            elif d["operation"] != "grow":
                c["other"] += 1
            elif d["fresh"] is None:
                c["screen_fail"] += 1
            elif d["fresh"][1] >= d["fresh"][0]:
                c["fresh_fail"] += 1
            elif not d["accepted"]:
                c["archive_fail"] += 1
            else:
                c["accepted"] += 1
for c in groups.values():
    assert sum(c.values()) == 4800
print(json.dumps(groups, indent=2, sort_keys=True))
