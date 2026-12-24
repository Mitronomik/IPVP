from pathlib import Path
from pilot1_b1 import write_results, compact_summary

out = Path(__file__).resolve().parents[1] / "results" / "pilot1_b1_results.json"
r = write_results(out)
print(compact_summary(r))
print(f"Wrote: {out}")
