from pathlib import Path
from pilot1_b3 import write_results, compact_summary

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results" / "pilot1_b3_results.json"
    r = write_results(out)
    print(compact_summary(r))
    print(f"Wrote: {out}")
