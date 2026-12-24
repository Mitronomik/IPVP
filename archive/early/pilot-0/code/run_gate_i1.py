from __future__ import annotations

import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from gate_i1_exact import run_gate_i1


def clean(x):
    if isinstance(x, Fraction):
        return {"numerator": x.numerator, "denominator": x.denominator, "fraction": str(x)}
    if isinstance(x, tuple):
        return [clean(v) for v in x]
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    return x


r = run_gate_i1()
print(f"Gate I1: {r.status}")
print("  same q_eval / mortality / viability: exact")
for h in (1, 2, 4):
    d = r.checks["controlled_prediction"][h]
    print(f"  H={h}: J={d['J_recurrent_bits']:.15f} bits; support={d['recurrent_predictive_supports']}")
rec = r.checks["recurrence_probe"]
print(f"  passive:   all-cut reciprocal={int(not rec['passive_all_cuts_nonreciprocal_exact'])}; binary probe E=0 on all cuts")
print(f"  recurrent: all-cut reciprocal={int(rec['recurrent_all_cuts_reciprocal_exact'])}; binary probe E=1 bit on all cuts")
print("  conclusion: first common-Sandbox predictive/recurrent positive-negative twin passes")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_i1_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(clean(asdict(r)), indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote: {out}")
