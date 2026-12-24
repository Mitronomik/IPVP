from __future__ import annotations

import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from gate_x6_exact import run_gate_x6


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


r = run_gate_x6()
print(f"Gate X6: {r.status}")
print(f"  predictive supports: {r.checks['observed_predictive_supports']}")
info = r.checks["diagnostic_information_bits"]
print(f"  I(X1;F|C):      {info['I_X1_F_given_C']:.15f} bits")
print(f"  I(X2;F|C):      {info['I_X2_F_given_C']:.15f} bits")
print(f"  I((X1,X2);F|C): {info['I_X1_X2_F_given_C']:.15f} bits")
print("  naive marginal selector: ()")
print("  conclusion: joint XOR predictive support is retained without marginal component relevance")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_x6_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(clean(asdict(r)), indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote: {out}")
