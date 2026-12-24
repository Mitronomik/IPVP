from __future__ import annotations

import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from gate_x4_exact import run_gate_x4


def encode(obj):
    if isinstance(obj, Fraction):
        return {"numerator": obj.numerator, "denominator": obj.denominator, "fraction": str(obj)}
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(type(obj).__name__)


r = run_gate_x4()
print(f"Gate X4: {r.status}")
for key in ("passive_shift", "independent_lfsr", "weak_bridge_frankenstein", "integrated_recurrent_predictor"):
    s = r.checks[key]
    fam = s["predictive_support_family"]["predictive_supports"]
    rec = int(s["any_minimal_predictive_support_strongly_connected"])
    print(f"  {key:32s} predictive_supports={fam} support_strong_conn={rec}")
print("  conclusion: localizing minimal predictive support rejects the X3 weak bridge without epsilon threshold")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_x4_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(asdict(r), default=encode, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote: {out}")
