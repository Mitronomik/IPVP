from __future__ import annotations

import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from gate_x5_exact import run_gate_x5


def encode(obj):
    if isinstance(obj, Fraction):
        return {"numerator": obj.numerator, "denominator": obj.denominator, "fraction": str(obj)}
    if isinstance(obj, tuple):
        return list(obj)
    # JSON cannot use tuple keys; stringify maps such as support_recurrence_map.
    if isinstance(obj, dict):
        return {str(k): v for k, v in obj.items()}
    raise TypeError(type(obj).__name__)


r = run_gate_x5()
print(f"Gate X5: {r.status}")
print(f"  predictive supports: {r.checks['observed_predictive_supports']}")
for key in (
    "two_passive_redundant_copies",
    "one_recurrent_one_passive_redundant_copy",
    "two_recurrent_redundant_copies",
):
    s = r.checks[key]
    print(
        f"  {key:42s} any={int(s['any_support_recurrent'])} "
        f"all={int(s['all_supports_recurrent'])} recurrent={s['n_recurrent_supports']}"
    )
print("  conclusion: non-unique predictive supports forbid post-hoc support selection; ANY/ALL are not justified subject rules")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_x5_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
# recursive conversion to avoid tuple dict keys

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

out.write_text(json.dumps(clean(asdict(r)), indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote: {out}")
