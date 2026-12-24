from __future__ import annotations

import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from gate_x3_exact import run_gate_x3


def encode(obj):
    if isinstance(obj, Fraction):
        return {"numerator": obj.numerator, "denominator": obj.denominator, "fraction": str(obj)}
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(type(obj).__name__)


r = run_gate_x3()
print(f"Gate X3: {r.status}")
print(f"  predictive J: {r.checks['J_product_bits_display']:.15f} bits")
print(f"  eps=0 irreducible: {int(r.checks['disconnected_eps0_probe_irreducible'])}")
print(f"  eps=1/64 irreducible: {int(r.checks['weak_bridge_probe_irreducible_all_cuts'])}")
tv = r.checks["separating_cut_TV"]
print(f"  tape->LFSR separating-cut TV: {tv['tape_to_lfsr_TV_exact']}")
print(f"  LFSR->tape separating-cut TV: {tv['lfsr_to_tape_TV_exact']}")
print("  conclusion: binary capacity>0 all-cut subject gate is insufficient")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_x3_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(asdict(r), default=encode, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote: {out}")
