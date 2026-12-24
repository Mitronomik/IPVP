from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from gate_x1_exact import run_gate_x1


def encode(x):
    if isinstance(x, Fraction):
        return {"numerator": x.numerator, "denominator": x.denominator}
    if isinstance(x, tuple):
        return [encode(v) for v in x]
    if isinstance(x, list):
        return [encode(v) for v in x]
    if isinstance(x, dict):
        return {str(k): encode(v) for k, v in x.items()}
    return x


if __name__ == "__main__":
    r = run_gate_x1()
    c = r.checks
    print("Gate X1:", r.status)
    print(f"  Frankenstein J_product: {c['J_product_bits']:.15f} bits")
    print(f"  predictive tape J:       {c['J_history_bits']:.15f} bits")
    print(f"  independent LFSR J:      {c['J_lfsr_external_bits']:.15f} bits")
    print(f"  cut tape|LFSR E:         {float(c['cut_profile']['disconnect_E_probe_bits_exact']):.0f} bit")
    print(f"  cut L1|rest E:           {float(c['cut_profile']['lfsr_loop_E_probe_bits_exact']):.0f} bit")
    print("  conclusion: naive J>0 AND some E>0 is insufficient")

    out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_x1_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(encode({"status": r.status, "checks": c}), indent=2, ensure_ascii=False) + "\n")
    print("Wrote:", out)
