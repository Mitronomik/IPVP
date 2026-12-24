# Pilot-0 Gates R/F + inert-history control

Additive patch. Apply only after the frozen K/D/C/P/S snapshots.

## Scientific workflow

1. Unzip/copy this patch into the repository.
2. **Before running tests**, commit `preregistration/Pilot-0 — Amendment RFH1.md` together with the new code.
3. Run tests and runner.
4. Commit generated result JSON separately.

This preserves a local before/after boundary for the confirmatory run.

## Commands after pre-run commit

```bash
cd ~/Projects/ipvp/pilot-0/code
python3 -m unittest -v test_pilot0.py test_gate_s.py test_gate_s_s1.py test_gate_rf_h.py
python3 run_gate_rf_h.py
```

Expected confirmatory conditions:

- Gate R: PASS; FF `E=0`, reciprocal `E=1` bit.
- Gate F: PASS if intervention-budget transfer and finite-channel numerics satisfy the amendment; capacity profile is reported, not thresholded.
- Inert-history control: PASS iff predictive `J>0` and reciprocal probe `E=0`.
