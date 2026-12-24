# IPVP Pilot-0 Gate S patch

This patch is additive. It does not overwrite the frozen K/D/C/P implementation.

Expected repository root:

```text
~/Projects/ipvp/
  pilot-0/
    code/pilot0_exact.py
    results/
```

Install from the patch directory with:

```bash
cp -R pilot-0/code/* ~/Projects/ipvp/pilot-0/code/
cp -R pilot-0/results/* ~/Projects/ipvp/pilot-0/results/
```

Run:

```bash
cd ~/Projects/ipvp/pilot-0/code
python3 -m unittest -v test_pilot0.py test_gate_s.py test_gate_s_s1.py
python3 run_gate_s.py
```

Expected:

- existing Gates K/D/C/P remain PASS;
- Gate S tests pass;
- `run_gate_s.py` reports `Gate S: RESOLVED`;
- result JSON is written to `../results/pilot0_gate_s_results.json`, not to `code/`.

Scientific status:

- v1.5 `P_H^model(C*,B)` is rejected as a general modelness carrier;
- the controlled predictive morph survives the exact toy and confirmatory S1;
- it is not yet a new IPVP coordinate;
- DIB remains blocked pending carrier canonicalization and further controls.
