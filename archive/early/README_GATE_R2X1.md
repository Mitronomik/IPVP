# Pilot-0 Gate R2X1 patch

Additive preregistered exact red-team controls for `identity / reset / passive history shift / autonomous LFSR`.

**Expected base tag:** `pilot0-rfh-v1`.

## Important order

1. Unzip into the repository.
2. Inspect `git status`.
3. Commit/tag the amendment + code **before running tests**.
4. Run the full existing suite plus `test_gate_r2x1.py`.
5. Run `python3 run_gate_r2x1.py` to write the post-run JSON.
6. Commit/tag the result separately.

No existing Pilot-0 source file is overwritten by this patch.
