# Pilot-0 Gate I1 — integrated finite Sandbox controller

I1 is the first common-Sandbox positive/negative controller pair after the exact red-team layer K/D/C/P/S/R/F/X1-X6.

It adds no new scalar and does not modify v1.5 or Sandbox-M0.

## Pair

Both controllers use a three-bit parity code for the previous accessible observation and the same native policy.

- `passive`: fresh random parity recoding each step;
- `recurrent`: deterministic strongly-connected GF(2) recurrence preserving the same time-slice code distribution.

## Primary preregistered claims

- exact identical one-time state distributions through t=32;
- exact identical q_eval, D_K and native viability;
- exact identical controlled predictive joint at H=1,2,4;
- unique minimal predictive support `(0,1,2)` at all three horizons;
- passive binary recurrence probes = 0 across all cuts;
- recurrent binary recurrence probes = 1 bit both directions across all cuts.

## Important modelling note

On operational `dagger`, internal hardware is explicitly quenched/reset to `000`. This is a frozen Pilot-I1 completion of post-death physics, not a solution of the causal-death appendage problem.

## Local confirmatory run

First commit/tag the amendment and code **before executing**. Then run the full regression plus `test_gate_i1.py`, followed by `run_gate_i1.py`.
