# Pilot-0 Gate A1 — Intervention Anchor

Additive confirmatory gate after `pilot0-f2-v1`.

F2 showed that the I1 recurrence verdict changes under an invertible internal coordinate transformation if each new coordinate is silently treated as a new physical component.

A1 freezes the physical micro-interventions instead:

- physical components: the original three binary latches `z0,z1,z2`;
- physical probes: one-latch hard overwrites `do(zi=b)`;
- the same interventions are transported exactly into the `q=Tz` chart;
- naive coordinate-wise `do(qi=b)` is evaluated as a *different* intervention family.

Preregistered result:

`PASS_CONDITIONAL_ON_PHYSICAL_INTERVENTION_ANCHOR`

Expected exact facts:

- all transported physical interventions are conjugate under `T`;
- full post-intervention closed-loop rows are invariant under relabeling;
- the 6 transported physical maps and the 6 coordinate-q hard-do maps have overlap `0`.

This is **not** a solution to the Anchor Problem. It localizes the F2 ambiguity to physical factorization + intervention semantics.
