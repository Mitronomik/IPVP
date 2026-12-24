# Gate MG1 — complete multigranular recurrence profile

MG1 follows F3 and does **not** select a preferred physical scale.

It enumerates all 15 set partitions of the four physical Boolean latches (Bell number `B4=15`), marks the one-block factorization `NA` because it has no internal cut, and evaluates the other 14 factorizations with the identical physical single-latch intervention budget.

Preregistered outcomes:

- 4-bit ring: `14 PASS / 0 FAIL`;
- hidden-sink hardware: `4 PASS / 10 FAIL`;
- hidden-sink by block count: fine `0/1`, three-block `0/6`, two-block `4/7`;
- 31 strict comparable refinement pairs and 24 Hasse-cover pairs;
- 10 hidden-sink FAIL→PASS cover flips;
- 0 PASS→FAIL flips under coarsening.

The last property follows from cut deletion: a coarser factorization tests only a subset of the physical cuts available at a finer factorization. Therefore the binary all-cut PASS verdict is upward-monotone under coarsening when shared physical channels are unchanged.

Expected status: `EXPOSED`.

The primary output is the full multigranular profile. No best scale, threshold, `ANY/ALL`, min/max, or new scalar is introduced.
