# Gate F3 — physical granularity stress-test

F3 is an additive Pilot-0 gate after A1.

It does **not** change the hardware or intervention family. It analyzes the same four physical Boolean latches at two preregistered granularities:

- fine: four separate latches;
- paired: `(x0,x1)` and `(x2,x3)`.

Two systems are used:

1. a 4-bit directed ring, expected to remain reciprocal at both granularities;
2. a reciprocal `x0 <-> x2` core with one-way sink latches `x1 <- x0` and `x3 <- x2`, expected to fail the fine all-cut profile but pass the paired cut.

Expected gate status: `EXPOSED`.

The exact shared paired-cut channels must be identical in fine and paired analyses. Therefore any verdict flip is due to loss of internal physical cuts under grouping, not a changed intervention budget.

No new scalar and no granularity-selection rule are introduced.
