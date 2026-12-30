"""Descriptive exports on artificial examples."""
import csv
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

import export24 as export
import time24 as h
from test_time24 import artificial


class TestExport(unittest.TestCase):
    def test_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            d = artificial(n=128)
            for panel in h.PANELS:
                np.savez_compressed(src / (panel + ".npz"), **d)
                d["seeds"][:, 0] += 100
            with redirect_stdout(io.StringIO()):
                h.main(src, src / "out")
                export.main(src, src / "out", src / "tables")
            def table(name):
                with open(src / "tables" / (name + ".csv")) as f:
                    return list(csv.DictReader(f))
            self.assertEqual(len(table("tests")), 22)
            self.assertEqual(len(table("behavior")), 432)
            events = table("events")
            self.assertEqual(len(events), 512)
            self.assertTrue(all(int(e["swap_boundary_twice"]) == 18 for e in events))
            c = table("calibration")
            self.assertEqual(len(c), 480)
            self.assertTrue(all(float(e["observed"]) == 1 for e in c
                                if e["head"] == "change" and e["phase"] == "s"
                                and e["scenario"] == "physical"))
            for k in ("once", "twice"):
                row = next(e for e in table("delays") if e["event"] == "swap"
                           and e["clock"] == "available" and e["streak"] == k)
                self.assertEqual(float(row["restricted_delay"]), 2 if k == "once" else 5)


if __name__ == "__main__":
    unittest.main()
