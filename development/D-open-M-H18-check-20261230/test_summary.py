"""No model runs. Fixtures only contain the fields consumed by summarize."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from summarize import GRID, SERIES, growth, line, summarize


def rows(k):
    for i, path, mode in sorted(GRID):
        full = mode == "full"
        cost = {"S": 2, "L": 5, "X": 8}.get(path, 40) + k
        yield dict(
            i=i,
            path=path,
            mode=mode,
            J=cost - full,
            same_cost_window=dict(J=cost + 1, switched=2),
            cycle=full and i < 8,
            extra96=0.25,
            extra64=0.125,
            paid_fork=dict(purchase_gain=4, record_gain=-2, journal_gain=1)
            if i == 0
            else None,
            revision_fork=dict(gain=2 if i == 0 else -1) if i < 2 else None,
        )


class SummaryTests(unittest.TestCase):
    def test_base_only_and_paired_intervals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def save(name, **obj):
                path = root / "batch" / name
                path.mkdir(parents=True)
                (path / "metrics.json").write_text(json.dumps(obj))

            save("other", model="variant", seed=2910101)
            for seeds in SERIES:
                for k, seed in enumerate(seeds):
                    save(str(seed), seed=seed, model="base", rows=list(rows(k)))
            report = summarize(root)
            self.assertEqual(len(report["series"]), 3)
            for entry in report["series"]:
                self.assertEqual(entry["J"]["full"]["estimate"], 8.5)
                for stats in entry["vs_full"].values():
                    self.assertEqual(stats["gain"]["ci95"], [1, 1])
                    self.assertAlmostEqual(stats["relative_gain"]["estimate"], 1 / 9.5)
                self.assertAlmostEqual(
                    entry["A"]["J_full_over_search"]["estimate"], 43.5 / 44.5
                )
                self.assertEqual(entry["N"]["extra96"]["full"]["estimate"], 0.25)
                self.assertEqual(entry["R"]["extra64"]["full"]["estimate"], 0.125)
                self.assertEqual(
                    entry["S"]["cycle"]["full_minus_search"]["ci95"], [0.5, 0.5]
                )
                self.assertEqual(entry["same_cost_window"]["gain"]["estimate"], 2)
                fork = entry["S"]["fork"]
                self.assertEqual(fork["paid_fork_lines"], 10)
                self.assertEqual((fork["paid_fork"], fork["revision_fork"]), (10, 20))
                self.assertEqual(fork["purchase_gain"]["estimate"], 4 / 16)
                self.assertEqual(fork["record_gain"]["estimate"], -2 / 16)
                self.assertEqual(fork["gain"]["ci95"], [1 / 16, 1 / 16])
                self.assertEqual(
                    (fork["gain"]["helpful"], fork["gain"]["harmful"]), (10, 10)
                )
            save("duplicate", seed=2910101, model="base", rows=[])
            with self.assertRaisesRegex(ValueError, "duplicate base seed"):
                summarize(root)

    def test_matched_transfer_requires_common_parent_and_price(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seeds in SERIES:
                for seed in seeds:
                    for m, cost in (
                        ("accept", 1.0),
                        ("reset", 2.0),
                        ("reject", 3.0),
                        ("fixed", 0.5),
                    ):
                        f = root / f"{seed}-{m}" / "metrics.json"
                        f.parent.mkdir()
                        data = dict(
                            model=m,
                            seed=seed,
                            schema="Open-M1",
                            episodes=64,
                            base_id=str(seed),
                            trial={"fixed": 1},
                            limit_macs=120,
                            charged_macs=100,
                            rows=[
                                dict(i=i, path=p, mode=mode, J=cost)
                                for i, p, mode in GRID
                                if mode == "full"
                            ],
                        )
                        f.write_text(json.dumps(data))
            for report in growth(tmp)["series"]:
                self.assertEqual(report["vs_accept"]["reset"]["ci95"], [1.0, 1.0])
                self.assertEqual(report["vs_accept"]["fixed"]["gain"], -0.5)
            data["base_id"] = "other"
            f.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "parents"):
                growth(tmp)
            f.unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                growth(tmp)

    def test_mixed_training_budgets(self):
        with TemporaryDirectory() as tmp:
            for i in (0, 1):
                path = Path(tmp) / str(i)
                path.mkdir()
                data = dict(
                    model="base", seed=2910101 + i, episodes=64 + i, rows=list(rows(i))
                )
                (path / "metrics.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Mixed"):
                summarize(tmp)

    def test_reject_incomplete_or_unpaired_data(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(
            ValueError, "Missing base"
        ):
            summarize(tmp)
        data = list(rows(0))
        for bad in (data[:-1], data + data[:1], [{**data[0], "i": 16}] + data[1:]):
            with self.assertRaises(ValueError):
                line(bad)


if __name__ == "__main__":
    unittest.main()
