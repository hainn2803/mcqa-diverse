import csv
import tempfile
import unittest
from itertools import product
from pathlib import Path
from statistics import pstdev

import read_mcqa_3objects_replay as report


class ReplayReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "dim32/SDAS/seed0/per_config.csv"
        self.path.parent.mkdir(parents=True)
        self.rows = []
        for cfg, mode, (src, dst), metric in product(
                report.CONFIGS, report.MODES, report.PATHS, ("B-Replay", "E-Replay")):
            inv = mode == "invariance"
            n = 400 if inv else {"O1": 200, "O2": 100, "O3": 10}.get(src, 350)
            correct = n if src == "O3" and cfg == report.CONFIGS[0] else 0
            self.rows.append(dict(dim=32, seed=0, method="SDAS", config=cfg, regime=mode,
                                  intervention=src, mediator=dst, metric=metric, n_total=400,
                                  n_eligible=n, correct=correct, accuracy_pct=100 * correct / n,
                                  denominator="all" if inv else "successful_change"))

    def run_report(self):
        with self.path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(reversed(self.rows))
        summary, details = report.summarize(self.root, 32, ["SDAS"], 0)
        self.assertEqual(len(summary), 36)
        self.assertEqual(len(details), 36 * 27)
        return summary[0], details[0]

    def test_equal_object_weights_then_equal_config_weights(self):
        row, detail = self.run_report()
        self.assertEqual(detail["intervention"], "O")
        self.assertAlmostEqual(detail["accuracy_pct"], 100 / 3)
        self.assertEqual(row["SDAS_n_eligible"], 310 * 27)
        self.assertAlmostEqual(row["SDAS_mean_pct"], 100 / 81)
        self.assertAlmostEqual(row["SDAS_sd_pp"], pstdev([100 / 3] + [0] * 26))

    def test_empty_anchor_does_not_count_as_zero_or_get_ignored(self):
        for r in self.rows:
            if r["regime"] == "controlled" and r["config"] == report.CONFIGS[0] and r["intervention"] == "O1":
                r.update(n_eligible=0, accuracy_pct="")
        row, detail = self.run_report()
        self.assertIsNone(detail["accuracy_pct"])
        self.assertEqual(row["SDAS_n_configs"], 26)
        self.assertIsNone(row["SDAS_mean_pct"])
        self.assertIsNone(row["SDAS_sd_pp"])

    def test_reject_invalid_inputs(self):
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_report()
        self.rows.pop()
        self.rows[0]["n_eligible"] -= 1
        with self.assertRaisesRegex(ValueError, "inconsistent support"):
            self.run_report()
        self.rows.pop(0)
        with self.assertRaisesRegex(ValueError, "missing rows"):
            self.run_report()

    def test_different_bank_sizes_between_methods(self):
        self.run_report()
        other = self.root / "dim32/GDAS-R/seed0/per_config.csv"
        other.parent.mkdir(parents=True)
        with other.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            for r in self.rows:
                writer.writerow(dict(r, method="GDAS-R", n_total=401 if r["regime"] == "controlled" else 400))
        with self.assertRaisesRegex(ValueError, "different test bank sizes"):
            report.summarize(self.root, 32, ["SDAS", "GDAS-R"], 0)
