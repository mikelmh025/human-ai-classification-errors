import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis import analyze, difficulty, matrices, team
from dataset import ROOT, VARIANTS, labels, predictions, split

FIXTURES = ROOT / "tests/fixtures"


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clean, human, aggregate = labels()
        _, idx = split()
        cls.y, cls.h, cls.agg = clean[idx], human[:, idx], aggregate[idx]
        cls.names, cls.model, cls.conf = predictions()

    def test_alignment(self):
        train, test = split()
        self.assertEqual(len(train), 40000)
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(50000))
        with (ROOT / "data/manifest.csv").open() as stream:
            manifest = list(csv.DictReader(stream))
        self.assertEqual(len(manifest), 65)
        for variant in VARIANTS:
            names, pred, _ = predictions(variant)
            rows = [r for r in manifest if r["variant"] == variant]
            self.assertEqual(names, [r["method"] for r in rows])
            np.testing.assert_array_equal(
                (pred == self.y).sum(1), [int(r["correct"]) for r in rows]
            )

    def test_archive_matrices(self):
        tables = matrices(self.names, self.model, self.h, self.y, archived=True)
        for key, actual in tables.items():
            expected = np.loadtxt(FIXTURES / f"{key}.csv", delimiter=",")
            np.testing.assert_array_equal(actual, expected)

    def test_archive_trends(self):
        rows = difficulty(
            self.names, self.model == self.y, self.conf, self.h == self.y, True
        )
        with (FIXTURES / "trends.csv").open() as f:
            expected = sorted(
                list(csv.reader(f))[1:], key=lambda r: (r[0], r[1], int(r[2]))
            )
        actual = sorted(rows)
        self.assertEqual(len(actual), len(expected))
        for row, ref in zip(actual, expected):
            self.assertEqual(row[:2], ref[:2])
            np.testing.assert_allclose(
                row[2:], np.asarray(ref[2:], float), rtol=0, atol=1e-12
            )

    def test_full_pairs(self):
        table = matrices(self.names, self.model, self.h, self.y)["hu_ml"]
        self.assertEqual(int(table.sum()), 14360)
        self.assertEqual(int(table.trace()), 5020)

    def test_teaming(self):
        i = self.names.index("CE")
        base = self.model[i] == self.y
        self.assertEqual(base.sum(), 8496)
        for partner, oracle in [
            (self.h[0], 95.82),
            (self.agg, 97.13),
            (self.model[self.names.index("Co-teaching")], 93.79),
        ]:
            result = team(base, partner == self.y, self.conf[i], 0.6)
            self.assertEqual(result[0], oracle)
            self.assertAlmostEqual(result[1], (8496 + result[3] - result[4]) / 100)

    def test_threshold_inclusive(self):
        a = np.array([False, True, True])
        self.assertEqual(
            team(a, ~a, np.array([0.6, 0.59, 0.61]), 0.6), [100.0, 66.666667, 2, 1, 1]
        )

    def test_reject_unverified_cache(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.pt"
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                labels(path)

    def test_release_tables(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            analyze(out)
            for ref in (ROOT / "results").glob("*.csv"):
                if ref.name == "difficulty.csv":
                    with ref.open() as a, (out / ref.name).open() as b:
                        expected, actual = list(csv.reader(a)), list(csv.reader(b))
                    self.assertEqual(len(expected), len(actual))
                    for left, right in zip(expected[1:], actual[1:]):
                        self.assertEqual(left[:4], right[:4])
                        np.testing.assert_allclose(
                            np.array(left[4:], float), np.array(right[4:], float)
                        )
                else:
                    self.assertEqual(ref.read_bytes(), (out / ref.name).read_bytes())
