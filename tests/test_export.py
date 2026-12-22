import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dataset import VARIANTS, labels, predictions, split
from export_votes import build


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires pyarrow")
class PairedVotes(unittest.TestCase):
    def test_export(self):
        import pyarrow.parquet as pq

        with TemporaryDirectory() as folder:
            out = Path(folder)
            web = out / "web"
            build(out, web)
            rows = pq.read_table(out / "data/test-00000-of-00001.parquet")
            self.assertEqual(rows.num_rows, 10000)
            index = split()[1]
            np.testing.assert_array_equal(rows["cifar10_train_index"], index)
            truth, h, agg = labels()
            for col, source in zip(
                ["reference_label", "human_1", "human_2", "human_3", "human_aggregate"],
                [truth, *h, agg],
            ):
                np.testing.assert_array_equal(rows[col], source[index])
            self.assertEqual(
                json.loads(rows.schema.metadata[b"method_order"]), predictions()[0]
            )
            for variant in VARIANTS:
                self.assertTrue((web / f"{variant}.js").is_file())
            self.assertEqual(rows.num_columns, 16)
