"""Split checks must reject incomplete or overlapping PubMedQA ID sets."""
from __future__ import annotations

import unittest

from scripts.utility_freeze_pubmedqa import partition


class PubMedQASplitTests(unittest.TestCase):
    def setUp(self):
        self.ids = [str(i) for i in range(1000)]
        self.test_ids = self.ids[:500]

    def test_valid_official_partition(self):
        development, test = partition(self.ids, self.test_ids)
        self.assertEqual((len(development), len(test)), (500, 500))
        self.assertFalse(set(development) & set(test))

    def test_missing_official_test_id_fails(self):
        with self.assertRaises(ValueError):
            partition(self.ids, self.test_ids[:-1] + ["2000"])

    def test_duplicate_hf_id_fails(self):
        with self.assertRaises(ValueError):
            partition(self.ids[:-1] + [self.ids[-2]], self.test_ids)

    def test_wrong_counts_fail(self):
        with self.assertRaises(ValueError):
            partition(self.ids[:-1], self.test_ids)


if __name__ == "__main__":
    unittest.main()
