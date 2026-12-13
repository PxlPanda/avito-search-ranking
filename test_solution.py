import unittest
from math import log2

import polars as pl

from solution import features, ndcg_at_10


class RankingTest(unittest.TestCase):
    def test_ties_and_contact_weight(self):
        # При равных прогнозах "10" идёт перед "2".
        rows = pl.DataFrame({
            "search_id": ["a", "a", "b", "c"],
            "item_id": ["2", "10", "9", "5"],
            "target": [3, 1, 0, 1],
        })
        first = (1 + 3 / log2(3)) / (3 + 1 / log2(3))
        self.assertAlmostEqual(ndcg_at_10(rows, [1, 1, 0, 1]), (first + 1) / 2)

    def test_cutoff(self):
        rows = pl.DataFrame({
            "search_id": ["a"] * 11,
            "item_id": [str(i) for i in range(11)],
            "target": [0] * 10 + [3],
        })
        self.assertEqual(ndcg_at_10(rows, list(range(11, 0, -1))), 0)
        self.assertEqual(ndcg_at_10(rows, list(range(11))), 1)


class FeaturesTest(unittest.TestCase):
    def test_searches_are_independent(self):
        rows = pl.DataFrame({
            "search_id": ["a", "a", "b"],
            "query": ["колеса r16", "колеса r16", None],
            "title": ["Колёса R16", None, "Колёса R16"],
            "pctr": [0.1, 0.3, 0.0],
            "price": [100, 200, 5000],
            "category": [1, 1, 1],
            "item_age_days": [1, 2, 3],
            "user_item_views_7d": [0, 1, 0],
            "user_item_hours_since_view": [None, 8, None],
            "user_logcat_views_7d": [1, 1, 0],
            "user_logcat_view_share_7d": [0.5, 0.5, None],
            "price_vs_user_logcat_median_7d": [0.0, 0.7, None],
        })
        result = features(rows)
        self.assertEqual(result["matching_query"].to_list(), [1, 0, 0])
        self.assertEqual(result["pctr_ratio"].to_list(), [0.5, 1.5, 0])
        self.assertTrue(result.head(2).equals(features(rows.head(2))))
