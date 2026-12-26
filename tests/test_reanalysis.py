"""Independent route exclusion and timing accounting with no new GPU run."""

from __future__ import annotations

import dataclasses
import unittest

from experiments.host_holdout import GROUPS, evaluate, holdout
from experiments.latency_budget import analyze

from desktop_lab.evidence import Archive


class RetrospectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = Archive()

    def test_exclude_host_not_just_route(self) -> None:
        for key in GROUPS:
            rows = self.data.select(key)
            tuning = {a.cluster for a, _ in rows if a.ordinal < 16}
            subset = holdout(rows, False)
            self.assertEqual((len(subset), len({a.cluster for a, _ in subset})), (106, 53))
            self.assertFalse(tuning & {a.cluster for a, _ in subset})
            self.assertEqual(len(holdout(rows, True)), 91)
        with self.assertRaises(ValueError):
            holdout(self.data.select("owl32-cut"), False)

    def test_host_excluded_long_routes(self) -> None:
        row = evaluate(holdout(self.data.select("owl8-three"), True), 120)
        self.assertEqual((row["control"]["ok"], row["candidate"]["ok"], row["full"]["n"]), (19, 56, 19))
        self.assertEqual((row["candidate"]["within200"], row["candidate"]["plan"]), (173, 407))
        self.assertAlmostEqual(row["full"]["gain"], 7134.16 / 2489.91)

    def test_critical_path_bounds(self) -> None:
        row = analyze(self.data.select("owl8-wide"))
        self.assertEqual(row["n"], 106)
        self.assertAlmostEqual(row["p50_reduction_needed_ms"], 569.07666, places=4)
        self.assertLess(row["sensitivity_only"]["if_review_took_zero_gain"], 3)
        self.assertEqual(row["sensitivity_only"]["still_slow_pairs_if_clicks_took_zero"], 22)

    def test_missing_or_overlapping_review_rejected(self) -> None:
        a, b = next((a, b) for a, b in self.data.select("owl8-three") if a.ok and b.ok)
        for review in (None, b.elapsed):
            with self.assertRaises(ValueError):
                analyze([(a, dataclasses.replace(b, review=review))])
