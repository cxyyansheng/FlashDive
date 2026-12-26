"""Regression checks for the paired experiment denominators and clock definitions."""

from __future__ import annotations

import dataclasses
import shutil
import tempfile
import unittest
from pathlib import Path

from desktop_lab.evidence import ROOT, Archive, Route, number, read_json, verify
from desktop_lab.metrics import bootstrap, compare, distribution, mtp, percentile, speed


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = Archive()

    def test_baseline_and_complete_tasks(self) -> None:
        row = compare(self.data, "owl8-three")
        self.assertEqual((row["n"], row["control"]["ok"], row["candidate"]["ok"]), (136, 31, 83))
        self.assertEqual([row[k]["n"] for k in ("first", "steps", "full")], [95, 228, 30])
        self.assertEqual(row["full"]["atLeast3"], 15)
        self.assertAlmostEqual(row["full"]["gain"], 6724.805 / 2110.66)
        self.assertAlmostEqual(row["full"]["typical"], 3.01340038, places=7)
        self.assertEqual(row["lost"], [25])
        self.assertEqual(len(row["gained"]), 53)
        self.assertEqual(row["candidate"]["missed"], 159)
        self.assertIsNone(row["candidate"]["service"][1])
        self.assertEqual(row["candidate"]["within200"], 226)

    def test_every_group_accounts_for_failures(self) -> None:
        a = self.data
        self.assertEqual((len(a.pairs), len(a.series), sum(map(len, a.series.values()))), (34, 41, 1962))
        for key in a.pairs:
            row = compare(a, key)
            self.assertEqual(row["full"]["n"] + len(row["lost"]), row["control"]["ok"])
            self.assertEqual(row["full"]["n"] + len(row["gained"]), row["candidate"]["ok"])
            for arm in (row["control"], row["candidate"]):
                self.assertEqual(arm["plan"], arm["correct"] + arm["wrong"] + arm["missed"])
                self.assertEqual(arm["missed"], arm["failedFirstOrNext"] + arm["laterNotReached"])
                self.assertEqual(arm["ok"] + sum(arm["reasons"].values()), row["n"])
                self.assertLessEqual(arm["within200"], arm["correct"])
                self.assertLessEqual(row["steps"]["n"], arm["correct"])

    def test_regressions_are_preserved(self) -> None:
        self.assertLess(compare(self.data, "owl8-three-hold")["full"]["gain"], 3)
        self.assertLess(compare(self.data, "owl8-one-three")["full"]["gain"], 1)
        self.assertLess(compare(self.data, "qwen-easy")["full"]["gain"], 1)
        self.assertEqual(compare(self.data, "owl32-cut")["candidate"]["within200"], 0)
        self.assertEqual(compare(self.data, "qwen-web")["candidate"]["correct"], 6)
        self.assertEqual(compare(self.data, "qwen-web")["control"]["correct"], 10)

    def test_speed_and_unserved(self) -> None:
        self.assertEqual(percentile([1, 4, 3, 2], 0.5), 2.5)
        self.assertEqual(percentile(list(range(1, 21)), 0.95), 19)
        self.assertIsNone(percentile([], 0.95))
        self.assertIsNone(speed([])["gain"])
        with self.assertRaises(ValueError):
            speed([(1, 0)])
        row = Route(0, 3, 2, False, "miss", 800, (200, None, None), None, None, None)
        counts = distribution([row])
        self.assertEqual((counts["correct"], counts["wrong"], counts["missed"]), (1, 1, 1))
        self.assertEqual(counts["service"], [None, None])
        self.assertEqual(counts["within200"], 1)

    def test_no_cherry_picked_fallbacks(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown comparison"):
            self.data.select("not-a-pair")
        row = self.data.select("owl8-three")[0][0]
        self.assertFalse(row.ok)
        self.assertGreater(row.elapsed, 0)
        self.assertIsNone(row.steps[-1])
        fail = dataclasses.replace(row, steps=(110, 150), sent=2)
        self.assertEqual(distribution([fail])["reviewFailures"], 1)
        for value in ("NaN", "inf", "-2"):
            with self.assertRaises(ValueError):
                number(value)

    def test_counter_and_score_identity(self) -> None:
        r = mtp(self.data)
        self.assertEqual((r["accepted"], r["drafted"], r["ok"]), (224, 268, [4, 4]))
        self.assertEqual(r["questions"], 8)
        self.assertEqual(r["coordinates_changed"], 5)
        episodes = read_json("arena")
        self.assertEqual(len(episodes), 10)
        self.assertEqual([r["score"] for r in episodes if r["game"] == "cups" and r["scale"] == 32], [142, 94, 98, 0])
        for r in read_json("vision"):
            self.assertEqual(r["ok"] + r["wrong"] + r["badRefusals"] + r["invalid"], r["n"])
            self.assertEqual(r["correctPoints"] + r["correctRefusals"], r["ok"])
            self.assertEqual(r["abstentions"], r["correctRefusals"] + r["badRefusals"])
            if r["task"] == "OSWorld-G":
                self.assertEqual(r["correctRefusals"], {4: 26, 8: 27}[r["size"]])

    def test_resampling_is_clustered(self) -> None:
        rows = self.data.select("owl8-three")
        result = bootstrap(rows)
        self.assertEqual(result["clusters"], 67)
        self.assertEqual(result["validSpeed"], 4000)
        self.assertEqual([round(x, 2) for x in result["speed95"]], [2.83, 3.67])
        self.assertEqual(bootstrap(rows, 42), bootstrap(rows, 42))
        with self.assertRaises(ValueError):
            bootstrap(rows, 0)

    def test_integrity_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copy = shutil.copytree(ROOT, Path(tmp) / "evidence")
            verify(copy)
            with (copy / "routes.csv").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Mismatch"):
                Archive(copy)
            (copy / "checks.sha256").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "index"):
                verify(copy)
