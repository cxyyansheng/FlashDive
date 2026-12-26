"""The example must never let an old plan dispatch after control changes."""

from __future__ import annotations

import unittest

from desktop_lab.reader import EXAMPLE, EXAMPLE_ZH, Blocked, Proposal, Reader, parse, run


class ReaderTests(unittest.TestCase):
    def test_bilingual(self) -> None:
        self.assertEqual(parse(EXAMPLE), parse(EXAMPLE_ZH))
        for text in (EXAMPLE, EXAMPLE_ZH, "打开“阅读设置”，然后点“大号字体”，再点“夜间模式”"):
            self.assertEqual(run(text)["committed"], ["settings", "large", "night"])
            self.assertTrue(run(text)["verified"])

    def test_stop_revise_refresh(self) -> None:
        for event, expected, verified in (
            ("stop", ["settings"], False),
            ("change", ["settings", "night"], True),
            ("refresh", ["settings", "large", "night"], True),
        ):
            with self.subTest(event=event):
                trace = run(event=event)
                self.assertEqual(trace["committed"], expected)
                self.assertEqual(trace["verified"], verified)
                self.assertEqual([e["action"] for e in trace["events"] if e["op"] == "discard"], ["large"])
                self.assertEqual(len([e for e in trace["events"] if e["op"] == "receipt"]), len(expected))

    def test_replacement_invalidates_even_when_malformed(self) -> None:
        reader = Reader()
        reader.submit(EXAMPLE)
        old = reader.propose()
        with self.assertRaises(Blocked):
            reader.submit("open all files")
        with self.assertRaises(Blocked):
            reader.commit(old)
        self.assertFalse(reader.receipts)
        self.assertFalse(reader.review())

    def test_double_commit_and_drift(self) -> None:
        reader = Reader()
        reader.submit(EXAMPLE)
        first = reader.propose()
        reader.commit(first)
        with self.assertRaisesRegex(Blocked, "stale"):
            reader.commit(first)
        next_step = reader.propose()
        reader.observe_change()
        with self.assertRaisesRegex(Blocked, "stale"):
            reader.commit(next_step)
        self.assertEqual(len(reader.receipts), 1)
        reader.stop()
        with self.assertRaisesRegex(Blocked, "inactive"):
            reader.propose()

    def test_do_not_fulfil_a_modified_proposal(self) -> None:
        reader = Reader()
        reader.submit(EXAMPLE)
        reader.commit(reader.propose())
        with self.assertRaisesRegex(Blocked, "mismatch"):
            reader.commit(Proposal(reader.generation, reader.frame, reader.step, "night"))
        self.assertFalse(reader.night)
        self.assertFalse(reader.review())

    def test_refuse_unavailable_or_unsupported(self) -> None:
        invalid = (
            "",
            'Click "Unavailable"',
            'Click "Night mode"',
            'Click "Reading settings" then',
            EXAMPLE + " and send the document",
            "点「阅读设置」然后",
            "delete files",
            EXAMPLE * 30,
            " then ".join(['Click "Reading settings"'] * 9),
        )
        for text in invalid:
            with self.subTest(text=text[:32]):
                self.assertEqual(run(text)["state"], "blocked")
                self.assertEqual(run(text)["committed"], [])

    def test_review_requires_final_state(self) -> None:
        reader = Reader()
        reader.submit(EXAMPLE + ' then click "Normal type" then click "Day mode"')
        self.assertFalse(reader.review())
        while reader.active:
            reader.commit(reader.propose())
        self.assertTrue(reader.review())
        reader.night = True
        self.assertFalse(reader.review())

    def test_one_step_interrupt_and_invalid_event(self) -> None:
        self.assertEqual(run('Click "Reading settings"', "stop")["committed"], [])
        with self.assertRaises(ValueError):
            run(event="unknown")
