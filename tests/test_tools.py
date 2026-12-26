"""No browser, hardware, network, checkpoint or real device is required."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

from experiments.mtp.compare import NAME, command, counters, delta
from experiments.stage_heads import manifest, stage

from desktop_lab.cli import main
from desktop_lab.evidence import Archive
from desktop_lab.preview import build


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.depends: list[str] = []
        self.in_data = False
        self.data = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        if name := attr.get("id"):
            self.ids.append(name)
        for key in ("src", "href", "action"):
            if value := attr.get(key):
                if not value.startswith("#"):
                    self.depends.append(value)
        if attr.get("id") == "evidence":
            self.in_data = True

    def handle_data(self, data: str) -> None:
        if self.in_data:
            self.data += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.in_data = False


class CliTests(unittest.TestCase):
    def invoke(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main(argv)
        return status, out.getvalue(), err.getvalue()

    def test_subcommands(self) -> None:
        for cmd in ("list", "arena", "vision", "verify", "mtp", "report"):
            status, out, err = self.invoke(cmd)
            self.assertEqual(status, 0)
            self.assertTrue(out)
            self.assertFalse(err)
        report = json.loads(self.invoke("report", "qwen-web", "--json")[1])
        self.assertEqual(report["full"]["n"], 3)
        self.assertEqual(self.invoke("demo", "invalid")[0], 2)
        self.assertEqual(self.invoke("demo", "--event", "stop")[0], 0)
        self.assertEqual(self.invoke("report", "undefined")[0], 2)

    def test_bundled_html_is_self_contained(self) -> None:
        raw = build(Archive())
        page = Page()
        page.feed(raw)
        self.assertFalse(page.depends)
        self.assertEqual(len(page.ids), len(set(page.ids)))
        self.assertIn("connect-src 'none'", raw)
        self.assertNotIn("EVIDENCE_PAYLOAD", raw)
        payload = json.loads(page.data)
        self.assertEqual(len(payload["pairs"]), 34)
        self.assertEqual(len(payload["games"]), 10)
        self.assertEqual(payload["traces"]["stop"]["committed"], ["settings"])
        self.assertEqual(payload["traces"]["change"]["committed"], ["settings", "night"])

    def test_preview_does_not_replace_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.html"
            self.assertEqual(self.invoke("preview", str(path))[0], 0)
            original = path.read_bytes()
            self.assertEqual(self.invoke("preview", str(path))[0], 2)
            self.assertEqual(original, path.read_bytes())


class MtpTests(unittest.TestCase):
    def test_arms_differ_only_as_planned(self) -> None:
        path = Path.cwd() / NAME
        off = command("off", path)
        on = command("on", path)
        self.assertNotIn("--speculative-config", off)
        self.assertEqual(on[-2], "--speculative-config")
        self.assertEqual(json.loads(on[-1]), {"method": "mtp", "num_speculative_tokens": 1})
        i = off.index("--compilation-config") + 1
        self.assertEqual(json.loads(off[i])["cudagraph_capture_sizes"], [1])
        self.assertEqual(json.loads(on[i])["cudagraph_capture_sizes"], [2])
        self.assertEqual(off[:i] + off[i + 1 :], on[:i] + on[i + 1 : -2])
        self.assertEqual(off[off.index("--host") + 1], "127.0.0.1")
        with self.assertRaises(ValueError):
            command("off", Path(NAME))

    def test_only_aggregate_counters(self) -> None:
        values = counters(
            'vllm:prompt_tokens_total{model_name="ignored"} 14.0\n'
            'vllm:prompt_tokens_total{engine="1"} 2e+1\n'
            "vllm:spec_decode_num_draft_tokens_total 10\n"
            "vllm:spec_decode_num_accepted_tokens_total 8\n"
            "vllm:generation_tokens_total 16\n"
            "vllm:unrecognized_total 99\n"
        )
        self.assertEqual(
            values, {"draft_tokens": 10, "accepted_tokens": 8, "prompt_tokens": 34, "generated_tokens": 16}
        )
        before = dict.fromkeys(values, 0)
        result = delta("on", before, values)
        self.assertEqual(result["acceptance_pct"], 80)
        with self.assertRaises(ValueError):
            delta("off", before, values)
        with self.assertRaises(ValueError):
            delta("on", values, before)
        with self.assertRaises(ValueError):
            delta("on", before, dict(values, accepted_tokens=11))
        with self.assertRaises(ValueError):
            delta("on", {}, values)
        with self.assertRaises(ValueError):
            counters("vllm:generation_tokens_total NaN")

    def test_no_draft_counter_is_inconclusive_for_on(self) -> None:
        old = {"generated_tokens": 20, "prompt_tokens": 30}
        new = {"generated_tokens": 24, "prompt_tokens": 90}
        self.assertFalse(delta("off", old, new)["has_spec_counters"])
        with self.assertRaisesRegex(ValueError, "No evidence"):
            delta("on", old, new)


class BundleTests(unittest.TestCase):
    def test_public_pins(self) -> None:
        self.assertIn("pointer8/cut25.safetensors", manifest(8))
        self.assertIn("pointer32/cut53.safetensors", manifest(32))
        self.assertEqual(len(set(manifest(8).values()) | set(manifest(32).values())), 8)
        with self.assertRaises(ValueError):
            manifest(4)

    def test_stage_is_opt_in_and_non_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            gpu = folder / "app"
            pins = {}
            for name in manifest(8):
                body = name.encode("ascii")
                (folder / Path(name).name).write_bytes(body)
                pins[name] = hashlib.sha256(body).hexdigest()
            with self.assertRaises(ValueError):
                stage(folder, 8, True, gpu=gpu)
            self.assertFalse(gpu.exists())
            with patch("experiments.stage_heads.manifest", return_value=pins):
                self.assertEqual(stage(folder, 8, gpu=gpu), 0)
                self.assertFalse(gpu.exists())
                self.assertEqual(stage(folder, 8, True, gpu=gpu), 4)
                self.assertEqual(stage(folder, 8, True, gpu=gpu), 0)
                dest = gpu / "generated" / "pointer8" / "heads.json"
                dest.write_bytes(b"user file")
                with self.assertRaises(FileExistsError):
                    stage(folder, 8, True, gpu=gpu)
                self.assertEqual(dest.read_bytes(), b"user file")
