![FlashDive · Desktop agent inference](assets/logo.svg)

[简体中文](README.zh-CN.md) · [Run a benchmark](docs/BENCHMARK.md) · [Research](docs/research/README.md) · [Results](docs/RESULTS.md) · [Roadmap](ROADMAP.md) · [Contribute](CONTRIBUTING.md)

**FlashDive is a high-performance desktop agent framework built on [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive).** It explores real-time GUI interaction through efficient visual perception, faster action generation and asynchronous inference scheduling.

The local benchmark runs the same MiniSkydive action loop, reader, task and click checks in both arms. You can vary the wait after each click and the reuse of identical visual inputs separately, then measure time to a correct click and time to verified task completion.

**Research preview · 0.2.0** — The local benchmark runs on a CPU with no private model files. The broader desktop experiments use a separate Linux client.

## Watch a real run

[![Side-by-side Qwen CPU recording. The baseline has entered two digits and FlashDive has verified all three.](assets/demo/qwen.png)](assets/demo/qwen.mp4)

[Qwen3-VL-2B · fixed layout · 21.5 s](assets/demo/qwen.mp4) · [Ridge-6 · buttons move · 3.8 s](assets/demo/shift.mp4) · [Recording details](assets/demo/README.md)

Both clips show real Chromium events on a generated keypad. The two runs were recorded separately and aligned at the first instruction. The timer includes recording overhead. Download the MP4 if GitHub does not play it inline.

## Run it yourself

From the source root in a fresh Python 3.12 environment, run the following commands. The benchmark uses installed Edge or Chrome on Windows. If the browser is missing, run `python -m playwright install chromium` after installing the dependencies.

```bash
python -m pip install ".[bench,video]"
python -m flashdive doctor
python -m flashdive
```

The last command runs six pairs in an isolated browser. It trains **Ridge-6**, a small digit classifier, from generated examples. No API key or access to your personal desktop is needed. Expect a table with completions, incorrect and missing actions, first click, step times and whole-task latency.

| Goal | Command |
|---|---|
| Separate waiting from repeated inference | `python -m flashdive bench --pairs 12 --ablate --output trial` |
| Recalculate a saved CPU run without loading a model | `python -m flashdive report benchmarks/qwen` |
| Record a fresh pair with a layout change | `python -m flashdive record --shift --output clip` |
| Run a frozen VLM after [installing the model dependencies](docs/BENCHMARK.md) | `python -m flashdive bench --model qwen2 --download --pairs 2` |

Choose new output directories. The last command downloads about 4.26 GB of model weights. See [more examples](examples/README.md) for offline use and the [Linux assistant](gpu/README.md) for controlled desktop commands.

## What changes between runs?

![The baseline adds a 180 ms wait after a checked click. FlashDive can reuse unchanged input and always re-reads the receipt.](assets/architecture.svg)

- **Wait for evidence.** Both sides wait for a trusted click and two animation frames. FlashDive then drops the extra 180 ms delay. The page supplies a readiness signal specific to this test.
- **Reuse only identical inputs.** The reader sees six known button regions. It must infer their digits from pixels. If a single input tile changes, the whole batch runs again. Reuse never crosses task boundaries.
- **Check the outcome.** Before clicking, the adapter checks the page revision and hit target. Both sides read three receipt digits from fresh pixels. A refusal or a failed review counts against completion.

The goal order and button geometry are known. These tasks test repeated perception and scheduling. They do not establish free-form planning, unfamiliar desktop accuracy or dynamic tracking.

## Measured on a Windows CPU

![Paired CPU task P50. Ridge-6 improves 3.31 times over 12 pairs and Qwen improves 1.78 times over 2 pairs.](assets/performance.svg)

With Ridge-6, removing the wait alone delivered almost all the gain. Qwen took **4.87 → 4.85 seconds** to the first click. Its fixed-layout task saved two model calls (2.35×), while its moving-layout task saved one (1.44×). All attempts succeeded in this small sample. Two tasks give little information about tail latency or generalization.

[Recompute the chart](benchmarks/README.md) · [P50/P95, errors and environment](docs/LOCAL.md) · [Measurement code](src/flashdive/metrics.py)

## Historical GPU experiments

One RTX 6000D, GUI-Owl-1.5 Instruct, BF16. Each row uses the same base model and tasks on both sides. Counts cover every attempt. Speeds compare whole-task medians including review on the **jointly completed** subset. Rows overlap.

| Comparison | Completed / attempted | Paired | Task P50 | Speedup |
|---|---:|---:|---:|---:|
| 4B · five-step practice | 7 → 8 / 8 | 7 | 7.37 → 1.77 s | 4.16× |
| 8B · square web, full system | 31 → 83 / 136 | 30 | 6.72 → 2.11 s | **3.19×** |
| 8B · wide web, matched step breakdown | 110 → 111 / 136 | 106 | 5.24 → 2.32 s | **2.26×** |
| 8B · square, matched steps and image budget, early proposals vs full decoding | 80 → 83 / 136 | 79 | 2.65 → 2.38 s | **1.11×** |
| 32B · square web pilot | 8 → 13 / 16 | 8 | 11.46 → 3.50 s | 3.28× |

The 3.19× comparison changes task decomposition, image processing and execution together. Of 549 planned actions, 226 were correct within 200 ms. Visible labels, geometry and receipts assisted verification. A general 3× gain on consumer GPUs remains unproven. Historical heads and page snapshots are excluded. The bundled numbers support [recalculation](docs/REPRODUCE.md), with [full timing definitions](docs/MEASUREMENT.md) and [training limits](docs/TRAINING.md).

## Research and development

- [Technical overview](docs/technical-report.md) · [Optimization history](docs/research/optimization-history.md) · [Ablations](docs/research/ablation-studies.md) · [Negative results](docs/research/negative-results.md)
- [Design and safety boundaries](docs/ARCHITECTURE.md) · [Research code](experiments/README.md) · [30 experiments in Chinese](docs/EXPERIMENTS.md)
- [Roadmap](ROADMAP.md) · [Contribution guide](CONTRIBUTING.md) · [Citation](CITATION.cff) · [License](LICENSE) · [Third-party notices](docs/THIRD_PARTY.md)

Keep the optional control panel on loopback. Test only in an isolated environment you are authorized to operate.

## Acknowledgments

We thank the [MiG-NJU MiniSkydive team](https://github.com/MiG-NJU/MiniSkydive) for the agent runtime and action loop. FlashDive includes an unmodified runtime subset from [revision 19013b5](https://github.com/MiG-NJU/MiniSkydive/tree/19013b5915ab38c379f2b08d48a160fa17e654bd) under the [Apache License 2.0](src/flashdive/_upstream/LICENSE). See [NOTICE](NOTICE) for attribution.
