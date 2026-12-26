![FlashDive · Desktop agent inference](assets/logo.svg)

**Research preview · 0.2.0** · [简体中文](README.zh-CN.md) · [Run a benchmark](docs/BENCHMARK.md) · [Research](docs/research/README.md) · [Results](docs/RESULTS.md) · [Roadmap](ROADMAP.md) · [Contribute](CONTRIBUTING.md)

**FlashDive is a high-performance desktop agent framework built on [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive).** It explores real-time GUI interaction through efficient visual perception, faster action generation and asynchronous inference scheduling.

**With Qwen3-VL-2B-Instruct, FlashDive cut median task time from 17.985 to 10.091 seconds (1.78×)** on a Windows CPU. Both versions clicked and verified three digits in each of two keypad layouts. The first click took about 4.9 seconds in both versions. FlashDive saved time on later clicks by skipping repeated model calls when the buttons stayed the same.

[Run the VLM benchmark](docs/BENCHMARK.md) · [Inspect the paired records](benchmarks/qwen/rows.jsonl) · [Review the GPU experiments](docs/RESULTS.md) · [Apache-2.0](LICENSE)

## Watch Qwen complete the task

[![Side-by-side Qwen CPU recording. The baseline has entered two digits and FlashDive has verified all three.](assets/demo/qwen.png)](assets/demo/qwen.mp4)

[Qwen3-VL-2B · fixed layout · 21.5 s](assets/demo/qwen.mp4) · [Ridge-6 · buttons move · 3.8 s](assets/demo/shift.mp4) · [Recording details](assets/demo/README.md)

Both clips show real Chromium events on a generated keypad. The two runs were recorded separately and aligned at the first instruction. The timer includes recording overhead. Download the MP4 if GitHub does not play it inline.

## Where the VLM saves time

Both versions run the same [MiniSkydive action loop](src/flashdive/runtime.py), the same frozen model and the same tasks. Qwen reads six button images as a batch. FlashDive can reuse that batch only while the inputs stay identical. Both versions always read the final receipt from a new screenshot.

| Layout | Model calls including review | MiniSkydive | FlashDive | Task speedup |
|---|---:|---:|---:|---:|
| Buttons stay in place | 4 → 2 | 17.95 s | 7.64 s | **2.35×** |
| Buttons move after the first click | 4 → 3 | 18.02 s | 12.54 s | **1.44×** |
| Median of the two tasks | — | 17.985 s | 10.091 s | **1.78×** |

The [bundled run](docs/LOCAL.md) used FP32 and three CPU threads. On a clean install, repeating the same two tasks gave **1.76×** (17.83 → 10.15 s). First-click P50 went from 4.65 to 4.93 s in that repeat. These small samples measure time through verification on a controlled keypad. They cannot establish a general speedup on unfamiliar desktops.

## Run it yourself

Start at the source root in a fresh Python 3.12 environment. Both options use an isolated Chromium page. On Windows, FlashDive looks for Edge or Chrome. If neither is available, run `python -m playwright install chromium` after installing the packages.

### A. Run the public vision-language model

These commands target x86-64 CPUs on Windows and Linux. The first run downloads the [4.26 GB checkpoint](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct). FP32 parameters alone need about 8.5 GB of RAM. Allow extra memory for inference and the browser.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[bench,vlm,video]"
python -m flashdive bench --model qwen2 --download --pairs 2 --output vlm-pair
```

Check completions, wrong clicks and missing actions first. Then compare `first_ms` with `task_ms` under `flash joint successes`. To [recalculate the bundled run](benchmarks/README.md) without downloading weights, install the core package with `python -m pip install .` and run `python -m flashdive report benchmarks/qwen`.

### B. Try the lightweight CPU demo

```bash
python -m pip install ".[bench,video]"
python -m flashdive doctor
python -m flashdive
```

The default runs six pairs with **Ridge-6**, a small digit classifier trained locally on generated examples. It needs no API key, model download or access to your personal desktop.

| Goal | Command |
|---|---|
| Isolate the effect of waiting and exact reuse | `python -m flashdive bench --pairs 12 --ablate --output trial` |
| Record a moving layout | `python -m flashdive record --shift --output clip` |
| Inspect your own Qwen results | `python -m flashdive report vlm-pair` |

Use a new output directory for each run. [More examples](examples/README.md) · [Separate Linux desktop client](gpu/README.md)

## What changes between runs?

![The baseline adds a 180 ms wait after a checked click. FlashDive can reuse unchanged input and always re-reads the receipt.](assets/architecture.svg)

- **Wait for evidence.** Both sides wait for a trusted click and two animation frames. FlashDive then drops the extra 180 ms delay. The page supplies a readiness signal specific to this test.
- **Reuse only identical inputs.** The reader sees six known button regions. It must infer their digits from pixels. If a single input tile changes, the whole batch runs again. Reuse never crosses task boundaries.
- **Check the outcome.** Before clicking, the adapter checks the page revision and hit target. Both sides read three receipt digits from fresh pixels. A refusal or a failed review counts against completion.

The goal order and button geometry are known. These tasks test repeated perception and scheduling. They do not establish free-form planning, unfamiliar desktop accuracy or dynamic tracking.

## Why the lightweight demo shows a larger gain

In the 12-pair Ridge-6 experiment, all four configurations completed every task. Removing the extra wait alone gave **3.30×**, exact reuse alone gave **1.00×**, and both together gave **3.31×**. The classifier is fast enough that waiting dominates. A clean install reproduced **3.33×** with both changes enabled.

![Windows CPU task P50 through verification. Ridge-6 gained 3.31× over 12 pairs and Qwen gained 1.78× over two pairs.](assets/performance.svg)

[Recompute the chart](benchmarks/README.md) · [P50/P95 and environment](docs/LOCAL.md) · [Measurement code](src/flashdive/metrics.py)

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

## License and acknowledgments

The project's original code and documentation are licensed under [Apache-2.0](LICENSE). Third-party components, models and datasets retain their [respective terms](docs/THIRD_PARTY.md).

We thank the [MiG-NJU MiniSkydive team](https://github.com/MiG-NJU/MiniSkydive) for the agent runtime and action loop. FlashDive includes an unmodified runtime subset from [revision 19013b5](https://github.com/MiG-NJU/MiniSkydive/tree/19013b5915ab38c379f2b08d48a160fa17e654bd) under the [Apache License 2.0](src/flashdive/_upstream/LICENSE). See [NOTICE](NOTICE) for attribution.
