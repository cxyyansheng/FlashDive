# FlashDive

English · [简体中文](README.zh-CN.md) · [Benchmark and video](docs/BENCHMARK.md) · [Research report](docs/EXPERIMENTS.md) · [Training and rights](docs/TRAINING.md) · [Historical results](docs/RESULTS.md)

**Measure which part of a desktop agent gets faster on your own machine.** FlashDive runs the [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) action loop twice in an isolated browser, with the same model, tasks, input checks and visual review. It can isolate two changes, removing a fixed wait after a confirmed click and reusing a prediction when the model input is pixel-identical. This project is independent of the upstream team.

## Run a new comparison

Use a fresh activated Python 3.12 environment in the source directory. Windows can use an installed Edge or Chrome. If you need Chromium, run `python -m playwright install chromium` after installing the dependencies.

```bash
python -m pip install ".[bench,video]"
python -m flashdive doctor
python -m flashdive
```

The last command runs six pairs after one warm-up. It prints completions, incorrect and missing clicks, first event, step and whole-task P50/P95 and median speedups. Default **Ridge-6** is a six-class digit reader fitted from generated images on the CPU. No API, GPU, private checkpoint or historical archive is required.

```bash
python -m flashdive bench --pairs 12 --ablate --output trial
python -m flashdive report trial
python -m flashdive record --shift --output clip
```

**For real VLM inference**, [install PyTorch, torchvision and the vlm extra](docs/BENCHMARK.md) and run `python -m flashdive bench --model qwen2 --download --pairs 2`. This retrieves public Qwen3-VL-2B-Instruct weights of about 4.26 GB. Use `--model-dir` for an existing local copy. CPU is the default.

## What is measured

Click three digits in order on a randomized six-button page, then read the receipt from pixels. Half the tasks move the buttons after click one. Both arms share a constrained task adapter with known geometry and explicit step order. The optimized arm skips the extra 180 ms wait after an acknowledgment. A changed tile invalidates the recognition cache. This experiment isolates scheduling and perception costs. It cannot establish open-desktop planning or unfamiliar application accuracy.

On one Windows CPU setup, the whole-task median improved **3.31×** with Ridge-6 (12 pairs) and **1.78×** with public Qwen3-VL-2B (2 pairs). Qwen still took about 4.85 seconds to the first click. See the [local validation notes](docs/LOCAL.md) for machine, versions and measurements. Use `python -m desktop_lab verify` for historical data and the [offline preview](docs/preview.html) for charts and simulated interruption. The [CPU reader](docs/REPRODUCE.md#reader) accepts controlled Chinese commands. The [Linux GPU assistant](gpu/README.md) can use the regular 8B route without trained heads. Historical `8-fast` and `8-three` require specific private files.

## Historical GPU experiments, separate from the local benchmark


Each GUI-Owl row compares the same base model, BF16 precision and tasks on one NVIDIA RTX 6000D. V retains the original MiniSkydive action and reflection loop behind shared execution safeguards. A supplies the current step target. N proposes a point from an intermediate layer and can resume full decoding. Qwen uses the official FP8 checkpoint in a separate vLLM native MTP off/on comparison.

Latency cells show **paired count, control P50/P95 → candidate P50/P95 in ms, ratio of medians**. First steps, individual clicks and tasks have different paired sets. Task time includes final review. Completion counts include all attempts.

| Comparison | Completed / all | First step | Correct clicks | Full task |
|---|---|---|---|---|
| 8B square V → three-point N | 31→83 / 136 | 95, 588/682→179/319, 3.28× | 228, 857/1230→171/303, 5.03× | 30, 6725/9117→2111/3495, **3.19×** |
| 8B wide A → three-point N | 110→111 / 136 | 128, 398/815→172/577, 2.32× | 477, 568/827→161/556, 3.52× | 106, 5238/6869→2315/3899, **2.26×** |
| 32B square V → one-point N | 8→13 / 16 | 13, 1450/1587→625/740, 2.32× | 31, 1742/2152→587/891, 2.96× | 8, 11462/16132→3497/4733, **3.28×** |
| Qwen3.6-35B-A3B web off → on | 3→3 / 6 | 4, 757/785→599/648, 1.26× | 6, 776/2062→631/1260, 1.23× | 3, 3560/7763→2640/6805, **1.35×** |

- **Selection matters.** The 8B square full-task 95% bootstrap interval spans 2.83–3.67×. Only 15/30 pairs reached 3×. Excluding the first 16 routes used for selection left 24 joint completions at 2.99×. The full 32B V baseline finished 60/136, but only the first 16 routes have matching N runs.
- **Longer routes on other sites.** Excluding all sites used in selection left 91 four- or five-step routes on 48 sites. The 8B square pair completed 19 and 56. On the 19 joint successes the median fell from 7.13 s to 2.49 s (**2.87×**), with 8 reaching 3×. This [retrospective subset](experiments/host_holdout.py) needs validation on new data.
- **200 ms remains difficult.** The 8B square candidate produced 390 correct clicks across 549 planned steps, including 226 within 200 ms (41.2%). There were 50 first unsent actions, 109 subsequent steps never reached and 3 failures after all clicks. No incorrect dispatches were recorded under literal, geometry, link and receipt checks. Pixel-only localization is measured separately.
- **Regressions matter.** Native MTP accepted 224/268 proposed tokens, yet correct web steps fell from 10 to 6 and the easy group ran at 0.83× overall. The 32B Arena A1 Cups score went from 142 to 94 in one episode per arm. A fixed-duration score cannot establish a speedup.

The evidence does not establish all goals together on open desktops. The goals are 3× task speed, P50 ≤200 ms / P95 ≤350 ms to a correct click, at least 99% simple accuracy and at most a two-percentage-point loss in general task success. Consumer GPU performance and native Windows inference remain unverified.

## Execution path

```mermaid
flowchart LR
    A[User instruction or change] --> B[Update intent generation]
    W[Isolated window] --> F[Latest frame]
    B --> P[Model proposal]
    F --> P
    P --> V{Verify label and point}
    V -->|Rejected candidate| R[Resume full decoding]
    R --> C[Check again or refuse]
    V -->|Pass| G{Pre-dispatch check}
    C -->|Pass| G
    B --> G
    F --> G
    G -->|Valid| E[Restricted input and receipt]
    G -->|Stale or stopped| S[Discard]
    E --> W
    E --> Z[Final review]
```

[Reproduction and checks](docs/REPRODUCE.md) · [Architecture and boundaries](docs/ARCHITECTURE.md) · [Measurement](docs/MEASUREMENT.md) · [Research code](experiments/README.md) · [Third-party notices](docs/THIRD_PARTY.md) · [Apache-2.0](LICENSE)

Use only in isolated environments you are authorized to test. Keep the control panel on loopback. Browser profiles, raw logs, credentials and training weights are excluded.
