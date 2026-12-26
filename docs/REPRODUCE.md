# Reproduction and checks · 安装、复算与验收

[English](../README.md) · [简体中文](../README.zh-CN.md) · [Results](RESULTS.md) · [Measurement](MEASUREMENT.md) · [Technical report](EXPERIMENTS.md)

Use [FlashDive](BENCHMARK.md) to measure new pairs or make a recording. The commands below cover the separate historical tools.

## Choose an entry point · 按目的选择

| Goal | Entry point | What it verifies |
|---|---|---|
| 先看效果 | Open [preview.html](preview.html) locally | Bilingual charts, stop and change-of-intent traces. No installation. |
| 核对数字 | `python -m desktop_lab verify` and `report` | Recompute metrics from the shipped numerical extracts. No model or screen. |
| 验证安全逻辑 | `python -m desktop_lab demo` | Simulate a small reader in memory, including stale frames, refusal and interruption. |
| 实际点击页面 | `python gpu/start.py --no-model --self-test` | Operate the bundled page in a separate headless Chromium process by visible label. No model timings. |
| 实际模型推理 | [Linux desktop](../gpu/README.md) | Run a new experiment on your own hardware, with your own authorized inputs. |

下载源码后在仓库根目录执行。下文的 `python` 代表新建环境中的解释器。wheel 内含配对测试、运行时子集、数值数据和预览模板。新测速入口见[实测说明](BENCHMARK.md)。阅读器、实验脚本和文档都在源码包中。安装依赖可能访问软件仓库。离线复算和内置阅读器执行时不需要外部网站、API 凭据或 GPU。

## 1. Install in isolation

Use Python 3.11 or newer. The test environment was 64-bit CPython 3.12 on Windows. Keep the checkout and temporary directory reasonably short on Windows. An excessively long virtual environment or build path can cause `WinError 206`.

**Windows PowerShell**

```powershell
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install .
& $py -m pip check
& $py -m desktop_lab verify
```

Replace `python` with `& $py` in subsequent commands. Activation is optional. In case a PowerShell console misinterprets non-ASCII text, set `$env:PYTHONUTF8 = '1'` for this session and use a UTF-8 terminal.

**Linux / macOS**

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m pip check
python -m desktop_lab verify
```

### Without a package index

- For a source-only demo or report, run `cd src`, then `python -m desktop_lab demo` or `python -m desktop_lab report owl8-three`. Return to the repository root for tests. No installation is needed for these commands.
- If supplied with the CPU wheel, run `python -m pip install --no-index --no-deps /path/to/flashdive-0.2.0-py3-none-any.whl` with the **new** interpreter. Substitute the actual filename. Verify it using the accompanying SHA-256 digest.
- To build your own wheel offline, use a separate build environment that already has pip, setuptools ≥77 and wheel. Run `python -m pip wheel --no-index --no-deps --no-build-isolation --wheel-dir dist .`. Install the resulting file in the empty runtime environment. The runtime has no third-party imports.

## 2. Exercise the controller

```bash
python -m desktop_lab demo 'Click "Reading settings" then click "Large type" then click "Night mode"'
python -m desktop_lab demo '点「阅读设置」然后点「大号字体」然后点「夜间模式」' --json
python -m desktop_lab demo --event change --json
python -m desktop_lab demo --event stop --json
python -m desktop_lab demo --event refresh --json
```

| Input | Expected outcome |
|---|---|
| Normal | Three committed actions, `complete`, verified. |
| Change | First action retained, obsolete proposal discarded, night mode committed. Two actions in total. |
| Stop | One committed action. The second never executes. State `stopped`, no assertion of task success. |
| Refresh | Older observation rejected. A new proposal completes the three actions. |
| `python -m desktop_lab demo 'Click "Hidden"'` | `blocked` with exit code 2. |

The simulation uses no measured wall-clock latencies. The initial request and local changes are deliberately small. Quoted labels must appear on the current reader page. For the exact accepted grammar, see [reader.py](../src/desktop_lab/reader.py).

## 3. Recompute the evidence

Use the installed package, from the root of the same source version. The scripts use the package's checked-in extracts. A previously installed release can give a different result after editing a checkout.

```bash
python -m desktop_lab verify
python -m desktop_lab list
python -m desktop_lab report owl8-three --bootstrap
python -m desktop_lab report owl8-wide --json
python -m desktop_lab report owl32-cut --json
python -m desktop_lab report qwen-web --json
python -m desktop_lab report qwen-easy --json
python -m desktop_lab mtp
python -m desktop_lab vision
python -m desktop_lab arena
python experiments/tables.py --check
python experiments/host_holdout.py
python experiments/latency_budget.py
python -m desktop_lab preview review-copy.html
python -m unittest discover -s tests -p "test_[ert]*.py" -v
```

`verify` should report **34 comparisons, 1,962 task measurements, 224/268 accepted drafts and 10 Arena episodes**. The measurements are reused across comparisons. Neither the comparisons nor the measurements are 1,962 independent tasks. The host check excludes all sites contributing to the first 16 tuning routes. Its 8B square long-route result should contain 91 trials, 19 joint successes and a full-task gain near 2.865. The wide-task latency check should report a median reduction of about 569 ms still required for 3×. These scripts do not rerun a model.

`tables.py --check` verifies [the ledger](RESULTS.md). The preview command refuses to replace an existing file. Choose another output name if needed. Compare a fresh preview with the bundled HTML using `Get-FileHash` in PowerShell or `cmp review-copy.html docs/preview.html` on Unix. A checksum error in the source usually warrants extracting a clean copy. Preserve LF line endings. Never regenerate the evidence index just to silence the error.

### Data dictionary · 可公开数据

Each file is under [src/desktop_lab/data](../src/desktop_lab/data). All times are milliseconds unless labeled otherwise.

| File | Contents and boundaries |
|---|---|
| [routes.csv](../src/desktop_lab/data/routes.csv) | One attempted route in one series per row. `ordinal` is a zero-based index within a cohort. `cluster` is an anonymous host or practice group. `planned`, `dispatched`, `ok` and `outcome` retain failures and coverage. |
| [conditions.json](../src/desktop_lab/data/conditions.json) | Model, precision, method, stage, available runtime and revision details for 41 series. Digests identify source configurations and cohorts without exposing them. |
| [pairs.json](../src/desktop_lab/data/pairs.json) | Comparison keys, arms and the planned paired range. A 16-route pair does not claim to cover a 136-route baseline. |
| [arena.json](../src/desktop_lab/data/arena.json) | Official episode scores and available timing or round details for the recorded trials. Use scores for fixed-duration episodes. |
| [vision.json](../src/desktop_lab/data/vision.json) | Six aggregate image evaluations. Localization or rejection success does not imply an input event occurred. |
| [mtp.json](../src/desktop_lab/data/mtp.json) | Image question outcomes, reported before/after deltas for the two arms and phase-level MTP counts, including warm-up traffic. |
| [checks.sha256](../src/desktop_lab/data/checks.sha256) | Digests of the six files above. [The reader](../src/desktop_lab/evidence.py) also pins the index. Checks detect local changes. They do not independently certify historical execution. |

`ready_ms_by_step` contains one value per **planned** step, separated by `|`. A dash indicates that the record has no correct input at that step. Compare its position against `dispatched` to distinguish an incorrect sent input from an unsent one. `total_ms` is the entire attempt, including failed attempts. `first_chunk_ms` and `first_stream_ms` time model streaming when available. Neither is the first correct click. `final_review_ms` is the recorded final verification time where available. Blank values are unknown. Read [clock definitions](MEASUREMENT.md) before calculating a ratio.

<a id="reader"></a>

## 4. Click the bundled reader on a CPU

**Windows PowerShell** 使用源码和已安装的 Chromium 浏览器。下例用系统 Edge 程序启动一个独立的无头会话。路径由系统安装位置决定。也可以直接使用 Playwright 的 Chromium。

```powershell
python -m venv .venv-reader
$reader = (Resolve-Path .\.venv-reader\Scripts\python.exe).Path
& $reader -m pip install -r gpu/requirements-reader.txt
$env:SKY_CHROME = Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'
$env:SKY_DIRECT_CAPTURE = '0'
& $reader gpu/start.py --no-model --self-test
& $reader gpu/start.py --no-model --once '点「阅读设置」然后点「大号字体」然后点「夜间模式」'
& $reader gpu/start.py --no-model --cli
```

**With Playwright Chromium** in a new environment on a compatible system, leave `SKY_CHROME` unset. The browser installation step may download a browser. Skip that step if you already have a compatible one and pass its executable as `--chrome`.

```bash
python -m pip install -r gpu/requirements-reader.txt
python -m playwright install chromium
python gpu/start.py --no-model --self-test
python gpu/start.py --no-model --once 'Click "阅读设置" then click "大号字体" then click "夜间模式"'
```

The reader page is served directly from [reader.html](../gpu/reader.html) through local request interception. The controller clicks exact visible labels within a temporary browser, with GPU rendering disabled. It never attaches to an existing profile. The fixture checks event receipts and independently reads back the selected font and theme. It rejects a missing button and a compound unsupported command, then stops after the first receipt on a different two-step request. `--once` prints JSON with per-step evidence. Unsupported instructions return a nonzero status. In `--cli`, type `/home` to reset and `/quit` to exit.

这条路径在真实网页控件上触发受信任的浏览器输入事件。它依赖原文匹配，不能证明纯视觉识别能力或 VLM 延迟。不要为本例添加外部网址、个人浏览器资料或模型参数。

## 5. Run the optional desktop tests

These tests use a separate environment. Avoid combining the Linux UI requirements, Windows test requirements and model environment. For a CPU-only run set `CUDA_VISIBLE_DEVICES` to the empty string. Configure `SKY_CHROME` to the path of a compatible browser to include the optional browser tests. They use synthetic pages and a temporary headless profile. The optional [upstream integration test](../gpu/tests/test_upstream_reader.py) uses the bundled subset of [MiniSkydive 19013b5](https://github.com/MiG-NJU/MiniSkydive/tree/19013b5915ab38c379f2b08d48a160fa17e654bd) in `src/flashdive/_upstream`. It uses the real runtime, browser and receipts. It matches visible labels and scripts only the review response, including rejection and stopping. This test is excluded from the performance tables.

```powershell
& $reader -m pip install -r gpu/requirements-test.txt
& $reader -m pip check
$env:PYTHONPATH = (Resolve-Path gpu).Path
if (Test-Path src/flashdive/_upstream) { $env:SKY_MINISKYDIVE = (Resolve-Path src/flashdive/_upstream).Path }
$env:CUDA_VISIBLE_DEVICES = ''
& $reader -m pytest gpu/tests -q -rs -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function
```

On Unix, optionally set `export SKY_MINISKYDIVE="$PWD/src/flashdive/_upstream"` for that checkout, then use `PYTHONPATH="$PWD/gpu" CUDA_VISIBLE_DEVICES="" python -m pytest gpu/tests -q -rs -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function` after installing the same test requirements. If a shared temporary pytest directory is inaccessible, choose a new, empty location for this test session. Do not point `--basetemp` at a directory containing other files. The test runner clears that directory.

| Local review, Windows x64, Python 3.12.16 | Outcome |
|---|---|
| Wheel installed without an index in a clean environment | Imports from site-packages, `pip check` passed. Historical tools use the standard library. New measurements require the bench extra. |
| CPU tests | 34 passed with pytest and the benchmark dependencies. Covered file integrity, denominators, simulation, counters, holdout and time accounting. |
| Evidence | 34 pairs checked. Ledger and standalone preview regenerated byte for byte. Six image groups and ten Arena episodes available. |
| Optional reader | Installed from local wheels in a second environment. Verified three events, selected settings, two refusals and early stop. Invoked `--once` for an accepted request and an invalid target. |
| Optional desktop tests | 438 passed with the bundled runtime, 7 skips including one module. The skips were the model shape module, four native motion cases needing a compiled library and two Linux shared-memory cases. |
| Repackaged Linux inference | Pending. No Windows GPU or new paid inference was used for these checks. |

The desktop step times printed by the no-model reader cover **label-assisted interaction**. Do not add them to the VLM results. For GPU setup, use [the model guide](../gpu/README.md). [Research scripts](../experiments/README.md) include separate configuration for [native MTP](../experiments/mtp/README.md), training and optional acceleration.

Run `python -m pytest tests -q` with [test dependencies](../gpu/requirements-test.txt) for the full CPU suite including the benchmark. The standard-library command above covers the historical tools only.

## 6. What a new run would need

Keep a run ID, immutable model revision and precision, software versions, device, prompt and decoding options, viewport, task manifest and per-action timestamps. Use the same adapter, safety checks and task order on each side, alternate order where feasible and time only one arm at once. Include failures, unserved steps and the complete final review. Compare an unchanged upstream protocol and a matched-step control separately. Never substitute published latency numbers for a missing paired baseline.

网页快照、模型权重、训练数据、浏览器资料、屏幕与原始日志均不属于公开包。历史页面与训练特征未附，暂时无法用这个仓库逐次重放全部历史推理或复训出同一批头部权重。采用新页面时需另建数据集和基线。固定时长的 Arena 按官方分数与及时响应报告。详见[许可与数据边界](THIRD_PARTY.md)。
