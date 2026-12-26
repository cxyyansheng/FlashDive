# Local benchmark and capture · 从安装到实测

[English](../README.md) · [中文](../README.zh-CN.md) · [Training](TRAINING.md) · [Historical trials](EXPERIMENTS.md)

## Install in a new environment

Use a recent 64-bit Python 3.12 and a short checkout path. Start at the unpacked source root. Nothing in the standard benchmark reads your desktop, shell history or signed-in browser. The benchmark runs offline after installation. Only explicit model downloads need the model host.

```powershell
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install ".[bench,video]"
& $py -m pip check
& $py -m flashdive doctor
& $py -m flashdive bench --ablate --pairs 6 --output first
& $py -m flashdive report first
```

On Windows, replace `python` below with `& $py` when the environment is inactive. On Linux or macOS activate the environment first.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ".[bench,video]"
python -m pip check
python -m flashdive doctor
python -m flashdive
```

- 在无系统浏览器的机器上先运行 `python -m playwright install chromium`。Linux 缺系统库时按 [Playwright 安装指南](https://playwright.dev/python/docs/browsers) 配置依赖。Windows 优先识别 Edge 或 Chrome，其他系统在 PATH 上查找 chromium 或 google-chrome。用 `--browser` 传入兼容的可执行文件可覆盖选择。使用临时浏览器配置、离线页面和软件渲染。
- 已有本地 wheel 时，把 `".[bench,video]"` 换成 `"./flashdive-0.2.0-py3-none-any.whl[bench,video]"`。依赖和浏览器需另备。只做历史复算可用 `python -m pip install .`。预先装好依赖也可从仓库执行 `python run.py`。
- `doctor` 检查上游文件、导入、浏览器、指定模型与一次换位任务，包含三次输入和回读。安装后改源码需要重新安装，或用 `run.py` 运行工作区版。输出目录必须是新目录。Ctrl+C 中止，临时浏览器随上下文退出。未写完的配对没有认证结果。
- Ridge 使用合成字形训练，依赖浏览器字体。如识别失败，请检查浏览器是否有可用的无衬线字体。命令不会伪造识别结果或自动换用另一个模型。

## Real frozen VLM · 真实公开模型

Use a separate environment or extend the active one from the source root. Windows/Linux CPU example with Python 3.12 and the [PyTorch CPU index](https://pytorch.org/get-started/previous-versions/). Plan for a 4.26 GB Qwen checkpoint plus libraries, temporary downloads and at least 8.5 GB just for FP32 parameters. Allow additional working memory. Never run a large download on a metered link without checking the budget.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[bench,vlm,video]"
python -m pip check
python -m flashdive fetch --model qwen2
python -m flashdive doctor --model qwen2
python -m flashdive bench --model qwen2 --pairs 2 --output vlm-pair
python -m flashdive report vlm-pair
```

`fetch` uses an anonymous, revision-pinned snapshot. `--download` on the benchmark also allows that download. Alternatively, point `--model-dir` at an already downloaded checkpoint directory. Weights are loaded from safetensors, with remote code disabled. For Qwen the expected weight digest is `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0`. For `owl4` the loader checks config and shard presence. Verify the source separately. See [model sources](TRAINING.md).

CPU runs in FP32 with three torch threads by default. Specify `--threads` to adjust this. A user with a compatible GPU may install the matching PyTorch CUDA build and explicitly pass `--device cuda` for BF16. The CLI checks BF16 availability before moving the model. Neither this CUDA profile nor `owl4` has been validated in this release. The full [Linux desktop assistant](../gpu/README.md) uses a different environment and a different task protocol.

## What actually runs · 对照设计

1. A shared fixed adapter drives the [pinned MiniSkydive text runtime](../src/flashdive/runtime.py). It begins with the same task seed and fresh browser screenshot on both arms. The goal is an ordered list of three digits. The six button positions and receipt geometry are known. Only pixels reveal the digits. The baseline retains the upstream 180 ms post-action setting and always-on final reflection.
2. [Reader](../src/flashdive/models.py) takes the center 96×96 pixels of each button from the JPEG, pads it to 128×128 to suppress border highlights and sends the six tiles as a batch. The VLM is configured for 128×128 tiles. It takes the unrestricted highest-probability next token for each tile. A missing or ambiguous target causes refusal. The synthetic classifier uses the same tiles. Both arms map unique labels to the same click protocol. The adapter supplies the completed-step count and the final done signal.
3. Each click goes through the upstream action loop, a page revision and hit-test check, an actual Chromium mouse event and an acknowledgment after two animation frames. The test page checks the digit and either stops or updates the receipt. Odd-index tasks change layout after the first click. If two different correct digits occupy the same slot across that change, the upstream cycle check can request early review. The shared adapter will continue once only with two trusted correct receipts, a confirmed revision, changed input and a fresh prediction. It records this as `intermediate_review`. The final model call independently reads three receipt tiles, then the shared adapter reports the verdict to the runtime.
4. The page knows its own answer for grading. Guards and acknowledgments are instrumented. There is no unrestricted navigation, free-form task planning, OS injection, voice input, full-screen grounding or dynamic tracking in this comparison. The shared adapter replaces the upstream model client, executor and frame provider. This isolates changes to waiting and repeated perception. A general desktop cannot assume two frames are a reliable readiness signal.

| Arm | Additional wait | Identical input reuse |
|---|---:|---|
| original | 180 ms | off |
| ready | 0 ms | off |
| reuse | 180 ms | on |
| flash | 0 ms | on |

The default pair is original and flash. `--ablate` runs all four. A cache entry is task-local, compares **all** normalized model-input RGB bytes and skips only a repeated localization. Any tile change triggers a complete new batch. The receipt is always read fresh. No lookup uses a stored answer, browser text or a prior task. This is exact batch reuse in a known region. Partial patch attention and cross-frame latent reuse remain research topics.

## How to read a result · 如何读数

- `run.json` records environment, model, revision, seed, warm-up status and the SHA-256 of `rows.jsonl`. Each row stores timings, input digests, predicted digits, events, refusal and review. `summary.json` separates fixed, shifted and combined results. `report` rebuilds the comparison from the manifest and rows. A checksum detects accidental edits. It is not an authenticity signature.
- 首次输入从页面开始计时到第一次正确浏览器事件。其余步骤从上一次事件到这次事件，包含前次回执和等待。`step_ms` 合并三步，不能等同于历史的画面到正确点击延迟。整任务由 Python 计时，从发起首屏捕获到运行时完成复核，包含采屏、动作、等待、回读和运行时开销，排除装载、一次预热、重置、录制后处理和关闭。浏览器和 Python 分别使用各自的单调时钟。
- 每个种子的不同组依次运行，按四个种子的周期改变先后。两组共同成功才进入速度配对。对每个候选单独核对任务、目标及四次模型输入摘要。速度倍数为基线 P50 除以候选 P50。P50/P95 以排序后的线性插值计算。两题的 P95 仅作样本描述。
- 所有尝试均保留。`wrong` 是错误输入，`missing` 是三步中未执行的数量，`correct<=200ms` 以所有计划步骤为分母。`all_elapsed` 包含提前失败的耗时。无共同成功不显示倍数。默认每个任务超时 180 秒，底层正在执行的模型前向可能继续到返回。安装、运行时异常或中断导致记录不齐时拒绝复算，不得挑选残缺结果。
- 退出码 0 表示命令成功，测速至少有一对共同成功。1 表示预检任务失败或没有共同成功，2 表示配置或运行异常，130 表示手动停止。仍需查看失败、误点和成功率。

## Record both runs · 实机录制

```bash
python -m flashdive record --shift --seed 2026 --output clip
python -m flashdive record --model qwen2 --seed 2026 --output clip-vlm
```

[Capture](../src/flashdive/video.py) 只录制自制面板。先后运行两组并按浏览器起始时间对齐，CDP 帧时间戳决定每帧的显示时长。左侧原版循环，右侧 FlashDive，1 倍速。开头保留 1 秒、末尾至少 2 秒，提前结束的一侧停留在实际终态。失败也照实显示。`capture.json` 记录源帧时间，`comparison.mp4` 为 1280×800、24 fps、无声。需要带 libx264 的 FFmpeg，`[video]` 提供 imageio-ffmpeg。录制有额外开销，正式测速单独运行 `bench`。视频演示的模型、任务和设备以画面与同目录的清单为准。
