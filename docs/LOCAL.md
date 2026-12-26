# FlashDive 0.2.0 · 本地验收 / Local validation

[Reproduce](BENCHMARK.md) · [Training](TRAINING.md) · [Historical GPU results](RESULTS.md) · [中文技术回顾](JOURNEY.zh-CN.md)

The comparison uses a constrained three-click keypad and one final visual read. It measures a shared task adapter around the actual upstream text runtime. A real VLM reads tiles in the Qwen experiment. A trained linear classifier reads them in the Ridge experiment. Both know the layout geometry. The user goal and ordered steps are provided explicitly. Neither result establishes open-desktop performance or reproduces the historical 8B/32B systems.

## Windows CPU, one model per comparison

Windows x64, AMD64 Family 26 Model 68, CPython 3.12.16, Chromium 159.0.4402.78, Playwright 1.66.1, NumPy 2.5.5 and Pillow 13.0.0. Warm-up excluded. Seeds start at 2026. Alternating fixed and shifted layouts. Times in ms, P50/P95. Each table row compares original → flash. See the [definitions](BENCHMARK.md) for clocks and denominators.

| Reader | Verified tasks | First event | Correct steps | Task with review | Task speed | Timely / planned |
|---|---|---|---|---|---:|---|
| Ridge-6 | 12/12 → 12/12 | 33.05/33.47 → 32.75/34.74 | 247.75/252.28 → 64.50/67.33 | 789.60/792.40 → 238.50/239.84 | 3.31× | 12/36 → 36/36 |
| Qwen3-VL-2B | 2/2 → 2/2 | 4869/4891 → 4854/4888 | 5077/5145 → 2441/4912 | 17985/18016 → 10091/12294 | 1.78× | 0/6 → 3/6 |

Both arms had zero wrong clicks and zero missing steps on these samples. The figures are smoke tests. They cannot establish 99% accuracy, a two-percentage-point noninferiority margin or GPU performance. P95 on two items has little predictive value. Timely steps include very fast repeats. Time to first click barely changed.

### What made it faster?

- **Ridge-6** 使用本机生成的 288 张训练图和 72 张独立检查图。新环境训练后重新加载同一份权重，留出集 72/72。四臂各 12 题都成功。原版额外等待 180 ms，整任务 P50 为 789.597。单去等待为 239.191，单复用为 788.784，两者合用为 238.495。总计复用 18 次。大部分收益来自等待。表中为修复后单独运行的对照。与回归测试重叠的早期试跑没有计入。
- **Qwen3-VL-2B-Instruct** 用公开权重、Windows PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu、Transformers 4.57.6、FP32、3 个推理线程、128×128 输入。固定题 17949→7643，复用两次。换位题 18020→12539，复用一次。最终回执独立推理。输入摘要在每组成功配对内一致。录制另跑，未混入上表。
- **独立的初筛** 通过本机 WSL CPU 子进程调用同一公开模型，使用 Transformers 5.12.1、PyTorch 2.11.0、FP32 和模型默认图像预处理。四臂各 2/2，整任务 P50 分别为原版 48003、仅去等待 46897、仅复用 27148、合用 27208。该试验包含跨进程传图，处理器尺寸、后端与系统也不同。不能据两组结果的差值单独推断缩放收益。此桥接脚本只用于本机诊断，交付入口直接调用模型。

## Regression and limits · 回归与限制

- 特殊用例 `--seed 30 --pairs 2` 中，第二题在换位后连续两个目标落在同一位置。上游按重复动作触发中途复核。初版适配器只接受最终复核，两组均以 `missing_evidence` 提前结束。保留两侧失败记录。修复后按两次可信回执、位置换版与重新识别判定是否允许继续。两组均完成 2/2。`doctor` 特意保留该换位用例。
- 预审时构建 wheel，逐文件核对上游子集，离线安装到全新虚拟环境。历史 34 组比较、1962 条任务记录、10 局 Arena 和 224/268 个接受词元可复算。另有 34 项 CPU 测试通过。可选桌面测试 438 项通过，7 项跳过，涉及模型环境、Linux 共享内存和本地编译库。详见[验收记录](REPRODUCE.md)。
- 本轮没有使用 GPU、在线账户或受保护的历史权重。未验证 `owl4`、CUDA、历史训练头的完整复训和 Linux GPU 桌面应用。没有历史 6000D 的可发布同题对照录像。本轮视频是新 CPU 实测。
