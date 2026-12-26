![FlashDive 桌面智能体推理加速研究](assets/logo.svg)

[English](README.md) · [安装与实测](docs/BENCHMARK.md) · [11 步探索回顾](docs/JOURNEY.zh-CN.md) · [研究导航](docs/research/README.md) · [全部结果](docs/RESULTS.md) · [路线图](ROADMAP.md) · [参与贡献](CONTRIBUTING.md)

**FlashDive 是一个基于 [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) 构建的高性能桌面智能体框架。** 我们通过视觉感知优化、动作生成加速和异步推理调度，探索实时桌面交互的性能极限。

本地对照的两组都运行 MiniSkydive 的动作循环，使用相同的识别模型、任务和点击检查。你可以分别调整点击后的等待时间，或在图像输入完全相同时复用识别结果，看看这两项改动各自能缩短多少点击延迟和含复核的整任务耗时。

**研究预览版 0.2.0**。本地对照只用 CPU 就能运行，无需私有权重。更大范围的桌面实验另有 Linux 客户端。

## 先看一次真实运行

[![公开 Qwen 模型在 CPU 上的实机录像。左侧原版已输入两位，右侧 FlashDive 已完成三位数字并通过复核。](assets/demo/qwen.png)](assets/demo/qwen.mp4)

[Qwen3-VL-2B 固定布局 · 21.5 秒](assets/demo/qwen.mp4) · [Ridge-6 按键换位 · 3.8 秒](assets/demo/shift.mp4) · [录制方法与时间口径](assets/demo/README.md)

两段视频都在独立 Chromium 页面真实点击。左右两组分别录制，按指令起点对齐，计时包含录制开销。若 GitHub 没有内嵌播放，可下载 MP4 查看。

## 在自己的机器上跑一遍

使用 Python 3.12，在全新虚拟环境中进入源码根目录。Windows 会优先查找 Edge 或 Chrome。若没有兼容浏览器，装好依赖后执行 `python -m playwright install chromium`。

```bash
python -m pip install ".[bench,video]"
python -m flashdive doctor
python -m flashdive
```

最后一条命令会在隔离浏览器中运行六对任务。默认的 **Ridge-6 是小型数字分类器**，使用现场生成的字形训练。无需 API 密钥，不读取你的桌面。输出包含任务完成数、误点、未执行、首击、各步和整任务耗时。

| 想验证什么 | 命令 |
|---|---|
| 分别测量等待与视觉复用的贡献 | `python -m flashdive bench --pairs 12 --ablate --output trial` |
| 无需加载模型，直接复算已有的 CPU 数据 | `python -m flashdive report benchmarks/qwen` |
| 录制一组按键换位的实机对比 | `python -m flashdive record --shift --output clip` |
| [装好模型依赖](docs/BENCHMARK.md)后运行公开视觉语言模型 | `python -m flashdive bench --model qwen2 --download --pairs 2` |

输出目录需使用新名称。最后一条命令首次下载约 4.26 GB 的公开权重。另见[常用示例](examples/README.md)与支持受限中文指令的 [Linux 桌面助手](gpu/README.md)。

## 两组具体差在哪里？

![每次动作都采集新截图。像素一致时可复用识别，页面响应后可省去额外 180 毫秒等待。最终回执始终重新识别。](assets/architecture.svg)

- **确认页面响应再继续。** 两组都等待浏览器确认真实点击，再等两个动画帧。FlashDive 省去此后额外的 180 毫秒。这里依赖测试页面提供的就绪信号。
- **完全相同才复用。** 模型需要从六个已知区域的像素读出数字。任一输入区域变化，就重新识别整批按键。任务之间不共享结果。
- **每次操作都要核验。** 点击前检查页面版本和落点，最后从新截图重新读出三个回执数字。拒点、漏点和复核失败都计入结果。

按键区域和目标顺序已知。该测试可以隔离等待与重复推理的开销，不能证明开放桌面的规划、陌生界面定位或动态追踪能力。

## Windows CPU 实测

![Ridge-6 的 12 对任务整任务快 3.31 倍，Qwen 的 2 对任务快 1.78 倍，计时包括复核。](assets/performance.svg)

Ridge-6 的整任务收益几乎都来自减少等待。公开 Qwen 模型的首击从 **4.87 秒变为 4.85 秒**。固定布局省两次前向，快 2.35 倍。换位后只省一次，快 1.44 倍。两组都完成了所有样本，Qwen 仅两题，无法据此判断长尾延迟和泛化能力。

[复算图表](benchmarks/README.md) · [P50/P95、失败和机器配置](docs/LOCAL.md) · [指标计算代码](src/flashdive/metrics.py)

## 历史 GPU 实验

单张 RTX 6000D，GUI-Owl-1.5 Instruct，BF16。每行两边使用同一基座和同一批任务。完成数保留所有尝试。速度取**共同成功**任务的整程中位耗时之比，包含复核。不同对照的样本有重叠。

| 对照条件 | 完成数 / 总数 | 共同完成 | 整任务 P50 | 加速 |
|---|---:|---:|---:|---:|
| 4B · 五步练习 | 7 → 8 / 8 | 7 | 7.37 → 1.77 秒 | 4.16× |
| 8B · 方形网页，整套方案 | 31 → 83 / 136 | 30 | 6.72 → 2.11 秒 | **3.19×** |
| 8B · 宽屏网页，拆步一致 | 110 → 111 / 136 | 106 | 5.24 → 2.32 秒 | **2.26×** |
| 8B · 方形网页，拆步和图像预算一致，完整解码对比提前提出候选 | 80 → 83 / 136 | 79 | 2.65 → 2.38 秒 | **1.11×** |
| 32B · 方形网页试点 | 8 → 13 / 16 | 8 | 11.46 → 3.50 秒 | 3.28× |

3.19× 包含拆步、图像处理和执行链的共同变化。549 个计划步骤中，226 步在 200 毫秒内点对。可见文字、几何和回执参与核验。消费级显卡上的通用任务能否稳定提速三倍仍待验证。仓库未附历史训练头与页面快照，提供[数据复算](docs/REPRODUCE.md)、[详细计时口径](docs/MEASUREMENT.md)及[复训边界](docs/TRAINING.md)。

## 深入阅读

- [技术报告](docs/technical-report.md) · [优化历史](docs/research/optimization-history.md) · [消融实验](docs/research/ablation-studies.md) · [失败与退步](docs/research/negative-results.md)
- [完整 30 项探索](docs/EXPERIMENTS.md) · [架构与安全边界](docs/ARCHITECTURE.md) · [实验代码](experiments/README.md)
- [路线图](ROADMAP.md) · [贡献指南](CONTRIBUTING.md) · [引用信息](CITATION.cff) · [许可](LICENSE) · [第三方声明](docs/THIRD_PARTY.md)

仅在有授权的隔离环境中运行，控制面板只绑定本机。

## 致谢

感谢 [MiG-NJU 的 MiniSkydive 团队](https://github.com/MiG-NJU/MiniSkydive) 提供智能体运行时和动作循环。FlashDive 收录了上游[版本 19013b5](https://github.com/MiG-NJU/MiniSkydive/tree/19013b5915ab38c379f2b08d48a160fa17e654bd) 的部分运行时代码，保留原样，遵循 [Apache 2.0 许可](src/flashdive/_upstream/LICENSE)。来源与署名见 [NOTICE](NOTICE)。
