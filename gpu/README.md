# 隔离桌面助手 · Optional Linux desktop

[Home](../README.md) · [中文首页](../README.zh-CN.md) · [Architecture](../docs/ARCHITECTURE.md) · [Research code](../experiments/README.md)

This directory is separate from the CPU wheel. The desktop process can run the reader without a model. The full visual path needs a local checkpoint, a compatible NVIDIA Linux system and a pinned upstream checkout. Only run on a disposable, authorized desktop, as an unprivileged user. The historical test platform was Ubuntu 22.04, Python 3.12, one RTX 6000D. The relocated layout has not yet been exercised end to end on Linux.

**Windows CPU 快速验证**　无需安装下述 Linux 依赖。按[阅读器自检](../docs/REPRODUCE.md#reader)准备 Playwright 和独立的 Chromium 浏览器。`--no-model` 只用原文匹配。另有[上游运行时集成测试](tests/test_upstream_reader.py)，它在本地固定版本中模拟复核模型的回答，实际检查点击、拒绝完成和中断。

## 1　准备环境

从仓库根目录执行。建议使用无登录状态的独立 Linux 环境。不要连接私人桌面、共享持久化浏览器资料或将面板转发到公网。安装软件包可能访问官方包仓库，模型由使用者另行取得。

- 系统需 Bash、C 编译器、X11 和 libjpeg 开发文件、中文字体、Chromium 运行库、Xvfb、xauth、D-Bus、AT-SPI 和 GTK 3。原生应用演示还使用 mate-calc、Mousepad、Gucharmap、Xarchiver 和 Engrampa。仅验证离线阅读器可以先跳过这五个程序。
- 仓库自带 [MiniSkydive 19013b5](https://github.com/MiG-NJU/MiniSkydive/tree/19013b5915ab38c379f2b08d48a160fa17e654bd) 所需的运行时子集。默认使用 `src/flashdive/_upstream`，无需另行克隆。
- 在 `models/GUI-Owl-1.5-8B-Instruct` 准备完整 [8B 模型](https://huggingface.co/mPLUG/GUI-Owl-1.5-8B-Instruct)，包含分词器、配置、处理器和所有权重分片。4B、32B 目录名按实际尺寸修改。使用其他位置时设置绝对路径，早停版本要求目录名与模型名一致。

```bash
python3.12 -m venv .venv-ui
python3.12 -m venv .venv-model
export SKY_CLIENT="$PWD/.venv-ui/bin/python"
export SKY_PYTHON="$PWD/.venv-model/bin/python"
export SKY_MODEL="$PWD/models/GUI-Owl-1.5-8B-Instruct"
export SKY_MINISKYDIVE="$PWD/src/flashdive/_upstream"
"$SKY_CLIENT" -m pip install -r gpu/requirements-ui.txt
"$SKY_CLIENT" -m playwright install chromium
"$SKY_PYTHON" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
"$SKY_PYTHON" -m pip install -r gpu/requirements-model.txt
bash gpu/build.sh
```

UI 和模型进程的 NumPy 版本不同，应分环境安装。模型环境需要适配的 CUDA 12.8 版 PyTorch 与 Triton。依赖文件是原运行环境的版本记录。未在新 Linux 环境验证各平台均能解析这些精确版本。vLLM 原版基线和 Qwen MTP 使用另一套服务环境，不能直接装入推理进程环境。

## 2　从最小入口开始

```bash
bash gpu/start.sh --no-model --self-test
bash gpu/launch.sh 8 --check --mini-live
bash gpu/launch.sh 8 --mini-live --once '点「阅读设置」然后点「大号字体」然后点「夜间模式」'
bash gpu/launch.sh 8 --stream
```

1. 第一条只用 UI 环境，在隔离阅读器里检查三步、拒绝和第一步后的停止。它不加载权重。`--check` 会检查完整环境，缺少非必需原生应用也会给出失败状态。单独用 `"$SKY_CLIENT" gpu/checkpoint.py 8 "$SKY_MODEL"` 检查尺寸与分片存在性。此项不校验基础权重的发布方哈希。
2. `--once` 在终端执行一个受限指令。成功结果含 `"state": "已完成"`。模型拒绝或证据不足会返回非零退出码。程序可能要求逐步确认。要继续输入，可换为 `--mini-live --cli`，用 `/home` 返回首页、`/quit` 退出。
3. 面板地址只在本地终端显示。地址中的会话片段相当于临时控制凭证，不要转发、录屏或粘贴进问题报告。选择 **MiniSkydive · 看图定位与模型复核**，输入上面的示例。默认面板先预热运行时，需要选择视觉模式才会走模型定位。**控件定位与模型复核**会用原文找控件，请将两种路径的耗时分开。
4. 执行中按 **Esc** 或点击“停止”。看到已停止后再重试。连续采屏模式也支持改令。检查步骤回执和最终复核。点击“退出助手”或在终端按 Ctrl+C，关闭助手进程和它创建的窗口。不会替使用者关闭主机。
5. 若要测试本机，单独执行 `bash gpu/launch.sh 8 --verify-device`。这会运行真实模型、阅读器和练习窗口。它不重建 136 条历史路线，也不等同于原版 V 基线。

## 3　选择模型和可选增量

| 启动参数 | 需要 | 用途 |
|---|---|---|
| `4`、`8`、`32` | 对应基座，常规路径不要求训练头 | 8B 默认 JSON 提示，32B 用短坐标提示。切换前更新或取消 `SKY_MODEL`，一次只运行一个模型 |
| `8-last` | 8B | 仅在受限流程增加复看与历史配置 |
| `8-fast` | 8B、层 25 和草稿头的四件套 | 优先使用单候选，通过核验才执行。原面板实测路径 |
| `8-three` | 与 `8-fast` 相同 | 研究选项，三个候选分别过核验。整理版只验证了模拟回执 |
| `32-fast` | 32B、层 53 和草稿头的四件套 | 网页有小样本数据，面板完整启动未验收 |

未捆绑、自动下载或公开训练权重。若有权访问原匹配文件，在仓库外的一个目录中准备 `heads.json`、`trees.json`、`head128.safetensors` 以及 `cut25.safetensors` 或 `cut53.safetensors`。下面的 `BUNDLE` 由使用者指向该目录。

```bash
"$SKY_CLIENT" experiments/stage_heads.py --size 8 --from-dir "$BUNDLE"
"$SKY_CLIENT" experiments/stage_heads.py --size 8 --from-dir "$BUNDLE" --apply
bash gpu/launch.sh 8-fast --stream
```

第一条只校验，第二条才写入已忽略的 `gpu/generated/pointer8` 和 `gpu/generated/new8`，同名不同内容会被拒绝。32B 用数字 32 和 `32-fast`。启动器复核 SHA-256。缺少原始增量就使用普通版。普通版会自动发现匹配目录中的草稿文件，`SKY_PROPOSAL="" bash gpu/launch.sh 8 --stream` 可显式禁用草稿。自训新头的摘要一般不同，请在独立实验中评估，不要伪造历史校验值。

## 操作边界

- 内置阅读器为本地示例。预设文档模式可能访问公开网站。图片输入只使用获授权且已遮蔽敏感内容的文件。原生应用运行在独立 X11 会话，隔离窗口不能替代虚拟机或操作系统权限控制。
- `--stream` 使用最近帧和协作取消。`SKY_COMMIT_RECHECK=1` 可附加一次提交前的控件快照检查。任何模式下，已完成的动作都不会因停止被撤销。
- 语音为研究功能，默认关闭。`--voice` 需要额外的 sherpa-onnx 和已授权的离线识别模型，未随包发布。手动确认识别文字后才执行。紧急停止使用 Esc。
- 项目不保存音频。用户自行保留的诊断输出可能包含输入文字和窗口内容，不能直接公开。停止进程不会停止外部服务计费。
- 历史计时见[公开表](../docs/RESULTS.md)。普通入口没有复现基线 V 的 vLLM 环境，不能把普通入口与 `8-fast` 相除替代论文口径。
