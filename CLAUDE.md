# CLAUDE.md：双手康复软体手套论文 · Clean 复现版

Claude Code 每次启动都会读这个文件。开始任何工作前，还要读：

1. [docs/steps.md](docs/steps.md)：复现步骤清单与每一步的确认状态（**只做已确认的步骤**）
2. [docs/decisions.md](docs/decisions.md)：本仓库的决策，尤其是相对旧方法的改动（C01…）
3. [docs/context.md](docs/context.md)：当前进展、下一步、未决问题
4. [docs/tasks.md](docs/tasks.md)：交接队列。chat 里确认过的任务写在这里，Claude Code 按顺序执行；条目里标「待用户确认」的点先问用户

方法以 [docs/方法详述(可复现).md](docs/方法详述(可复现).md) 为准。它是从旧仓库复制的基线，开头列出了被 decisions.md 改动的章节；这些章节在对应步骤确认时逐节改写，改写前以 decisions.md 为准。之后的新改动在同一提交里同步修改该文件。

## 0 工作规则（用户要求，必须遵守）

- **这是一个干净的重做。** 旧仓库 `Yixing-lixx/Bimnual_rehab_softglove`（基线提交 `a7bbdc8`）只作参照：可以照抄其中的功能，或按方法详述重写，但**不能 import 旧仓库的任何模块，旧的缓存、关键点和结果文件也不能进入流程**。唯一沿用的输入是原始视频。旧结果只能在核对脚本里读来对照，输出写到对照报告里。
- **一步一步来。** 按 docs/steps.md 的顺序做。每一步在开始写代码前，先和用户确认输入、输出、参数和与旧方法的差异；状态改为「已确认」后才能实现。
- **相对旧方法的任何改动都写进 decisions.md**（编号 C01、C02…，标题写成「Cxx · 缩写 · 一句话」，缩写表和索引在 decisions.md 开头，新条目同时加进索引），写四项：决定、原因、日期、依据。推翻旧条目时标为「已废弃 → Cxx」，不删除。
- **git 是唯一的事实来源。** 结论、决策、进展都写进仓库文档；没提交、没推送的等于不存在。
- **代码和文档在同一个提交里更新**（steps / decisions / context / 方法详述）。
- **数字必须来自本仓库实际运行的结果文件，并写明出处**。不引用旧仓库的数字作为结果，只能作为「与旧版对照」。
- **语言**：回复和文档用中文；代码注释和 docstring 用英文。
- **提交**：只有用户要求时才提交或推送。不提交数据、关键点、缓存和结果大文件（见 `.gitignore`）。

## 1 研究背景（与旧仓库相同）

偏瘫患者做双手任务时，患手戴气动软体手套。只看健侧手（c 手）全部关键点和患手（a 手）的腕，因果地估计 a 手此刻的张开程度（拇指–四指距离 y），用于比例控制手套。数据：10 名健康人（p1–p10），任务 `bp`（传递物体）、`cs`（拧瓶盖，p1 没有）。每组按哪只手当 c 分析两次，得到**单位**。

论文只有一个回归目标：a 手连续张开度 y；个体内模型（每个单位单独训练，留一试次），不考虑跨受试者泛化（Direct-LSTM 预训练除外）。

**论文范围（2026-12-07，见 decisions.md C02–C10）**：主比较是 {Direct, Staged-T, Staged-rel} × {Linear, GMR}；基线只有 Direct-GB 和 Direct-LSTM（不做 Transformer、Mirroring）；阶段只用 T 和 rel（不做 F1 / c / ca / a 分段和只用 c 手的消融）；结果里的分段比较只比 rel 与 T（C08）。论文当前的 Methods / Experiments 原文在 `docs/paper/methods_experiments.tex`，结构与写作原则在 `docs/paper/structure.md`，改流程或论文前先对照。

## 2 术语

沿用旧仓库 CLAUDE.md 第 2 节和方法详述开头的符号表：c / a 手、单位（`p3 bp c0`）、试次、y / ŷ、s、两手关系特征 𝐟_rel / 𝐳_rel、c 手姿态 𝐳_post、a 腕位置 𝐱_wr、状态 x_t = [𝐳_post, 𝐱_wr, 𝐳_rel]（加滞后与 EMA 共 72 维）、阶段定义 rel / T、Direct / Staged、模型名「结构-学习器」（如 `Staged-T-Linear`）、节奏扰动、评分掩码。F1、F2、z¹、z²、h、ω、c / ca / a 分段、Staged-f2、Transformer、Mirroring 是旧名字或已去掉的内容，只在旧仓库和 C01–C09 里出现（C10）。

**左右手（用户要求，C12）**：「左 / 右」一律指参与者的**解剖学**左右，从 S1 一直到在线控制台都一样。原始 MP4 里参与者面向相机，**画面左侧是解剖学右手**。关键点槽位 0 = 左手、1 = 右手。存储的坐标是镜像后画面的（与旧仓库一致），里面右手的 x 较大；MediaPipe 在镜像画面上的标签与解剖学相反（'Left' = 右手），只作原始数据，不要拿来当左右。旧仓库的槽位 0（'Left'）是解剖学右手，和旧结果对照时要换过来。

## 3 仓库结构（计划，随步骤确认后填充）

| 路径 | 内容 |
|---|---|
| `docs/` | steps、decisions、context、tasks（交接队列）、方法详述 |
| `docs/paper/` | 论文 Methods / Experiments 原文（tex）与结构原则 |
| `bgclean/` | 方法实现（Python 包，按步骤一个模块一个模块加） |
| `scripts/` | 每一步的运行入口，顶部 docstring 写 `Run:` 命令 |
| `data/` | 原始视频的位置说明与提取出的关键点（不入库） |
| `out/` | 运行结果（不入库） |
| `results/` | 入库的最终表格（csv + LaTeX）、统计和图（`results/figures/`），由 `scripts/s10_stats.py`、`s11_tables.py`、`s11_figures.py` 生成 |
| `tests/` | 单元测试（`python tests/test_<名字>.py`） |
| `glove_console/` | 在线控制台（C23，O1 起从旧仓库搬入，策略核心用 bgclean）；会话数据 `glove_sessions/` 不入库 |

## 4 代码约定

- **因果性**：任何运行时输入只能用当前和过去的帧；目标可以用零相位离线滤波。
- **折内拟合**：从数据估计的东西只用本折训练试次；唯一例外是每个单位用全部试次选一次阶段数 k。
- **可复现**：所有随机性显式给种子；每个脚本把实际使用的参数写进输出目录。
- **脚本格式**：模块顶部 docstring 写清做什么、输入输出、`Run:`；参数用 argparse 或配置文件，不硬编码路径。
