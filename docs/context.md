# 当前进展

**更新于 2026-12-08。**

## 一句话状态

S0 已在用户本机跑完并核对（2026-12-08，T1）：286 个视频、41 312 帧，与会话环境的结果和旧关键点文件的逐视频帧数一致。下一步是 T2（S1 关键点提取），先定 C11。

## 基线

- 旧仓库：`Yixing-lixx/Bimnual_rehab_softglove`，提交 `a7bbdc8`。
- 方法详述：`docs/方法详述(可复现).md` 复制自旧仓库（2026-11-03 定稿版）。被 C02–C07 改动的章节在各步确认时逐节改写。
- 论文：`docs/paper/methods_experiments.tex`（用户 2026-12-07 提供），结构原则见 `docs/paper/structure.md`。
- 旧版结果只作对照：旧仓库 `analysis/out/paper_pipeline/target_thumb_fingers/final/medians.csv`。

## 运行环境

- 用户本机跑 Claude Code。原始视频复制在本仓库 `data/videos/`（不入库），`BG_VIDEO_ROOT` 指向它；代码里不写死路径。
- 本地环境（2026-12-08）：uv 的 CPython 3.12.12，`.venv`；torch 2.5.1+cu121（RTX 4050 Laptop）；其余版本见 `requirements.txt`。
- **OpenCV 按旧环境实际版本（2026-12-08，用户确认）**：旧仓库 requirements 写 `opencv-python==4.13.0.92`，但 mediapipe 1.0.1 依赖不限版本的 `opencv-contrib-python`，两者装进同一个 `cv2` 文件夹，旧 `.venv` 实际加载的是 cv2 5.0.0（`opencv-contrib-python 5.0.0.93`），旧结果是在它下面跑的。本仓库 requirements 改为只装 `opencv-contrib-python==5.0.0.93`。这是与旧环境对齐，不是方法改动，不编 C 号。

## 下一步

分工：chat 里讨论确认，写进 `docs/tasks.md`；本地 Claude Code 按 tasks.md 执行。

1. ~~T1：在本地跑 S0~~（2026-12-08 完成）。
2. T2：S1 关键点提取（先定 C11：旧左右手分配的两处问题照旧还是修正）。
3. 之后确认 S2 中 C01 的具体规则。

## 未决问题

- **三块输入的命名（S5 确认）**：c 手姿态、a 腕位置、F2 关系特征，以及 F1 去掉后 F2 是否改名。不用 h、ω、w。
- **分段比较（C08）的指标**：f2 与 T 的 AMI、η²（y）、在线追踪率中保留哪些，S9 时确认。
- 论文 tex 里的 Mirroring 段落、「三个参考基线」、285 / 11–19 等数字，要按 C01、C02 改（用户已同意之后删 Mirroring）。
