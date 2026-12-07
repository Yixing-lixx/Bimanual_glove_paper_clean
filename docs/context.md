# 当前进展

**更新于 2026-12-07。**

## 一句话状态

仓库已建立：文档骨架、方法详述基线、论文当前的 Methods / Experiments（`docs/paper/`）和论文范围改动（C01–C07）。还没有代码。下一步是逐步确认 docs/steps.md 的 S0 起各步。

## 基线

- 旧仓库：`Yixing-lixx/Bimnual_rehab_softglove`，提交 `a7bbdc8`。
- 方法详述：`docs/方法详述(可复现).md` 复制自旧仓库（2026-11-03 定稿版）。被 C02–C07 改动的章节在各步确认时逐节改写。
- 论文：`docs/paper/methods_experiments.tex`（用户 2026-12-07 提供），结构原则见 `docs/paper/structure.md`。
- 旧版结果只作对照：旧仓库 `analysis/out/paper_pipeline/target_thumb_fingers/final/medians.csv`。

## 运行环境

- 用户把原始视频复制到本地另一个文件夹，Claude Code 在那台机器上跑。视频根目录用配置或环境变量指定，不写死路径，不入库。

## 下一步

分工：chat 里讨论确认，写进 `docs/tasks.md`；本地 Claude Code 按 tasks.md 执行。

1. T1：在本地跑 S0。
2. T2：S1 关键点提取（先定 C11：旧左右手分配的两处问题照旧还是修正）。
3. 之后确认 S2 中 C01 的具体规则。

## 未决问题

- **三块输入的命名（S5 确认）**：c 手姿态、a 腕位置、F2 关系特征，以及 F1 去掉后 F2 是否改名。不用 h、ω、w。
- **分段比较（C08）的指标**：f2 与 T 的 AMI、η²（y）、在线追踪率中保留哪些，S9 时确认。
- 论文 tex 里的 Mirroring 段落、「三个参考基线」、285 / 11–19 等数字，要按 C01、C02 改（用户已同意之后删 Mirroring）。
