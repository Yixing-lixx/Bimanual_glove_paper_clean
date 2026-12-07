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

1. 确认 S0、S1。
2. 确认 S2 中 C01 的具体规则。

## 未决问题

- **72 维状态是否保留 c 手的 h(t)**：论文写 x = [h, ω, z²]，h 是 c 手 30 个静态量（关节角、屈曲和、腕位置、抓握开度、张开度、掌法向）的 PCA8；用户说回归「只用 F2」。若只用 F2，状态是 [ω, z²]（10 维 × 4 = 40 维）。
- **旧结果一（分段比较）是否全部去掉**：论文里已没有；在线追踪率是否还报告（用来解释 Staged-T 与 Staged-f2）。
- 论文 tex 里的 Mirroring 段落、「三个参考基线」、285 / 11–19 等数字，要按 C01、C02 改。
