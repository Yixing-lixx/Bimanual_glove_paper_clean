# 当前进展

**更新于 2026-12-07。**

## 一句话状态

仓库刚建立：只有文档骨架和方法详述基线，还没有代码。下一步是和用户逐步确认 docs/steps.md 的 S0 起各步。

## 基线

- 旧仓库：`Yixing-lixx/Bimnual_rehab_softglove`，提交 `a7bbdc8`。
- 方法详述：`docs/方法详述(可复现).md` 复制自旧仓库（2026-11-03 定稿版）。
- 旧版结果（只作对照，不作为本仓库结果）：旧仓库 `analysis/out/paper_pipeline/target_thumb_fingers/final/medians.csv`，见方法详述 6.3。

## 下一步

1. 确认 S0、S1：视频放在哪里、关键点提取的环境与参数。
2. 确认 S2 中 C01 的具体规则。

## 未决问题

- 原始视频是否放进本仓库（旧仓库约 505 MB 已入库），还是只写路径。
- 论文范围是否包含：只用 c 手的消融、Transformer、部署 / 控制台部分。
- 运行环境：旧结果用 Python 3.12 + Windows + CUDA 12.1 torch；clean 版在哪台机器上跑。
