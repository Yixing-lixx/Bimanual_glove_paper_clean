# p/：作图与制表（只管可视化）

**更新于 2026-12-08（CT14-2；T14.a 已搬迁）。** 本文件夹只放论文的图和表怎么画、怎么排版：每张图 / 表画什么、读哪个数据文件、用什么编码和样式、输出到哪里。**不涉及任何统计或分析方法**：数值（R²、中位数、p 值等）由分析脚本算好写进数据文件，这里只读取、排版和绘制，不重新计算。方法与统计见 `docs/方法详述(可复现).md`。

结构（T14.a，2026-12-08）：

| 路径 | 内容 |
|---|---|
| `p/README.md` | 本文件：图表清单、数据来源、样式规范 |
| `p/style.py` | 全局样式：调色板、字体、尺寸、导出参数、模型和节奏的顺序与标签 |
| `p/figures.py` | 画图 A–F（离线）；O1–O3（在线）之后加 |
| `p/tables.py` | 表 1–5、附表 S1 的 LaTeX；表 4、附表 S1 的 csv |
| `p/figures/` | 图：`<名字>.pdf`、`.png`、`_data.csv`（画图实际用到的数据）、`params.json`（典型单位等选择规则的结果） |
| `p/tables/` | 表：`<名字>.csv`（显示用的数值）和 `.tex` |

运行：`python p/figures.py`、`python p/tables.py`（读 `out/`、`results/` 和 `p/tables/` 里的数值，只写 `p/figures/`、`p/tables/`）。

- 表 1–3 的 csv 由分析脚本写进 `p/tables/`：表 1 由 `scripts/s2_trials.py` 写，表 2 由 `scripts/s9_targets.py` 写，表 3 由 `scripts/s9_segmentation.py` 写。`p/tables.py` 只把它们排成 LaTeX。
- 表 4、附表 S1 是 `p/tables.py` 从 S7 的逐单位结果汇总的中位数和计数。
- 统计检验的结果留在 `results/`（`table5_stats.csv`、`seg_stats.csv`，由 `scripts/s10_stats.py` 写）；`p/tables.py` 只读，排版成 `p/tables/table5_stats.tex`。
- 图 F 的示例试次按「典型单位里 Staged-T-Linear 逐试次 R² 的中位试次」挑选。逐试次 R² 由 `p/figures.py` 从 S7 存的预测算出（`bgclean.evaluation.r2_rmse`），只用来挑这个试次，不作为结果报告。
- 路径常量在 `bgclean/config.py`：`RESULTS`、`TABLES`、`FIGURES`。

## 1 全局样式

- 尺寸：IEEE 单栏 3.5 in、双栏 7.16 in；字体 Segoe UI（无则 DejaVu Sans），正文 8 pt、刻度和图例 7 pt；pdf 内嵌字体（fonttype 42），png 300 dpi。
- 坐标轴：只留左、下两条轴，浅灰网格（#e7e7e7），轴线 #c2c2c2，文字 #191919 / #666666。
- 颜色（同一个量在所有图里颜色相同）：
  - 结构：Direct #257de0（蓝）、Staged-T #f47230（橙）、Staged-rel #00b894（青）
  - 基线：Direct-GB #666666 方块、Direct-LSTM #9c9c9c 菱形（中性灰，靠标记区分）
  - 阶段 1–5：单色蓝阶 #84b9f3、#519ced、#257de0、#1b64be、#0f4a96（序数，越后越深）
  - 左右手检查图（不进论文）：左手 #00b894、右手 #f47230
- 学习器用分栏或分组区分（Linear | GMR | 基线），不另加颜色。
- 节奏标签：Original、Global ×1.5、Local ×2.5、Pause 0.7 s。
- 任务名（CT14-3）：bp 显示为 BP（bottle passing），cs 显示为 BO（bottle opening）；单位写成 `P3-BP-cL`，试次写成 `P3-BP-01`，组写成 `P3-BP`（`p/style.py` 的 `task_label`、`unit_label`、`trial_label`、`group_label`）。图表的标题、表 1 的组名用显示名；数据 csv 和 `params.json` 保留内部的 `bp` / `cs`、`p3_bp_cL`，另加显示名列（`label`、`unit_label`、`task_label`、`typical_unit_label`、`example_trial_label`）。
- 模型顺序（所有图表一致）：Direct-Linear、Staged-T-Linear、Staged-rel-Linear、Direct-GMR、Staged-T-GMR、Staged-rel-GMR、Direct-GB、Direct-LSTM。
- 目标候选顺序：y、four-finger flex.、total bend、thumb–index、openness（CT11-2）；y 用 Direct 蓝，其余灰。
- 选择规则固定在代码里，不手选：典型单位 = 原始节奏 Direct-Linear R² 最接近 38 个单位中位数的单位；示例试次 = 典型单位里 Staged-T-Linear 逐试次 R² 的中位试次。结果写进 `params.json`。

## 2 离线图

| 图 | 论文位置 | 面板与编码 | 数据来源 |
|---|---|---|---|
| A 目标 | 方法：回归目标 | (a) 典型单位全部试次的 y，横轴线性归一化时间；(b) 同样的 y 映射到 DBA 模板轴，黑线为跨试次均值；(c)–(e) 5 个候选在 38 个单位上的一致性、粗糙度、噪声上限 R²_max（CT11-1d、CT11-2），每点一个单位，横线为中位数 | `out/s9/targets/aligned/`、`out/s9/targets/units.csv` |
| B 分段示例 | 结果一 | 典型单位每个试次一行：上色带 rel，下色带 T（阶段蓝阶），白边黑线为 y；横轴归一化时间。图内（T14.c）：第一行左边写 rel / T；右侧刻度条为 y（每行底到顶 = 本单位计分帧 y 的 1 %–99 % 分位）；图例写明色块、上下带、白线和断线的含义 | `out/s9/segmentation/labels/` |
| C 分段比较 | 结果一 | 左：38 个单位的 AMI(rel, T)（点 + 中位数，横向抖动，没有横轴）；右：在线追踪率 Staged-T（gate T）与 Staged-rel（gate rel）的配对点（灰线连同一单位，横线为中位数），右下角写追踪率的定义。CT12-2b 后不再画 η² | `out/s9/segmentation/units.csv` |
| D 主结果 | 结果三 | 原始节奏 8 个模型的 R²：单位点（抖动）+ 箱线，上方标中位数；按 Linear / GMR / 基线分组 | `out/s7/units.csv` |
| E 节奏稳健性 | 结果四 | 三栏（Linear、GMR、基线），横轴 4 种节奏，点为 R² 中位数、竖线为四分位距，同一模型连线 | `out/s7/units.csv` |
| F 示例预测 | 结果三、四 | (a) 示例试次原始节奏、(b) 暂停 0.7 s（三行都标出保持的帧，图内写 pause: frames held）：黑线 y，彩线 Linear 三个结构的 ŷ，灰虚线 Direct-LSTM；下面两行为 Staged-T、Staged-rel 门控的阶段后验 γ 的堆叠面积（行名写在行内，图底有阶段色阶图例和一句说明） | `out/s7/pred/`、`out/s8/` |

### 图 B、C、F 的英文图注草稿（T14.c；图注只补充，读图需要的说明都已画在图里）

- **Fig. B.** Offline phase labels of the typical unit (P3-BP-cL, k = 4), one row per demonstration trial over linearly normalised time. Upper band: rel, the ordered segmentation of the bimanual relation features; lower band: T, the equal-time split. The white line is the regression target y of the same trial (scale at the upper right, identical in every row); gaps are frames where hand a was not detected.
- **Fig. C.** Segmentation rel versus T over the 38 units. Left: agreement of the two labelings (adjusted mutual information). Right: online tracking rate, the share of frames in which the causal online phase estimate equals the offline label, for the gate of Staged-T and of Staged-rel; lines join the same unit, bars and numbers are medians.
- **Fig. F.** Held-out example trial (P3-BP-01) of the typical unit, (a) at the original tempo and (b) with a 0.7 s pause inserted (frames held). Top: target y and the online predictions ŷ of the Linear models and Direct-LSTM. Bottom: online phase posteriors of the Staged-T and Staged-rel gates (forward HMM), stacked so that each column sums to 1.

## 3 表

| 表 | 内容 | 数据来源（由分析脚本生成） |
|---|---|---|
| 1 数据（不进论文，CT14-4） | 每组：分析的试次数、时长中位 [范围]、左右手检出率；按 CT14-1 不列录制数 | `out/s2/` |
| 2 目标候选 | 5 个候选的一致性（中位、均值、最高的单位数、y 更高的单位数）、粗糙度、R²_max（38 个单位中位数）；不列模型 R²（CT11-1d）；小数 3 位，csv 存 6 位 | `out/s9/targets/units.csv` |
| 3 分段比较 | AMI(rel, T)、在线追踪率 rel / T 的中位数 [四分位]，rel 更高的单位数，k 的分布 | `out/s9/segmentation/units.csv` |
| 4 模型 | 8 个模型 × 4 种节奏的 R²、RMSE 中位数；原始节奏下 Staged 高于同学习器 Direct 的单位数 | `out/s7/units.csv` |
| 5 阶段对比的检验 | 只排版 `results/table5_stats.csv` 已算好的数（差值中位数、改善的人数和单位数、p、Holm p、效应量）；按 CT13-2 只有 R² 有 p 值 | `results/table5_stats.csv` |
| S1 每折设定 | k、保留的 𝐟_rel 列数、岭参数、GMR 分量数、Direct-LSTM 的 n\* 和轮数 | `out/s7/folds.csv`、`lstm_runs.csv` |

## 4 在线图表

在线结果的图表记为 PO（PO1 表 O2 延迟、PO2 手套表征、PO3 在线结果）。PO2 已做（2026-12-09）；PO1、PO3 之后再做。

| 图 / 表 | 论文位置 | 面板与编码 | 数据来源 |
|---|---|---|---|
| 图 O1 手套表征 | 实验：手套表征 | (a) 每个幅值一次测试（周期最多的，同样多取最早的）的第 2–4 个周期：灰虚线指令，蓝线实测（0–100 kPa 深蓝、0–50 kPa 中蓝，幅值是序数，用蓝阶）；(b) 一个周期：所有用到的周期的实测均值（线）和范围（带），灰虚线指令。两栏共用 kPa 纵轴。运行 `python p/figures.py O1` | `<BG_OUT>/po2/traces.csv`、`profile.csv`（`scripts/po2_glove_char.py`） |
| 表 O1 手套表征 | 实验：手套表征 | 0–50、0–100 kPa 两列，中位数 [最小, 最大]：测试 / 周期、指令 0 kPa 时手套里的气压、延迟（互相关、上升 10 % / 50 %、下降 90 % / 50 %）、峰、循环中的最低气压、超调（峰 − 指令最高，kPa 和 % 幅值）、增益、RMSE、ADC 采样率；都是原始气压，不扣任何量（CPO2-2b）。运行 `python p/tables.py O1` | `results/online/glove_char.csv` |

## 5 规则

- 改图表只改 `p/`；需要新的数值时，先在分析脚本里算好写进数据文件，再在这里读取。
- 每张图同时输出它实际用到的数据（`_data.csv`），论文数字和图能逐一核对。
- 新增或改动的图表在本文件的清单里同步更新。
