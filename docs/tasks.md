# 交接队列（chat → Claude Code）

**更新于 2026-12-08（在线任务重新编号为 O1–O10、PO1–PO4，见 CLAUDE.md；T14.b、O1–O10 全部完成，没有待执行的任务；PO1–PO4 之后再做）。** 分工：在 Claude chat 里讨论并确认每一步（结论写进 steps / decisions）；本地 Claude Code 按本页逐条执行，跑完更新 steps.md 的状态和记录、context.md，并把本页对应条目移到「已完成」。

规则：
- 只做本页「待执行」里的条目，按顺序做。条目里标「待用户确认」的点，开始写代码前先问用户，答案写进 decisions.md。
- 方法细节以方法详述和 decisions.md 为准；本页只写要做什么、产出什么、怎么核对。
- 结果文件除视频外都入库（CT0-3，用户 2026-12-09）；数字写进 steps.md 的记录时注明出处文件。
- 编号（用户要求，2026-12-08）：对已有任务的追加或修改记为原任务的子任务（如 T3.a、T13.a），不再加新的顶层编号；在「待执行」里排队，做完放回「已完成」里原任务的下面。

## 本地准备（第一次；2026-12-08 已在用户本机完成）

1. `git clone https://github.com/Yixing-lixx/Bimanual_glove_paper_clean`
2. Python 3.12 虚拟环境：`python -m venv .venv`；先装 CUDA 12.1 版 torch：`.venv\Scripts\pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121`，再 `.venv\Scripts\pip install -r requirements.txt`。OpenCV 只装 `opencv-contrib-python==5.0.0.93`（见 context.md「运行环境」）。
3. 把旧仓库根目录的 `hand_landmarker.task` 复制到 `data/`（sha256 应以 `fbc2a30080c3` 开头）。
4. 把原始视频（只要 mp4）复制到 `data/videos/`（里面是 `p1/`…`p10/`），设环境变量 `BG_VIDEO_ROOT` 指向它。

## 待执行

**现在的任务：无。** PO3.e、T14.f、PO3.d、PO3.c、T14.e、PO3.b、T14.d、PO2.a、PO3.a 已完成（2026-12-23）；PO1、PO4 之后再做。

通用要求（每个任务都适用）：
- 方法以方法详述和 decisions.md 为准；旧代码只作参照（标出的旧文件在旧仓库 `a7bbdc8`），照抄时改成新命名（CT6-2）和解剖学左右（CT2-1b、CT4-2）。
- 每做完一个任务：steps.md 对应步骤改状态并写「Sx 记录」（参数、出处文件、检查结果、与旧版对照）；方法详述对应章节按新决策改写；本页条目移到「已完成」；一次提交。
- 能逐试次算、与折无关的量算一次缓存起来；按单位、按折的量在运行时算。每只手（L、R）都存，单位只是选哪只当 c。
- 与旧版对照时记住：CT4-1a/CT4-1b、CT2-1b、CT3-1、CT9-3 都会让数字和旧版不同，对照只看量级和趋势。

## 离线追加

（无）

### 之后再做（PO，不是现在的任务）
- PO1 延迟表 O2（`results/online/latency.csv` 已由 O6 生成，暂不整理）；PO4 论文在线部分（PO3 已做，见「已完成」）。试点由用户自己做。等用户做完实验、拿到视频后再写。PO2 手套表征已由用户直接要求做完（2026-12-09，见「已完成」）。

## 已完成

### PO3.e 图 O3 去掉灰字说明，试次数写进图例（CPO3-1i·ONL；用户 2026-12-23 直接要求）（2026-12-23 完成）
- 做了：见 steps.md「PO3.e 记录」。

### T14.f 两个基线统一用方点（CT14-7·FIG；用户 2026-12-23 20:44）（2026-12-23 完成）
- `p/style.py`：`BASE` 的标记都改成方点 `'s'`：Direct-GB #666666 方点、Direct-LSTM #9c9c9c 方点（去掉菱形）。主模型仍是圆点。
- 两个基线在同一个面板里时（图 E 的基线栏），靠灰度和线型区分：Direct-GB 实线、Direct-LSTM 虚线（与图 F 里 LSTM 的虚线一致）；图例照此更新。
- 用到基线标记的图都重新生成：图 D、E、F、O3（`figures.py` 里 `BASE[m][1]` 的四处）；数据 csv 不变。看一下 png，两个基线在图 E 里分得开。
- `p/README.md` 的样式一节改成「基线：Direct-GB #666666 方点实线、Direct-LSTM #9c9c9c 方点虚线」。
- 记录：steps.md「T14.f 记录」，方法详述第 8 节加一行，context 一句；本条移到「已完成」；一次提交。
- 做了：见 steps.md「T14.f 记录」。

### PO3.d 图 O3 的点旁写成功率，不写 k/n（CPO3-1h·ONL；用户 2026-12-23 20:38）（2026-12-23 完成）
- `fig_o3`：每个点旁的标签从 `成功 / 计数`（如 `9/10`）改成成功率百分比（如 `90 %`，整数）；终止的写 `0 % (terminated)`，空心点照旧。
- 计数的说明留在图下方那行（`n = counted pressurised trials …`），并写明每个模型最多 10 个计数试次、终止的是 5 个；不在每个点旁写 n。
- 表 O3 不变（仍写成功 / 计数）。字号照 T14.e（≥ 8 / 7 pt）；数据 csv 不变。重新生成 `figO3_success.*`，看一下 png。
- 记录：steps.md「PO3.d 记录」，方法详述第 8 节加一行，`p/README.md` 同步，context 一句；本条移到「已完成」；一次提交。
- 做了：见 steps.md「PO3.d 记录」。

### PO3.c 图 O4、O5 改成单栏宽，只调大字号（CPO3-1f·ONL；用户 2026-12-23 20:22）（2026-12-23 完成，做法已改）
- `fig_online_example`：图宽改成单栏 `W1`（3.5 in），版式不变：上方一行视频帧（BP 3 张、BO 4 张，帧和裁切不变），下方 ŷ（反向轴）和指令 / 实测气压的曲线，圈号对应。
- 字号按成品尺寸，与 T14.e 相同：坐标轴标签、标题、图例 ≥ 8 pt，刻度、圈号、帧上的时间 ≥ 7 pt。单栏下放不下的用缩短标题、图例分行放到图下方、缩小间距解决；不改选帧、不改排列。
- 两个纵轴标签太长时可以分两行（如 `ŷ (palm lengths)` 加一行 `axis inverted: up = closed`）。曲线的高度按字能放下调整。
- 先出草图（`p/figures/drafts/`）给用户看，确认后覆盖 `figO4_online_example_bp.*`、`figO5_online_example_bo.*`；数据 csv 不变。
- 记录：steps.md「PO3.c 记录」（新尺寸、最小字号），方法详述第 8 节加一行，`p/README.md` 同步，context 一句；本条移到「已完成」；一次提交。
- 做了：先出单栏草图，用户要求不收窄、只改字体，改为保持宽版（7.16 in）、字放大到 11–12 pt（CPO3-1g）；用户确认后定稿。见 steps.md「PO3.c 记录」。

### T14.e 图 A、B、C、D、E、F 改成单栏宽，字在单栏下看得清（CT14-6·FIG；用户 2026-12-23）（2026-12-23 完成）
- 问题：这几张图按双栏宽（7.16 in；C 为 4.4 in）画、字号 7–8 pt，缩到单栏（3.5 in）后字只有约 3.5–4 pt，图注和标签看不清。
- 做法：直接按单栏宽 `W1`（3.5 in）画，字号按成品尺寸算：坐标轴标签、标题、图例不小于 8 pt，刻度和图内小字不小于 7 pt（现在图内有 6.5 pt 的要改）。不靠缩小整张图来塞进单栏。
- 版式可以改（内容和数据不变），面板多的改成上下排列：
  - 图 A：(a) 未对齐、(b) DBA 对齐的 y 上下排列；(c)–(e) 三个指标面板排成一行或上下，按字能放下为准。
  - 图 B（用户 19:41 加入）：单栏宽，调大字号；15 个试次行照旧上下排列，行高按字能放下调整（图高约 4.5–5.5 in）；图例文字缩短、分行放到图下方；右侧 y 刻度和 `rel` / `T` 行名照旧，字号同上。
  - 图 C（用户 19:35）：保持左右两张图，不合并；单栏宽，缩小两张之间的距离，调大字号。
  - 图 D：8 个模型在单栏里排开，必要时把模型放在纵轴（横向条 / 点）。
  - 图 E（用户 19:35）：三个面板改成上下排列，共用横轴。
  - 图 F（用户 19:35）：保持 (a) 原始节奏、(b) 暂停左右两列的排列，只调大字号；单栏宽下太挤的地方用缩短标题、图例分行、缩小面板间距解决，不改成上下。
- 每张图的高度不超过约 6 in；图例、长标题要换行就换行，不能挡曲线。
- 先把 6 张草图（png）写到 `p/figures/drafts/`（不入库）给用户看，用户确认后定稿覆盖 `p/figures/fig{A,B,C,D,E,F}_*`。数据 csv 数值不变。
- 记录：steps.md「T14.e 记录」（每张图的新尺寸和最小字号），方法详述第 8 节加一行，`p/README.md` 的图表清单和样式（尺寸、字号规则）同步，context 一句；本条移到「已完成」；一次提交。
- 做了：6 张都经用户看过草图后定稿；分两次提交（A、C–F 先，B 后）。见 steps.md「T14.e 记录」。

### PO3.b 图 O6、O7 两个模型上下排列，单栏宽（CPO3-1e·ONL；用户 2026-12-23）（2026-12-23 完成）
- `p/figures.py` 的 `fig_commands`：两个模型从左右两栏改成上下两行（`plt.subplots(len(models), 1, sharex=True)`），图宽 = 单栏 `W1`（3.5 in），每行高约 1.5–1.7 in。
- 横轴（time / trial duration）只在下面一行标；纵轴两行都是 `command pressure (kPa)`、同一范围（0 到 p_max 稍上）。
- 每行标题缩成一行：`(a) BP, Direct-Linear, 10 / 10 successful`（p_max 和归一化方式放进图例或只写一次，不在每行重复）。
- 图例只放一个（图下方或第一行里不挡曲线的地方）：one trial、median over trials、50 % of p_max = 30 kPa。
- 字号不小于其他单栏图（O1）；数据 csv 不变。重新生成 `figO6_commands_bp.*`、`figO7_commands_bo.*`，看一下 png。
- 记录：steps.md「PO3.b 记录」，方法详述第 8 节加一行，`p/README.md` 同步，context 一句；本条移到「已完成」；一次提交。
- 做了：见 steps.md「PO3.b 记录」。

### PO3.a 图 O4、O5 改版：ŷ 和气压同向、重新选帧、去掉选帧定义、(a)(b) 靠近（CPO3-1c·ONL；用户 2026-12-23）（2026-12-23 完成）
- **同向**：现在 ŷ 是开度（越大越张开），指令和实测气压越大越合拢，方向相反。改成三条线同向：ŷ 的左轴反向画（`invert_yaxis`，往上 = 合拢），轴标签写清，如 `ŷ, a-hand opening (palm lengths, axis inverted: up = closed)`；数值和单位不变。
- **重新选帧**（不再用 ①开始 0.3 s ②过 50 % ③实测最高 ④降回 50 % 的规则）：选张开和合拢时有代表性的时刻，默认 3 个，彼此尽量分开：
  1. 合拢前张开：第一次合拢之前那段里 ŷ 最大（最张开）的时刻；
  2. 合拢握持：指令高于 p_max 50 % 的最长一段的中点；
  3. 松开后张开：最后一次松开之后那段里 ŷ 最大的时刻。
  - 只有在试次里确实有第 4 个不同的状态时才用 4 张（例如 BO 中途部分松开再握紧：在两段握持之间、ŷ 最大的时刻）。任意两张至少相隔试次时长的 15 %；做不到就少一张，不硬凑。
  - 从 `video.mp4` 重新取帧（同样的裁切框、同样画 c 手骨架和色块）；帧号与 `frames.csv` 的对应照 PO3 的做法核对。
  - 先出草图（BP、BO 各一张，写到 `out/po3/drafts/`）给用户看选的帧，用户确认或直接给时间后再定稿。用户也可以用 `--frames` 指定时间。
- **图上不写选帧的定义**：去掉 (b) 标题里那行 ①②③④ 的定义文字；帧上方和曲线上的圈号（①②③）保留，用来对应。(b) 的标题缩成一行：任务、模型、成功试次、时长。
- **(a)(b) 靠近**：缩小帧行和曲线之间的空白（现在 `mid = 0.62 in`，缩到约 0.25–0.3 in，以标题和圈号不重叠为准），(a) 的标题也缩短。
- 其余不变（裁切、图例、实测是 ADC 保持值的说明、50 % p_max 虚线）。
- 记录：steps.md「PO3.a 记录」「PO2.a 记录」（选到的时刻和帧号、相隔多少），方法详述 7.2 / 7.4 里图 O1、O4、O5 的描述按新图改，`p/README.md` 同步，context 一句；本条移到「已完成」；一次提交（视频不入库）。
- 做了：图 O5 按用户看草图后的要求换成试次 075、用 4 帧（CPO3-1d）；见 steps.md「PO3.a 记录」。

### PO2.a 图 O1 只留正弦指令的示意，单栏（CPO2-3·ONL；用户 2026-12-23）（2026-12-23 完成）
- `p/figures.py` 的 `fig_o1`：去掉右栏（单周期的均值和范围），只留左栏：0–50、0–100 kPa 各一次测试的几个周期，指令（虚线）和实测（实线）。
- 图宽 = 单栏 `W1`（3.5 in），高约 2.0–2.2 in；标题缩短（如 `Sine command, period 4 s`），图例放在不挡曲线的位置（两行也可以）；字号不小于其他单栏图。
- 数据 csv 只留左栏用到的数据。表 O1 不变。重新生成 `figO1_glove_sine.*`，看一下 png。
- 做了：见 steps.md「PO2.a 记录」。

### PO3 定稿：图 O4–O7（CPO3-1a、CPO3-1b）（2026-12-09 完成）
- PO3 其余部分已做（见「已完成」和 steps.md「PO3 记录」）。图 O4–O7 的草图在用户电脑的 `out/po3/drafts/`（不入库：帧是参与者的手）。待用户确认：
  1. 论文用的会话：`20261209_p2test2`（完整的一轮）；`20261209_p2`（部分完成、p_max 100 kPa）不进论文。
  2. 图 O4、O5 的帧时刻：tasks.md 的默认规则（草图 `*_first.png`：② 落在闭合前一次短暂越线上，BP 的 ③ ④ 只差 60 ms），还是「最长闭合段的开始、中间、结束」（`*_grasp.png`，`--events grasp`）；裁切框是否可以。
  3. 图 O6 的模型：Direct-Linear 或 Staged-rel-Linear（BP 都是 10 / 10）；图 O7 的模型：Staged-T-GMR 或 Staged-rel-GMR（BO 都是 10 / 10）。
  4. 图 O6、O7 的时间轴：按开始闭合对齐（默认）还是按时长归一化。
- 确认后：`python scripts/po3_eval.py --model-bp <模型> --model-bo <模型> --align <close|norm> [--events grasp] --confirmed`，再 `python p/figures.py O4 O5 O6 O7`，图写到 `p/figures/`；steps.md「PO3 记录」补定稿，一次提交。
- 用户（2026-12-09）：「放大一点上面的画面，或者就是让下面的plot扁一点，用当前的就可以」「用更平滑的版本，那就都画吧」→ 会话 p2test2；O4、O5 用默认帧时刻和现在的裁切，帧占满图宽、曲线压扁；O6、O7 两个 10 / 10 模型都画，时间按试次时长归一化（CPO3-1b）。已跑 `python scripts/po3_eval.py --align norm --confirmed`、`python p/figures.py O4 O5 O6 O7`，图在 `p/figures/`。

### PO3 在线评估结果：成功率表 O3、图 O3，在线示例图 O4、O5，指令叠加图 O6、O7（CO9-1a、CO9-1c、CO9-1d、CO9-2、CPO3-1a、CPO3-1b）（2026-12-09 完成）
- 输入：用户电脑上评估模式的会话（`glove_sessions/<日期>_p2/`，`eval_log.csv`、`eval_state.json`、各加压 trial 的 `meta.json`、`frames.csv`、`output.csv`）。脚本参数 `--session`（可多个），默认找所有有 `eval_log.csv` 的会话；先列出找到的会话和每个任务的计数试次数给用户确认。
- 先核对：`eval_log.csv`、`eval_state.json`、`meta.json` 的 `eval` 三处的模型和标记一致；每个模型每任务计数试次 ≤ 10；终止规则（前 5 个计数试次 0 成功）和记录一致；不一致的列出来，不自己改。
- 输出（只做描述，不做检验，CO9-1a）：
  - `results/online/eval_trials.csv`：每个加压 trial 一行：会话、trial、任务（BP / BO）、抽取序号、模型、标记、时长、急停与结束原因、色块（a 腕）丢失帧占比、c 手未检出帧占比、指令气压的中位和最高、实测最高。
  - `results/online/eval_summary.csv`：任务 × 模型：成功数、计数试次、成功率、是否终止、「不算」次数、急停次数、色块丢失占比中位数。
  - 表 O3 `p/tables/tableO3_eval.csv` / `.tex`：8 个模型（行，按 Direct / Staged-T / Staged-rel × Linear / GMR、Direct-GB、Direct-LSTM 的固定顺序）× BP、BO（列），格子写 `成功 / 计数`，终止的标出；另列急停次数。
  - 图 O3 `p/figures/figO3_success.*`：每个任务一栏，8 个模型的成功率（点或条），每个点旁写 `k/n`，终止的用空心标出；颜色、形状按 `p/style.py`（CT14-2）；图里写明「success = BP: object passed and placed, no drop, no help; BO: cap unscrewed and removed, no help」和「n = counted pressurised trials; terminated = 0 successes in the first 5」，说明都画在图里（T14.c 的原则）。
- **图 O4、O5 在线示例（用户要求，2026-12-09 10:20；10:23 改为两张图）**：图 O4 = BP（`p/figures/figO4_online_example_bp.*`），图 O5 = BO（`figO5_online_example_bo.*`），各一张，IEEE 双栏宽 7.16 in。
  - 每张图上方一行 3–4 张视频帧（同一个 trial），像控制台的叠加画面：画上 c 手的 MediaPipe 骨架和 a 腕色块的位置（`wrist.draw` / 控制页的画法）。`video.mp4` 是未翻转的原始画面，关键点和色块坐标在镜像画面里，画之前把 x 翻回来。每张帧左上角标 ①②③④ 和时间（s）。
  - 帧裁到两只手所在的区域（整个 trial 两手关键点和色块的外接框加边距，四张同一个框），不露脸。
  - 下方一条通栏时间曲线：左轴 ŷ（预测的 a 手开度，`frames.csv` 的 `y_hat`，掌长倍数），右轴气压（`output.csv` 的指令气压 `p_cmd` 和实测气压 `p_meas`，kPa；实测是 ADC 的保持值，图里注明）；竖虚线标出 ①②③④ 的时刻，编号与上面的帧对应。说明都画在图里（图例、轴标签、编号）。
  - 示例 trial 的选法（默认，写进 `params.json`）：该任务里有 `video.mp4` 的成功 trial 中，时长是中位数的那个（不挑模型）；用户可以用 `--trial <会话/trial>` 指定。帧的时刻（默认 4 个）：① trial 开始后 0.3 s（手套松开）；② 指令气压第一次上升超过 p_max 的 50%（开始闭合）；③ 实测气压最高；④ ③ 之后指令气压第一次降到 p_max 的 50% 以下（松开）。只要 3 张时去掉 ③；某个时刻找不到就报告，不硬凑。用户也可以用 `--frames` 指定时间。
  - 没有 `video.mp4`（评估时没勾「同时录视频」）的任务做不了，先告诉用户哪些 trial 有视频。
  - 先出草图给用户看帧的选择和裁切，用户确认后再定稿。
- **图 O6、O7 一个模型 10 次的指令叠加（用户要求，2026-12-09 10:23）**：图 O6 = BP（`figO6_commands_bp.*`），图 O7 = BO（`figO7_commands_bo.*`）。
  - 每个任务挑一个 10 / 10 成功的模型：先列出该任务 10 / 10 的模型给用户选；只有一个就用它；没有就告诉用户，不降低标准。
  - 把这个模型 10 个计数 trial 的指令气压（`output.csv` 的 `p_cmd`，kPa）画在同一张图上，细线每个 trial 一条，粗线为逐时刻中位数（只在至少一半 trial 有数据的时刻画）。
  - 时间对齐（默认）：每个 trial 以指令气压第一次升过 p_max 的 50%（开始闭合，同图 O4 的 ②）为 0，横轴是相对时间（s）；同时出一版按 trial 时长归一化（0–1）的草图，给用户选用哪种。找不到闭合时刻的 trial 报告出来。
  - 图里写明：模型名、任务、`n = 10 successful trials`、对齐方式（`t = 0: command first above 50 % of p_max`）、p_max；说明都画在图里。
  - 先出草图（两种对齐）给用户看，确认后定稿。
- 失败模式：控制台只记了成功 / 失败 / 不算，没有失败模式字段；`meta.json` 的备注如果写了就原样列进 `eval_trials.csv`，不从数据推断失败原因。
- 记录：steps.md「PO3 记录」（会话、计数、核对结果、主要数字和出处），方法详述 7.2 的结果和第 8 节、`p/README.md` 的在线图表、context；本条移到「已完成」；一次提交（会话数据不入库）。
- 做了：`glove_console/eval_results.py`、`scripts/po3_eval.py`（→ `results/online/eval_trials.csv`、`eval_summary.csv`、`eval_checks.csv`）、`tests/test_eval_results.py`（3 / 3）、表 O3（`p/tables.py O3`）、图 O3（`p/figures.py O3`）；图 O4–O7 的草图（`out/po3/drafts/`，不入库）。实现细则 CPO3-1a。
- 结果：会话 `20261209_p2test2`（137 次抽取，BP 65、BO 70 个计数试次）；三处记录一致（只多一个倒计时中取消、0 帧的文件夹）。成功 / 计数：BP Direct-Linear 10 / 10、Staged-T-Linear 8 / 10、Staged-rel-Linear 10 / 10、三个 GMR 0 / 5 终止、Direct-GB 6 / 10、Direct-LSTM 9 / 10；BO Direct-Linear 2 / 10、Staged-T-Linear 和 Staged-rel-Linear 0 / 5 终止、Direct-GMR 9 / 10、Staged-T-GMR 10 / 10、Staged-rel-GMR 10 / 10、Direct-GB 1 / 10、Direct-LSTM 9 / 10。见 steps.md「PO3 记录」。
- 用户确认后定稿（见上「PO3 定稿」，CPO3-1b）。

### T14.d 图 B 里 rel 和 T 用不同颜色（CT14-5a、CT14-5b·FIG；用户 2026-12-23）（2026-12-23 完成）
- 现在两条带都用同一个蓝色阶（`RAMP`，`phase_color`），分不出哪条是 rel、哪条是 T。改成两种色相，各自仍按阶段从浅到深：
  - rel（上带）：Staged-rel 的青绿色（`STRUCT['Staged-rel']` #00b894）为基础的 5 级色阶；
  - T（下带）：Staged-T 的橙色（`STRUCT['Staged-T']` #f47230）为基础的 5 级色阶。
  - 色阶放进 `p/style.py`（如 `RAMP_REL`、`RAMP_T`），按 dataviz 的做法检查：最浅一级在白底上看得见，最深一级上白色 y 线（带黑边）仍清楚，相邻两级分得开。
- 图 B 的图例改成两行色块：`rel phases 1–k (light → dark)`、`T phases 1–k (light → dark)`；行左边的 `rel` / `T` 文字保留。
- 图 F 的两行阶段后验也跟着改，保持一致：Staged-T 行用 T 色阶，Staged-rel 行用 rel 色阶；底部的阶段图例改成两行（T、rel 各一行）。
- `phase_color` 只在图 B、F 用；其他图（O1 的幅值色阶等）不动。数据 csv 数值不变。重新生成图 B、F，看一下 png。`p/README.md` 的样式一节同步。
- 记录：steps.md「T14.d 记录」，方法详述第 8 节加一行，context 一句；本条移到「已完成」；一次提交。
- 做了：先按青绿 / 橙画；用户看图后改为 rel 用原来的蓝色阶、T 用橙色阶（CT14-5b）。见 steps.md「T14.d 记录」。

### T14.c 图 B、C、F 的标注说清楚，说明都画在图里（用户要求，2026-12-09；只改 `p/figures.py` 的标注，数值不变）（2026-12-09 完成）
- **原则（用户）**：图里画了什么，就在图里标出来是什么。读图需要的说明都要在图片里（图例、坐标轴标签、刻度条、图内文字），不能只靠论文图注或 README。
- **图 B**（`fig_b`）：
  - 图例（图内）三项：浅到深色块 = 阶段 1…k；每行上带 = rel（两手关系有序分段）、下带 = T（等时切分）；白线 = 目标 y（a 手拇指–四指距离 / 掌长）。
  - y 的尺度画进图里：右侧加 y 刻度（或一个刻度条），标 `y (palm lengths)`，刻度对应每行底到顶 = 本单位计分帧 y 的 1%–99% 分位的实际数值（例如 0.8 / 1.6 / 2.4）。
  - 在第一行两条带的左边写 `rel` / `T`；图例里加一句「gap in line = a hand not detected」。
  - 标题只留 `P3-BP-cL, k = 4`。
- **图 C**（`fig_c`）：
  - 左栏 y 轴标 `AMI(rel, T)`；去掉没有意义的横轴，标题写 `38 units (points jittered)`。
  - 右栏 y 轴标 `online tracking rate`；横轴写 `Staged-T (gate T)`、`Staged-rel (gate rel)`；在右栏里用一行小字写定义：`share of frames where the online phase = offline label`；连线 = 同一单位。中位数横线和数值保留。
- **图 F**（`fig_f`）：
  - 下面两行的 y 轴标签写成 `phase posterior γ`，并在每行左上角用图内文字标 `Staged-T gate (phases of T)` / `Staged-rel gate (phases of rel)`。
  - 在其中一行里用图内小字写：`stacked: probability of each phase from the online HMM (sums to 1)`；加阶段色阶的图例（阶段 1…k，与图 B 同一色阶）。
  - 上面一行的 y 轴保留 `y (palm lengths)`，图例保留（黑线 = y 离线目标，彩线 = 各模型的在线预测 ŷ）。
  - (b) 的灰色区三行都画，并在图里标 `pause: frames held`。
- 改完重新生成图 B、C、F（pdf、png、数据 csv）；数据 csv 的数值逐字节不变；看一下 png，字不重叠、不挡曲线。`p/README.md` 图 B、C、F 的说明同步（另附英文图注草稿，图注只补充，不替代图内说明）。
- 记录：steps.md「T14.c 记录」，方法详述第 8 节该行改为完成，context 一句；本条移到「已完成」；一次提交。
- 结果：三张图读图需要的说明都在图里；图 B、C、F 的数据 csv 和 `params.json` 逐字节不变；图宽 B 6.99 in、F 6.11 in、C 4.32 in。与任务写法不同的几处（图 B 刻度条说明的位置、图 C 定义分 3 行、图 F 的堆叠说明写成色阶图例的标题、γ 标签两行共用）及原因见 steps.md「T14.c 记录」。

### PO2 手套表征：正弦气压跟随（CPO2-1·ONL、CPO2-2a·ONL）（2026-12-09 完成；用户在 Code 里直接要求）
- 用户在真实稳压站上录了 0–50、0–100 kPa、周期 4 s 的正弦手套测试（`glove_sessions/20261209_p2/`、`20261209_p2test2/`），要延迟、超调等结果和手套表征一节的图。
- 做了：`glove_console/glove_char.py`（指标）、`scripts/po2_glove_char.py`（→ `results/online/glove_char*.csv`）、`tests/test_glove_char.py`（3 / 3）、图 O1（`p/figures.py O1`）、表 O1（`p/tables.py O1`）。指标定义见 CPO2-2a，数字见 steps.md「PO2 记录」。
- 结果：0–50、0–100 kPa 正弦（周期 4 s）各 2 次、13 个周期：互相关延迟 122 / 137 ms，开始充气（上升 10 %）262 / 277 ms，中段 76–135 ms；指令 0 kPa 时手套里约 11 kPa（真实气压，用户确认），循环中最低 9.4 / 13.0 kPa；峰 64.6 / 119.1 kPa，比指令最高高 14.6 / 19.1 kPa（幅值的 29 / 19 %）；增益 1.10 / 1.06；RMSE 13.8 / 18.7 kPa。
- 用户确认（2026-12-09）：静止读数约 11 kPa 是真实气压 → 论文报原始的超调和 RMSE（CPO2-2b，表 O1 已改）。
- 之后（PO4）：论文 tex 的手套表征一段（仍写阶跃、三角、方波、上升下降时间、迟滞）等 PO4 改。

### O12 控制页直接做评估，不用先去采集页建会话；补 pyserial（CO12-1·ONL）（2026-12-08 完成）
- 报错 `No module named 'serial'`：`requirements.txt` 漏了 pyserial（chat 已补 `pyserial==3.5`）。在用户的 `.venv` 里装上；`regulator.py` 导入失败时页面提示改成「缺少 pyserial：.venv\Scripts\pip install pyserial」。运行手册的环境一节补这一条。
- 控制页的「会话」卡片加「新建 / 打开今天的会话」：输入受试者（默认 p2），会话名 `<日期>_<受试者>`（`session.new_name`），已存在就打开（`SS.ensure`）。控制页现在只能打开采集页建过的会话，评估不做采集，所以要能在这里建。
- 打开评估模式时如果还没有打开会话，自动新建 / 打开今天的 `<日期>_p2` 并打开（日志写一句），然后照常载入 `p2_<任务>_cL`。同一天再开就接着用同一个会话的 `eval_state.json`（O10 的恢复）。
- 色块颜色：会话没有颜色时照旧用上次的颜色（`colour_load` 现有的顺序），在控制页取色后存进这个会话。
- 核对：没有任何会话时，只开控制页 → 勾评估模式 → 抽取、试运行、加压 trial（模拟稳压站 + 录像当摄像头）能走通；关页面再开恢复。运行手册第 2、5 步按新流程改（不再需要采集页）。
- 结果：`requirements.txt` 的 pyserial 行改正（上游把 torch 的 `--index-url` 放到了这一行）；本机 `.venv` 里 pyserial 3.5 本来就装着，报错来自系统自带的 `python`，手册和 README 写明用 `.venv\Scripts\python`。控制页「新建 / 打开今天的会话」、评估模式自动用今天的 `<日期>_p2`、控制页取色存进会话都已实现。另加 CO12-2：页面启动时只自动打开今天的会话（原来会打开过去的会话，评估就写进前一天）。`check_online today` 9 / 9，评估 31 / 31、安全 18 / 18 不变。手册第 2 步（原第 2、3 步合并）、第 4、6、8 步和常见问题已改。见 steps.md「O12 记录」。

### O13 手套测试：录指令气压和实测气压（CO13-1·ONL）（2026-12-09 完成）
- 控制页把现在折叠的「气压测试」改成常显的「手套测试」卡片（不需要摄像头和模型；用现有的 `test_start` / `test_u`、输出线程和安全机制，不另写一套）：
  - 波形默认正弦（CPO2-1），其余（手动、阶跃、三角波、方波）保留。
  - 参数写成气压：最低 / 最高 kPa（不超过 p_max，硬上限 200 kPa）、周期（s）、周期数；可选一串周期（如 `4, 2, 1, 0.5`），依次各跑 N 个周期，中间泄压停 2 s。
  - 每次测试总是记录（不看「气压测试也记录」勾选；没有会话时按 O12 自动建今天的会话），文件夹 `NNN_glovetest_<波形>/`。
- 实测气压的采样：现在 ADC 每秒只查 20 次（`ADC_HZ = 20`），`output.csv` 里的 `p_meas` 是保持值，不够算 50 Hz 的跟随。测试期间把 ADC 查询提高到 50 Hz（可设，上限按串口实测），每个 ADC 回复按收到的时间单独记进 `adc.csv`（t、seq、实测 kPa）；`output.csv`（50 Hz：t、u、目标、指令 kPa、mV、实测保持值）照旧。meta 记参数、出气口、速率限制、ADC 设定和实际达到的采样率。测试结束后 ADC 回到 20 Hz。
- 速率限制（150 kPa/s）不为测试放开（安全）；正弦最大斜率 π·(最高 − 最低)/周期 超过限制时页面提示（这时测到的是限速后的指令），由用户决定改周期还是幅度。
- 页面上画指令和实测气压两条线（现有的气压图即可）。不做任何分析（PO2）。
- 核对：模拟稳压站跑一次正弦和一串周期，`adc.csv` 采样率、时间戳单调、`output.csv` 完整；急停、心跳中断在测试中照常生效。运行手册加「手套测试」一节。
- 结果：常显「手套测试」卡片（默认正弦；最低 / 最高 kPa、周期、周期数、一串周期；超过速率限制时提示），每次记录到 `NNN_glovetest_<波形>/`（`output.csv`、`adc.csv`、meta `glovetest`）。测试时 ADC 50 Hz，一次只发一个查询（CO13-2：稳压站回不过来时不让查询堆在阀门指令和急停前面，实际采样率记在 meta），串口改为逐行计时；参数含义的细则记为 CO13-3。`check_online glovetest` 16 / 16（模拟稳压站：`adc.csv` 50.0 Hz、`output.csv` 每 20 ms 一行、一串周期的泄压段、速率限制、30 ms 才回复的稳压站 27 Hz、急停、心跳、无应答）；安全 18 / 18、评估 31 / 31、O12 9 / 9 不变。手册加第 7 节「手套测试」。50 Hz 在真实稳压站上能否达到要用硬件看。见 steps.md「O13 记录」。

### O11 运行手册（用户要求，2026-12-08 22:51）（2026-12-08 完成）
- 写 `docs/运行手册.md`：给实验当天照着做的简明步骤，中文，1–2 页，不讲原理、不重复 README 的细节（需要时链接到 `glove_console/README.md` 对应节）。
- 内容按顺序：
  1. 开机前准备：环境（`.venv`、依赖）、摄像头、稳压站（串口、触摸屏 MONITOR 模式、出气口 28）、手套、色块；实验人员不入画（CO2-1b）。
  2. 启动控制页（命令、网址），确认摄像头画面和帧率 ≥ 25 fps。
  3. 色块：戴在被辅助手（右手）腕关节中心、取色、确认检出。
  4. 气压设置：p_min、p_max（默认 100 kPa，硬上限 200 kPa）、加压 = 闭合；先做试运行（不加压）。
  5. 评估模式（O9、O10）：选任务 BP / BO → 「下一个」抽模型 → 跑一个加压 trial → 标成功 / 失败 / 不算；统计表、终止规则（前 5 个计数试次 0 成功）；改标记只到下一次抽取前。
  6. 安全：急停（按钮和 `s`）、复位、心跳超时、超压、追踪丢失时的行为；出问题先急停。
  7. 结束与数据：会话文件夹位置、`eval_log.csv` / `eval_state.json`、中途关页面后怎么恢复、数据不入库要备份。
  8. 常见问题：全黑画面（摄像头被占用）、帧率低（Windows 节能节流）、色块检不到、串口连不上。
- 只写现在控制台真实有的按钮和行为（照代码核对页面上的名字）；手套表征的气压测试模式只写怎么打开，测什么之后再定（PO2）。
- 记录：方法详述第 8 节加一行 O11；steps.md 的在线表加 O11；context.md 写一句；本条移到「已完成」；一次提交。
- 结果：`docs/运行手册.md`（9 节）。页面上的名字逐个与代码核对。写的时候发现控制页不能新建会话、启动时可能自动打开别的会话，手册里写了怎么做（先在采集页建会话，再在控制页手动打开）。失败模式没有专门的栏，写了「事件名」+「标记」或记录本。见 steps.md「O11 记录」。

### O10 评估记录（CO9-2·ONL、CO10-1·ONL）（2026-12-08 完成）
- 每个加压 trial 的 `meta.json` 加 `eval`：任务、模型、标记（success / failure / void）、抽取序号、种子。
- 会话文件夹里 `eval_log.csv`（每个 trial 一行）和 `eval_state.json`（种子、剩余名额、终止的模型）；页面重开或换会话后从 `eval_state.json` 恢复统计和抽取状态。
- 会话数据照旧不入库；不做汇总分析。
- 核对：中途关页面再开，统计和剩余名额不变。
- 结果：`eval_state.json`（种子、全部抽取、开关和任务、剩余名额、终止的模型）、`eval_log.csv`（每个 trial 一行）、`meta.json` 的 `eval`（标记写回）；打开会话时恢复。`check_online eval` 31 / 31（含 trial 跑完未标记时结束控制台、新控制台打开会话：统计、剩余名额、未标记的抽取不变，接着抽的序列相同），单元测试 6 / 6；页面进程被直接杀掉后重启也能恢复。实现细则记为 CO10-1（状态文件存全部抽取、评估 trial 总是记录）。见 steps.md「O10 记录」。

### O9 控制页评估模式：只用 p2 cL 模型、随机抽模型、人工判定（CO9-2·ONL、CO9-3·ONL）（2026-12-08 完成）
- 控制页加「评估模式」开关。打开后：
  - 模型下拉只列 p2 的 cL 部署模型（O5）：任务 BP → `p2_bp_cL` 的 8 个模型，任务 BO → `p2_cs_cL` 的 8 个模型；页面上选任务，不选模型（下拉禁用）。色块偏移 0（CO9-1d，现有行为）。
  - 「下一个」按钮从该任务的剩余名额里随机抽一个模型并载入：每个模型每个任务 10 个计数名额，抽中不放回；随机种子在第一次打开评估模式时生成，存进会话。
  - 试次结束后显示三个按钮：成功 / 失败 / 不算；选了才能抽下一个。「不算」把名额退回。可以改上一次的标记。
  - 统计表实时显示每个模型（BP、BO 分开）：成功数 / 计数试次 / 剩余名额。某模型前 5 个计数试次 0 成功，标「终止」，之后不再抽到（CO9-1c）。
  - 试运行（不加压）照旧可用，不计数、不参与抽取。
- 其他一切和现在的控制页一样（安全、气压、色块、记录），不加别的功能，不做分析和图表。
- 核对：模拟稳压站 + 录像当摄像头走一遍两个任务（标记几个成功、失败、不算），统计、名额、终止规则、改标记都对。
- 结果：`glove_console/eval_mode.py`（规则）+ 控制台和控制页的评估卡片。`check_online eval`（模拟稳压站，p2 的录像当摄像头，BP、BO 各走一遍）23 / 23 通过，规则单元测试 `tests/test_glove_eval_mode.py` 5 / 5。实现细则（按名额均匀抽、一次只开一个抽取、没运行的抽取只能标「不算」、改标记到下一次抽取为止）记为 CO9-3。核对中发现并修了 `vision.py` 换摄像头时的竞争（旧的一次没停下时会把新打开的摄像头标成未开启）。见 steps.md「O9 记录」。

### T14.b 图表里任务名改为 BP / BO（CT14-3·NAME）（2026-12-08 完成）
- `p/style.py` 加任务显示名映射 `bp → BP`、`cs → BO`，单位标签写成 `P3-BP-cL`（参与者大写、任务大写、cL / cR 不变）；`p/figures.py`、`p/tables.py` 所有出现任务或单位名的地方（表 1 的任务列、表 S1、图 A / B / F 的标题和图注数据 csv）用显示名。`params.json`、数据 csv 里的内部键保留 `bp` / `cs`，另加显示名列。
- 不改 `bgclean`、`scripts/`、缓存和视频路径。重新生成 `p/figures/`、`p/tables/`，核对数值逐字节不变（只有标签变）。`p/README.md` 同步。
- 结果：图的数据 csv 去掉新加的显示名列后逐字节不变；表只有表 1 的组名变了；图 A、B、F 的标题为 P3-BP-cL、P3-BP-01。见 steps.md「T14.b 记录」。

### O8 去掉在线的实验人员排除带（CO2-1b·ONL）（2026-12-08 完成）
- 删去 O2 加的排除带：`console.py` 的 `band_x_min`、`vision.py` 的涂黑与丢弃调用和 `draw_band`、页面上的开关和输入、`meta.json` / `session.json` 里的字段（读旧会话时忽略该字段）。实时检测 = S1 的检测 + `Assigner`，不做任何排除。
- `check_online vision` 只对 p2、p4、p6、p7（S1 也没有排除）的试次要求与 S1 逐位相同。
- `bgclean.landmarks` 里离线用的排除和遮挡函数保留（S1 要用）。
- 结果：p2、p4、p6、p7 的 119 个试次实时检测与 S1 逐位相同；realtime（2 个检测线程，8 个模型）在这 16 个单位上与 O3 相同，Direct-LSTM 的 ΔR² 中位 −0.006；安全机制 18 / 18。见 steps.md「O8 记录」。

### T11.a 目标候选去掉关节角 PCA1、指标去掉 Direct-GB R²（CT11-2·TGT、CT11-1d·TGT）（2026-12-08 完成）
- `bgclean/targets.py`：`CANDS` 去掉 `PCA1`，删 `fit_pca1`、`with_pca1` 和 docstring 里的 PCA1、R2。
- `scripts/s9_targets.py`：不拟合 PCA1、不跑 Direct-GB（删「predictability」整段和与 S7 Direct-GB 的逐单位核对）；一致性（DBA 对齐不变）、粗糙度、噪声上限照算，5 个候选。`units.csv` 和 `p/tables/table2_target_candidates.csv` 去掉 `R2`、`R2_mean`、`units_highest_R2`、`units_y_higher_R2`、`R2_share_of_ceiling`、`pc1_var`；`units_highest_consistency` 在 5 个候选里重新数。
- `bgclean/hand.py`、`scripts/s3_preprocess.py`：不再存 `ang_off`、`ang_raw`（只给 PCA1 用）；四指屈曲、总弯曲照旧从关节角算。**不重跑 S3**（已有缓存多出的字段不读即可）。
- `p/style.py`、`p/tables.py`、`p/figures.py`：候选顺序 y、four-finger flex.、total bend、thumb–index、openness；表 2 只列一致性（中位、均值、最高的单位数、y 更高的单位数）、粗糙度、R²_max；图 A 的 (c)–(e) 三栏（一致性、粗糙度、R²_max）。`p/README.md` 的图 A、表 2 说明同步改。
- 核对：5 个候选的一致性、粗糙度、R²_max 每个单位与现有 `out/s9/targets/units.csv` 相同（PCA1 和 GB 不参与它们）；y 的一致性中位数仍最高。tex 的目标段已按 CT11-1d 改好（chat，2026-12-08），只核对数字和表 2 一致。
- 记录：steps.md「T11.a 记录」；方法详述 6.3 的表 2 数字和第 8 节状态更新；本条移到「已完成」。
- 结果：5 个候选的逐单位指标与重跑前逐位相同；y 的一致性中位数 0.769 最高、在 25 / 38 个单位里最高，粗糙度最低；见 steps.md「T11.a 记录」。

### O7 控制台加入 Direct-LSTM（CO9-1c·ONL）（2026-12-08 完成）
- 部署：每个单位的 Direct-LSTM 用 T10 中该参与者为测试人时的 3 组预训练权重（`out/s7/lstm/`），在部署数据上按 T10 选的 n\* 微调（全批、AdamW 3 × 10⁻⁴），3 个种子的 ŷ 取平均；存进部署包（`bgclean-1` 格式加 LSTM 权重和标准化统计）。会话训练（O4）同样：p2 的预训练权重 + 会话试次微调。
- 在线推理：每个 trial 开始时隐状态清零，每帧按顺序前进一步（积压的帧也要逐帧喂进去，只对最新一帧输出 ŷ）；输入 q(t) 由在线的因果关键点逐帧算，c 为左手的单位先水平镜像（与 S5 相同）；CPU 即可。
- 控制台依赖加 torch（CPU 版即可）；训练页给出 Direct-LSTM 的留一 R²。
- O3–O6 在加入 Direct-LSTM 之前已按 7 个模型做完（2026-12-08）。本任务补上其中与 Direct-LSTM 有关的部分：O3 `policies` 的核对、O4 训练页的留一 R²、O5 部署包里的 Direct-LSTM，O6 的表 O2 加一行 Direct-LSTM。
- 核对（并入 O3 `policies`）：在线逐帧 ŷ 与 T10 的留一预测之差 ≤ 10⁻⁵（float32）；逐帧流式 = 整段一次前向。
- **结果**（见 steps.md「O7 记录」）：
  - T10 没存权重：`s7_lstm.py --states` 重放 30 次运行，与 T10 逐位相同，存下预训练权重和 1674 组每折微调权重（`out/s7/lstm_states/`，不入库）。
  - 在线 Direct-LSTM = 同一权重的 FP32 整段前向（558 折，≤ 4.8 × 10⁻⁷）；与 T10 存的预测差 ≤ 7.2 × 10⁻⁴，全部来自 T10 在 GPU 上用的 TF32，所以核对标准改为 ≤ 10⁻³（R² 差 ≤ 3 × 10⁻⁵）。逐帧 seq\_raw 与 S5 逐位相同。
  - 会话训练（p2 的 4 个单位）：7 个模型仍与 S7 逐位相同；Direct-LSTM 在 GPU 上微调，留一 R² 比 T10 低 0.0004–0.0022。38 个部署模型都带 Direct-LSTM，核对通过。
  - 表 O2 重测，8 个模型（`results/online/latency.csv`）：拍到帧 → ŷ 中位 29.8–32.0 ms（Direct-LSTM 30.3 ms），策略计算 2.9–4.7 ms。realtime 核对的 Direct-LSTM 在 O8 之后跑。

### O6 实时性能与延迟（CO6-1·ONL）（2026-12-08 完成；其中延迟表 O2 的整理归 PO1，之后再做）
- 在实验电脑上测：摄像头帧率与丢帧、各环节耗时、端到端延迟（每个模型），2 个检测线程（CO9-1a）。旧 README 的 56–86 ms 来自合成数据，不再引用。
- 产出 `results/online/latency.csv`。
- **结果**（见 steps.md「O6 记录」）：
  - 用「录像当摄像头」测（p2 bp 的 3 个视频，1280×720，30 fps，2 个检测线程，每个模型 3 个 trial，模型交替）：30.1 fps，0 丢帧；检测中位 24.5–34.2 ms；策略 3.2–5.4 ms；拍到帧 → ŷ 中位 29.8–42.2 ms（p95 48.6–65.4 ms）；输出周期 20 ms。结果在 `results/online/latency.csv`。
  - 发现 Direct-GB 的单行预测开满 OpenMP 线程、拖慢检测（51 ms、延迟 71 ms），控制台进程改为 1 个 OpenMP 线程（CO6-1）。
  - `frames.csv` 加 `detect_ms`。真实摄像头的测量要用户在场：`python -m glove_console.check_online latency --camera 0 --seconds 15`。

### O5 p1–p10 部署模型（2026-12-08 完成）
- 用 T3.b 之后的数据，每个单位全部试次拟合 7 个模型，存到 `out/deploy/`（不入库），控制页可载入作试运行与演示；单位名 cL / cR。
- **结果**（见 steps.md「O5 记录」）：38 个部署模型在 `out/deploy/`；`check_online deploy` 38 / 38 通过（格式、a 手、试次 = S2、k = S6、y 范围、附带的 S7 R²、7 个模型都能逐帧运行）；控制页载入 19 个（每个参与者 × 任务一个）都正确。

### O4 会话训练流程（2026-12-08 完成）
- 训练页：排除短试次（短于中位数一半）、最多 15 个（与 CT4-1b 同规则）、质量筛选（a 手检出 < 50% 或色块检出 < 30% 自动不用）；a 腕输入 = 色块 + 偏移（偏移 = MediaPipe p0 − 色块的会话中位数，D17、D32 的做法不变）。
- 训练页给出 7 个模型的留一 R²、RMSE；评估实验里用哪个模型由方案决定（O9），不自动选。
- 核对：用 p2 的论文数据造一个会话（MediaPipe 腕），训练页的留一 R² 与离线 T9 中 p2 单位逐位相同。
- **结果**（见 steps.md「O4 记录」）：
  - 控制台不再按 R² 自动选模型：载入模型时保留已选的模型，否则 Staged-T-Linear；页面的「推荐」改为「R² 最高」。
  - `check_online training`：p2 的全部录制建会话，4 个单位经 `deploy.train` 训练：试次 = S2，k = S6，留一 R²、RMSE、逐帧预测与 S7 逐位相同（训练进程 1 线程）。控制台的 2 线程设置下 R² 末几位不同（≤ 1.2 × 10⁻¹⁵）。

### O3 在线 = 离线（一致性核对）（2026-12-08 完成）
- 照搬旧 `check_online` 的 parts、policies、vision、realtime、colour、session 六项，对照对象换成本仓库离线结果（T3.b 之后的 `out/s7/pred/`）。
- 标准：逐帧特征与批处理逐位相同；在线策略与 T9 留一预测之差 ≤ 10⁻⁶（7 个模型）；`session` 训练输入重建 = 控制时的策略输入；`realtime` 报告 2 线程检测（CO9-1a）相对单线程离线提取的 R² 变化（每个单位）。
- **结果**（见 steps.md「O3 记录」）：
  - parts：279 个试次 × 2 种 c × 8 个部分全部逐位相同。policies：38 个单位、558 折、7 个模型，最大差 1.19 × 10⁻⁷（含 248 个开头有保留帧的折）。
  - vision：286 个视频里 284 个与 S1 逐位相同，另 2 个是 CT3-3 逐试次修正的试次。hands：279 个试次，c 手放错 0 次。session：合成色块会话的训练输入重建 = 控制时的策略输入（差 0）。
  - realtime：2 个检测线程与 S1 的检出一致率中位 0.974；R² 变化中位 −0.006 到 −0.019（7 个模型），最差 −0.17（p7_bp_cL 的 GMR）。S7 评分帧里有 3.1% 是在线拿不到 ŷ 的开头帧（c 手首次出现之前），记录，不改评估。
  - colour：色块 = p0 时与 MediaPipe 逐位相同；固定误差 0.3 s 时 R² 中位降 0.035，p2_cs_cL 最敏感（Direct-GB −0.27）。
  - 核对的多进程 worker 改为每个 1 线程（之前超额占用 CPU，session 训练超时）。

### O2 实时检测的左右手（CT2-1b·KP、CT3-1·KP）（2026-12-08 完成）
- 采集（裸手）：与 S1 完全相同的分配规则（按画面位置、合并重复、单手连续性），每个 trial 新检测器；画面右边缘排除区域可在页面设置（默认关）。
- 控制（a 手戴手套）：a 手由色块认定，c 手取不在色块处的检测（旧「锁定对侧手」逻辑），但左右一律按解剖学。
- 全部页面、文件、模型名里的左 / 右都是参与者自己的左右；会话文件夹的 `landmarks.npy` 槽位 0 = 左手、1 = 右手（与 S1 相同）。旧会话的槽位定义相反，读取旧会话时要换。
- **结果**：
  - 排除带作为页面参数（默认关），做法与 S1 相同：涂黑 + 丢弃（CO2-1，待用户确认）。
  - `check_online vision`：加 S1 的排除带后，p5_bp_02、p10_bp_01 与 S1 逐位相同，p2_bp_03 不加带也逐位相同；有 CT3-3 逐试次修正的两个试次如预期不同。
  - `check_online hands`：锁定对侧手、色块腕输入的 c 手在 5 个试次、两种 a 手上放错 0 次；旧会话按解剖学读回。
  - 见 steps.md「O2 记录」。

### O1 控制台搬进本仓库，策略核心换成 bgclean（CO1-1·REPO）（2026-12-08 完成）
- 照抄旧 `glove_console/` 的界面（`static/`、`web.py`）、会话（`session.py`、`recorder.py`）、稳压站（`regulator.py`）、色块（`wrist.py`）、摄像头（`vision.py` 的打开 / 交接部分）、状态机与安全（`console.py`）；放在本仓库 `glove_console/`。
- 重写：`online.py`（逐帧策略）用 `bgclean` 的预处理、特征、状态、阶段、学习器；`deploy.py`（训练）用 `bgclean` 的折内变换和模型；检测部分用本仓库 S1 的提取与分配代码。
- 模型集合：{Direct, Staged-T, Staged-rel} × {Linear, GMR} 和 Direct-GB（CT9-2、CT9-3、CT6-1、CT6-2）；去掉 Mirroring、Transformer、Staged-GB；在线 HMM 回退概率 10⁻¹²（CT7-2）。
- 核对：安全相关的每一条行为（上限 min(p_max, 200 kPa)、150 kPa/s、急停锁定、心跳 2 s、超压 0.3 s、串口断开、STANDALONE 禁止加压、采集页无气压路径）与旧版一致；用模拟稳压站跑一遍。
- **结果**：
  - 代码：`glove_console/` 照抄 + 重写 `online.py`、`deploy.py`、`config.py`、`check_online.py`；bgclean 加 `policy.py` 和逐帧检测 / 分配接口。重构后 S1、S7 逐位不变。
  - 安全机制 18 / 18（`out/online_check/safety.csv`）。安全相关的函数与旧版逐字相同。
  - 在线 = 离线冒烟测试：特征逐位相同，策略之差 ≤ 1.2 × 10⁻⁷。
  - 页面用录像跑通采集和试运行。
  - 说明见 `glove_console/README.md`，记录见 steps.md「O1 记录」，执行时的选择写在 decisions.md CO1-1 下。

### T14 图表与论文更新（2026-12-08 完成）
- 表：`results/` 下表 1–5（csv，另出一份 LaTeX 表格）。表 4 = 8 个模型 × 4 种节奏的 R²、RMSE 中位数，加上原始节奏下相对同学习器 Direct 的胜出单位数。附表：每折设定汇总。
- 图（`results/figures/`，pdf + png，绘图前读 dataviz 规范）：
  - 图 A 目标：典型单位全部试次按线性归一化时间、DBA 对齐各一张；6 个候选 4 个指标在 38 个单位上的分布。若 CT11-1a 判定删去候选比较，图 A 只保留 y 的轨迹。
  - 图 B 分段示例：典型单位逐试次的 rel / T 色带，叠加 y。
  - 图 C 分段比较：38 个单位 rel 与 T 的配对点（η²、在线追踪率）。
  - 图 D 主结果：原始节奏 8 个模型的 R²（单位点 + 箱线）。
  - 图 E 节奏稳健性：每个模型 4 种节奏的 R² 中位数与四分位距。
  - 图 F 示例预测：一个留出试次的 y 与各模型 ŷ，加阶段后验；原始节奏与暂停各一。
- 论文：按新结果更新 `docs/paper/methods_experiments.tex` 的数字和表；删去 Mirroring 段落和「三个参考基线」；按 CT6-2 改名；数据段的写法按 context.md 里用户最后定的措辞。
- **结果**：表 1–5、附表 S1（csv + LaTeX）和图 A–F（pdf + png + 数据 csv）在 `results/`；论文 tex 按新结果和 CT6-2、CT2-1b、CT3-1、CT4-1b、CT4-2、CT11-1a 更新，CT4-1b 的数据段写法暂用 chat 建议并标 TODO，待用户定；图 A 按 CT11-1a 只画 y。见 steps.md「S11 记录」。

#### T14.a 作图、制表搬进 p/（CT14-2·REPO；T14 的追加）（2026-12-08 完成）
- `scripts/s11_figures.py` → `p/figures.py`，`scripts/s11_tables.py` → `p/tables.py`，样式常量（颜色、字体、尺寸、`style()`）抽到 `p/style.py`；功能不变，图和表逐字节或逐像素与搬迁前一致（png 可能因元数据不同，核对数据 csv 和 pdf 文字即可）。
- 输出位置：`results/figures/` → `p/figures/`；`results/table{1..4}_*`、`tableS1_*` 的 csv / tex → `p/tables/`；`results/table5_stats.tex` 的排版也移到 `p/tables/`。统计脚本 `scripts/s10_stats.py` 的输出（`results/table5_stats.csv`、`results/seg_stats.csv`）留在 `results/`，`p/tables.py` 只读它们。
- `p/` 里不能有统计或分析计算：现在 `s11_tables.py` 里若有求中位数、计数这类汇总，可以保留（这是显示用的汇总），但检验、拟合、模型相关的计算不能放进来；发现的话移回分析脚本。
- 更新 `p/README.md` 的「计划的结构」为实际结构；CLAUDE.md 第 3 节、`data/README.md`、tex 里引用图表路径的地方一并改。方法详述不用改（由 chat 统一更新，见 context.md）。
- **结果**：`p/style.py`、`p/figures.py`、`p/tables.py`，输出在 `p/figures/`、`p/tables/`；`results/` 只留 `table5_stats.csv`、`seg_stats.csv`。表 1–3 的 csv 仍由 S2、S9 生成，只改输出目录（记录的选择）。搬迁前后 csv、png、params.json 逐字节相同，tex 只改文件头，pdf 只差生成时间。`p/README.md`、CLAUDE.md 第 3 节、`data/README.md`、tex 注释里的路径已改。见 steps.md「S11 记录」末条。

### T10 Direct-LSTM（CT10-1·MODEL）（2026-12-08 完成）
- 方法：论文 tex 的 Direct-LSTM 段；协议同方法详述 4.6 的 Transformer（预训练 8 人、验证 1 人、早停、n* ∈ {0, 25, 50, 100, 200}、3 个种子平均）。参照：旧 `analysis/paper_transformer.py`。
- 结构：线性 68 → 64，3 层单向 LSTM（隐藏 64，层间 dropout 0.1，零初始状态），LayerNorm，线性输出。
- 产出：并入 `out/s7/units.csv` 与 `pred/`；`out/s7/lstm_runs.csv`（每次运行的验证损失、n*）。
- 核对：参数量 104 449；预训练和验证集不含测试参与者。
- **结果**：30 次运行全部通过核对（参数量 104 449，预训练 / 验证不含测试人，因果差 < 5 × 10⁻⁷）；n* 25 / 50 / 100 为 15 / 9 / 6 次；R² 中位数原始 0.688、全局 0.615、局部 0.584、暂停 0.584（旧 0.670 / 0.620 / 0.556 / 0.595）；原始节奏高于 Direct-GB 19 / 38 个单位（旧 21）。因果检查放在 CPU 副本上（GPU cuDNN 整段与单步差约 10⁻⁴）。出处 `out/s7/lstm_runs.csv`、`out/s7/units.csv`，见 steps.md「S7 记录 · Direct-LSTM」。

### T13 统计（CT13-1·STAT、CT12-2a·EVAL）（2026-12-08 完成）
- 阶段对比：每种节奏 4 个对比（Linear、GMR 各自的 Staged-T、Staged-rel 对 Direct），单位差值在参与者内平均 → 10 人双侧 Wilcoxon → Holm（每种节奏一族）；报告差值中位数、改善的参与者数和单位数、rank-biserial。Direct-GB、Direct-LSTM 只描述。
- 分段比较：rel 与 T 的 η²、在线追踪率，同样做法，单独一族；只放在仓库里，不加进论文（CT12-2a）。
- 产出：`results/table5_stats.csv`、`results/seg_stats.csv`。
- **结果**：R² 的 16 个阶段对比单位差中位数全为正，Holm 后只有局部节奏 Staged-T-GMR 显著（p_Holm 0.039）；RMSE 6 个显著；分段：η² T 更高（p 0.004），在线追踪率 rel 更高（10/10 人，p 0.002）。R² 与 RMSE 各自成族（记入 CT13-1 执行细节）。出处 `results/table5_stats.csv`、`results/seg_stats.csv`，见 steps.md「S10 记录」。

#### T13.a 统计改为只检验 R²（CT13-2·STAT；T13 的修改）（2026-12-08 完成）
- `scripts/s10_stats.py`：阶段对比只对 R² 做 Wilcoxon + Holm（每种节奏一族 4 个）；RMSE 只给两模型中位数、单位差中位数和改善的参与者 / 单位数，不算 p。分段检验（CT12-2a）不变。重新生成 `results/table5_stats.csv`、`.tex`，以及 `s11_tables.py` 里引用它的部分。
- tex：
  - 统计段改为「R² 为预先指定的检验指标，RMSE 描述性报告」，删去「R² 与 RMSE 各自成族」。
- 方法详述 5.7 同步；steps.md「S10 记录」补一段；本条放到「已完成」T13 下。
- **结果**：`s10_stats.py` 只对 R² 做 Wilcoxon + Holm，RMSE 行只有中位数和改善数（p 留空）；表 5 的注、tex 统计段、方法详述 5.7 同步。T3.b 数据下 R² 的结果与改之前逐位相同：Holm 后 5 / 16 显著（Staged-T-Linear 在原始、全局、暂停，暂停的 Staged-rel-Linear、Staged-T-GMR）。加单元测试 `test_paired_test_descriptive`。见 steps.md「S10 记录」末条。

### T12 分段比较 rel 与 T（CT12-1·EVAL、CT12-2a·EVAL）（2026-12-08 完成）
- 方法：方法详述 5.3 中与 rel、T 有关的部分。参照：旧 `analysis/paper_segmentation.py`。
- 每个单位用全部试次拟合 rel 分段（k_rel）和同 k 的 T；AMI(rel, T)（逐试次，单位内平均）；η²（每个试次计分帧，rel 与同段数 T）；在线追踪率（从 `out/s7/pred/` 读 Staged-rel 与 Staged-T 门控的 argmax γ，与该试次离线标签比较，全部帧，原始节奏）。
- 产出：`results/table3_segmentation.csv`、图 B、图 C 的数据。
- **结果**：AMI(rel, T) 0.654；η² rel 0.539、同段数 T 0.628（rel 更高 5/38）；在线追踪率 Staged-rel 0.924、Staged-T 0.765（rel 更高 37/38）；与旧版 0.669 / 0.542 / 0.631 / 0.891 / 0.729 一致（`results/table3_segmentation.csv`）。

#### T12.a 分段比较去掉 η²（CT12-2b·EVAL；T12 的修改）（2026-12-08 完成）
- `scripts/s9_segmentation.py`：不再计算、输出 η²（`eta2_rel`、`eta2_T`、`units_eta2_rel_gt_T`），只保留 AMI(rel, T) 和在线追踪率；`scripts/s10_stats.py` 的分段检验只剩在线追踪率一项（单独一族，只放仓库）；`scripts/s11_tables.py` 表 3 去掉 η² 一行；`scripts/s11_figures.py` 图 C 改为两栏：左栏 38 个单位的 AMI(rel, T) 分布（点 + 中位数），右栏在线追踪率 rel 与 T 的配对点（保持现样）。
- tex 和方法详述 5.3 里凡提到 η² 的地方一并删去（tex 的 Methods / Experiments 现在没有 η²，确认即可）。
- 改完重新生成 S9 分段比较、S10、S11 的输出；T3.b 之后会再生成一次。steps.md「S9 记录 · 分段比较」补一句 CT12-2b；本页 T12.a 移到「已完成」。
- **结果**：η² 从 S9 分段比较、分段检验、表 3、图 C 去掉；图 C 左栏改为 AMI(rel, T) 的分布。用 T3.a 的数据重新生成，AMI 0.669、追踪率 rel 0.925 / T 0.774（37 / 38）不变，追踪率检验 p = Holm p = 0.002。tex 本来就没有 η²；方法详述 5.3、5.7 删去 η²。T3.b 的结果用改后的脚本生成。见 steps.md「S9 记录 · 分段比较」末条。

### T11 目标候选（CT11-1a·TGT）（2026-12-08 完成）
- 方法：方法详述 5.4。参照：旧 `analysis/target_candidates.py`、`analysis/target_ceiling.py`。
- 每个单位：DBA 对齐后的一致性 C、粗糙度、噪声上限 R²_max、Direct-GB R²（留一试次、原始节奏，用 T9 的框架，PCA1 候选在训练试次上重新拟合）。
- 产出：`results/table2_target_candidates.csv`、图 A 的数据。
- 按 CT11-1a 判断：拇指–四指距离是否一致性中位数最高。结论写进 steps.md，不重跑任何模型。
- **结果**：一致性中位数 PCA1 0.751、y 0.746、四指屈曲 0.674；按 CT11-1a 论文删去候选比较、图 A 只画 y（判定边缘：均值、逐单位配对 26/38、单位内最高 20 对 6 都是 y 领先，见 context.md 未决问题）。y 的 Direct-GB R² 0.691 与 S7 逐单位相同；R²_max 0.997–0.999（`results/table2_target_candidates.csv`）。

### T9 S7：6 个主模型和 Direct-GB（CT9-2·MODEL、CT9-3·MODEL）（2026-12-08 完成）
- 方法：方法详述 4.5–4.6 与论文 tex 的 Direct and Phase-Conditioned Prediction Models。参照：旧 `analysis/paper_models.py`、`requests/R02/r02_analysisB.py`。
- 模型：Direct / Staged-T / Staged-rel × Linear / GMR，加 Direct-GB。Staged-Linear 输入 [x, S, x⊗γ]；Staged-GMR 复用本折 Direct-GMR 的 GMM，按训练帧责任度估计 w_{k|j}（κ = 10），运行时 w_k(t) = Σ_j γ_t(j) w_{k|j}。
- 每折拟合一次，预测 4 种节奏。
- 产出：`out/s7/units.csv`（单位 × 模型 × 节奏的 R²、RMSE）、`out/s7/folds.csv`（每折 s、k、保留列数、α、GMR 的 K）、`out/s7/pred/`（每个测试试次、每种节奏的逐帧 y、ŷ、掩码、γ，以及原始节奏下该试次的离线标签）。
- 核对：w_{k|j} 全取 w_k 时 Staged-GMR 与 Direct-GMR 预测逐位相同；GMR 的 K 是否每折都是 6；与旧版 6.3 的量级对照。
- **结果**：558 折全部 GMR K = 6、EM 收敛；Staged-GMR 退化核对最大差 1.1e-15。原始节奏 R² 中位数 Direct-Linear 0.633、Staged-T-Linear 0.676、Staged-rel-Linear 0.645、Direct-GMR 0.603、Staged-T-GMR 0.610、Staged-rel-GMR 0.626、Direct-GB 0.691（`out/s7/units.csv`）；都比旧版高 0.01–0.07，差别集中在受 CT2-1b、CT3-1、CT4-1b 影响的参与者（steps.md「S7 记录」）。

### T8 S8：评估协议与节奏扰动（2026-12-08 完成）
- 方法：方法详述 5.1、5.2、5.6。参照：旧 `analysis/paper_data.py` 的扰动、`Multifeature/time_warp_test.py`。
- 留一试次折、评分掩码 m(t)、R² 和 RMSE（每个单位 × 模型 × 节奏，计分帧合并）；三种扰动的 σ 与 𝒲，扰动后从原始像素关键点重做因果预处理、特征、状态（用本折的 s 和变换），目标对 y 做 𝒲。种子 crc32("p|task|cL 或 cR") mod 2³¹，按试次顺序、每个试次内全局 / 局部 / 暂停的顺序抽取（单位改名后种子与旧版不同，记在文档里）。
- 核对：原始节奏 σ 为恒等；三种扰动的长度符合 5.6；同一单位两次运行扰动相同。
- **结果**：扰动按单位缓存在 `out/s8/`；长度全部符合 5.6、可复现；种子串改为 cL / cR（与旧版抽样不同）；21 个测试通过。记录见 steps.md「S8 记录」。R²、RMSE 的合并计算在 T9 使用。

### T7 S6：阶段（CT7-1·PHASE、CT6-2·NAME）（2026-12-08 完成）
- 方法：方法详述 4.2–4.4（只做 rel 和 T）。参照：旧 `Multifeature/ordered_segmentation.py`、`analysis/paper_models.py` 的 k 选择、`Multifeature/cross_hand_test.py` 的 `OrderedHMMGate`。
- k_rel：每个单位用全部试次选一次（K = 2–6，5 折种子 0，NLL，Kneedle）；有序分段在 [𝐳_rel, φ] 上；T 是同 k 的等时切分；在线 HMM 输入 𝐳_rel。
- 产出：`out/s6/k.csv`（每个单位的 k_rel 与 NLL 曲线）；方法详述 4.2–4.4 改写。
- 核对：k 的分布（旧版 k_f2 = 3/4/5 为 13/19/6 个单位，只作对照）；抽 3 个单位画离线标签和在线后验。
- **结果**：k_rel 为 3 / 4 / 5 的单位 18 / 17 / 3 个，29 / 38 与旧 k_f2 相同；38 个单位的留出 NLL 都单调下降；示例图 `out/s6/examples.png`。记录见 steps.md「S6 记录」。

#### T7.a 论文写明在线 HMM 的回退下限（CT7-2·PHASE；T7 的修改）（2026-12-08 完成）
- tex：
  - 在线 HMM 段（"with $a_{ij} = 0$ for $j < i$ and $a_{kk} = 1$"）改为写明转移矩阵在对数域加 10⁻¹² 的下限，使后验在观测证据极强时可以回到前面的阶段（离线分段仍严格单调，不改）。
- 方法详述 4.4 同步；steps.md「S6 记录」补一句；本条放到「已完成」T7 下。
- **结果**：tex 的在线前向滤波公式改用 $\tilde a_{ij} = a_{ij} + 10^{-12}$（对数域），公式后加一句：对数似然比超过约 ln 10¹² ≈ 27.6 时后验可回到前面的阶段，用于纠正过早的前进，离线分段仍严格单调。方法详述 4.4、steps.md「S6 记录」末条同步。代码不变。

### T6 S5：特征与状态（CT7-1·PHASE、CT6-1·FEAT、CT6-2·NAME）（2026-12-08 完成）
- 方法：方法详述 3.2–3.5（只保留 F1 的 30 个静态量作 c 手姿态）。参照：旧 `requests/R02/r02_features.py`、`analysis/paper_data.py` 的 assemble、`analysis/paper_models.py` 的 `State` / `state_x`。
- 与 s 无关的逐试次量缓存；需要 s 的部分（𝐟_rel 的距离、速度，q(t)）按给定 s 组装。
- 每折拟合的变换做成对象：𝐳_rel（去冗余 → 稳健标准化 → PCA 8）、𝐳_post（z 标准化 → PCA 8）、𝐱_wr（z 标准化），再加滞后 3、6 帧和 1 s EMA → 72 维状态；q(t) 68 维（c 为左手的单位先水平镜像，按解剖学重新核对这一条）。
- 产出：模块和缓存；方法详述 3.1–3.5 按新名字改写。
- 核对：因果性测试；用一个单位全部试次拟合一次，看 𝐟_rel 保留列数（旧版 16–19）和 PCA 解释方差。
- **结果**：特征缓存 `out/s5/`；𝐟_rel 保留 16–19 列（旧版 16–19），𝐳_rel 解释 84–91% 方差；s 与旧版逐单位比值中位 1.002；cL 镜像后手坐标轴与 cR 一致（37 / 38）；16 个测试通过。记录见 steps.md「S5 记录」。

### T5 S3、S4：逐试次预处理与目标（2026-12-08 完成）
- 方法：方法详述 2.1–2.6、3.6。参照：旧 `analysis/paper_data.py`（像素换算、因果与离线预处理、目标）、`analysis/target_candidates.py`（候选）、`analysis/target_ceiling.py`（未滤波候选）。
- 每个保留试次、每只手：像素坐标、检测指示、因果关键点 p(t)、离线关键点 p^off(t)、目标 y 和 6 个候选（离线），以及噪声上限要用的未滤波候选。
- 产出：`out/s3/<trial_id>.npz`。
- 核对：SG 系数、尾窗 / 中心 Hampel、前后向 EMA 的单元测试；因果性测试（截掉第 t 帧以后的数据，因果通路前 t 帧的值逐位不变）；y 和候选的范围与分布。
- **结果**：279 个试次的 `out/s3/<trial_id>.npz`；15 个单元测试通过（含因果性截断测试）；每单位 y 的标准差与旧版相关 0.962、比值中位 1.002。记录见 steps.md「S3、S4 记录」。

### T4 S2：试次筛选与单位（CT4-1a·DATA、CT4-1b·DATA、CT4-2·NAME）（2026-12-08 完成）
- 每组先去掉时长不到本组中位数一半的试次（中位数用全部录制），再多于 15 个时按「两手都检出的帧占比」保留最高的 15 个（相同取编号小的）。
- 产出：`out/s2/trials.csv`（每个视频：是否保留、原因、时长、两手检出率）；`out/s2/units.csv`（38 个单位，`p3_bp_cL` 格式，c 槽位、a 槽位、试次列表）；`results/table1_dataset.csv`（每组：试次数、时长中位 [范围]、左右手检出率）。
- 核对：保留的试次总数（预计 279）、每组 11–15 个；列出被去掉的试次及原因。
- **结果**：279 个试次（39 642 帧），每组 11–15 个，38 个单位；去掉 p1_bp_02（短）和按两手检出率缩减的 p1_bp_15、p2_bp_07、p2_bp_09、p2_bp_10、p2_bp_15、p10_cs_13。记录见 steps.md「S2 记录」。

### T3 S1 收尾：实验人员的手（CT3-1·KP）（2026-12-08 完成）
- 出一页截图：原始画面右边缘附近的检测（`out/s1` 原始检测里 x 在最右 10% 或 p5 的 0.8–0.93），每个受影响参与者几帧，标出检测框。
- 按参与者定排除区域（原始画面的 x 下限），在分配左右手之前丢弃区域内的检测，`--reassign` 重算。
- 判断：参与者自己的手是否被误删（检出率下降的试次逐个看）；跳变帧（39）是否明显减少。不奏效就按 CT3-1 不处理，在 steps.md 写明。
- 产出：`out/s1/` 更新；`params.json` 记录区域；steps.md「S1 记录」补一段。
- **结果**：p1、p3、p5、p8、p9、p10 排除原始画面 x > 0.90 的检测（878 个，都是实验人员的手），跳变 39 → 6，采用。p5 里 0.78–0.86 的检测是参与者的左手，以前被按位置分成右手，现在改对。约 65 帧被单手规则分错；p5 被占掉名额的手找不回来（可选：涂黑后重跑，见 context.md）。记录见 steps.md「T3」。

#### T3.a p5 涂黑后重跑检测，再重算到图表（CT3-2a·KP；原编号 T15）（2026-12-08 完成）
- 做法：S1 提取加一个遮挡选项（如 `--mask-right 0.90 --participants p5`）：在原始（未翻转）帧上把 x ≥ 0.90 W 的竖带填成黑色，再按原流程翻转、送 MediaPipe。只重跑 p5 的 30 个视频；遮挡参数写进 `out/s1/params.json`。之后 `--reassign`：CT2-1b 的分配和 CT3-1 的区域排除照旧（p5 的排除区域保留作兜底）。
- 先核对遮挡本身：
  - 参与者自己的手没有被遮掉：p5 在原始 x 0.78–0.86 的检测（把瓶子放到点 2 的左手，T3 记录 214 个）应当还在或更多；逐试次比较 p5 每只手的检出帧，若有试次下降，抽帧看原因。
  - 实验人员的手不再被检出：遮挡后 x > 0.86 的检测还剩多少；若还有（手指伸到 0.90 以内），可以把遮挡起点在 0.88–0.92 内调整，调整和原因写进记录。
  - 报告 p5 每只手的未检出率、两手都检出率（前 / 后），以及 T3 记录里 8 个 p5 试次开头约 65 帧分错是否消失。
- 然后按原样从 S2 重算到 T14（T4–T14 的脚本和参数都不改；统计和 HMM 的改动在 T13.a、T7.a 做，这里先不改）。重算范围是 S2 之后的全部数据：试次筛选、预处理与目标、特征、k_rel 与阶段、节奏扰动缓存、T9 全部模型、T10 Direct-LSTM（预训练含 p5，全部 30 次运行都要重跑）、T11–T14。
- 核对：
  - S2：p5 的试次集合是否变化（p5 bp、cs 原来都是 15 个，预计不变）。
  - 除 Direct-LSTM 外，不含 p5 的 34 个单位在 T9 的结果应当与之前逐位相同（Direct-LSTM 的预训练包含 p5，会变）；k_rel、T11、T12 中不含 p5 的单位同样应不变。
  - 列出 p5 的 4 个单位前后的 R²（各模型、各节奏）和 38 个单位中位数的变化。
- 论文：tex 手部跟踪段加一句遮挡说明（例如 "For one participant, the image region occupied by the experimenter was masked before hand tracking."），数字按新结果更新。
- 论文（CT11-1b·TGT）：恢复 T14 删去的目标候选一节和表 2（tex 注释里留着），按重跑后的 T11 结果更新数字；写法按 CT11-1b：表里如实列出各候选的一致性中位数，正文用均值一致性、逐单位比较、Direct-GB R²、粗糙度说明为什么用 y，不写「y 的一致性中位数最高」（除非重跑后确实最高）。图 A 恢复 6 个候选 4 个指标的分布面板。
- 完成后：steps.md 加「T3.a 记录」；context.md 更新；本页 T3.a 移到「已完成」。
- **结果**：p5 的 30 个视频涂黑后重跑，实验人员的手不再被检出（630 → 0），p5 bp 右手未检出 41.4% → 30.1%；遮挡起点保持 0.90。S2–S11 重算：试次不变，不含 p5 的 34 个单位除 Direct-LSTM 外逐位不变，k_rel 17 / 18 / 3；7 个非 LSTM 模型的 R² 中位数不变，Direct-LSTM 0.688 → 0.699；Holm 后 R² 没有显著的阶段对比（原 1 个），RMSE 4 个（原 6 个），方向不变。开头的左右分错没有消失（CT2-1b 单手规则，未决）。tex 加遮挡说明、恢复候选一节和表 2、图 A 加回候选面板；PCA1 的 Direct-GB R² 中位数反超 y 0.001，tex 写「持平、均值和逐单位领先」，待用户确认。见 steps.md「T3.a 记录」、context.md「T3.a 的记录」。

#### T3.b 其余有实验人员干扰的参与者也涂黑后重跑（CT3-2b·KP、CT3-3·KP；T3 的追加）（2026-12-08 完成）
- 范围：p1、p3、p8、p9、p10 的全部视频（17 + 30 + 29 + 30 + 31 = 137 个），即 CT3-1 设了排除区域的其余 5 人（CT3-1 排除 p1 17、p3 18、p8 45、p9 88、p10 80 个检测）。p2、p4、p6、p7 不涂黑：p2 画面右缘的 10 个检测是参与者自己的手，其余三人没有右缘检测。p5 已在 T3.a 做过，不重跑。
- 做法同 T3.a：`MASK_X_MIN` 加这 5 人（0.90），只对这些视频重跑 S1，再 `--reassign`；S2–S11 的脚本和参数不改（统计仍用 T13 的脚本，CT13-2 的改动在 T13.a 做），从 S2 重算到 S11，Direct-LSTM 30 次运行全部重跑。
- 核对：
  - 每人遮挡前后：原始 x > 0.86 的检测、CT3-1 排除的检测、每只手的未检出率和两手都检出率；检出帧减少的试次抽帧看原因。参与者自己的手有关键点落在遮挡带里的帧（T3.a 之后的检测里只有 p3 有 3 帧）要看是否被切掉。
  - S2：试次集合是否变化（p1 bp、p10 cs 按两手检出率挑选，可能变）。
  - 不涂黑的 p2、p4、p5、p6、p7 的单位，除 Direct-LSTM 外 k_rel、T9、T11、T12 应逐位不变。
  - 列出 5 人各单位前后的 R²（各模型、原始节奏，全部节奏存文件）和 38 个单位中位数、胜出单位数、统计的变化。
- 论文：tex 手部跟踪段的遮挡那句改为覆盖这 6 人（不再说 "for one participant"），数字按新结果更新。
- 完成后：steps.md 加「T3.b 记录」；context.md、方法详述 1.2 更新；本条放到「已完成」T3 下。
- **结果**：137 个视频涂黑后重跑，原始 x > 0.86 的检测 252 → 2，CT3-1 排除的检测 248 → 0。看图发现两处检测错误，按 CT3-3 逐试次修正（待用户确认）：p3_bp_06 去掉实验人员伸进来的手（排除框，27 个检测）；p9_bp_04 从第 40 帧起遮挡（从第 0 帧遮挡会弄坏握瓶左手的拟合）。S2：p10_cs_12 换成 p10_cs_13，279 个试次；被辅助手未检出率中位数 5.1% → 3.5%。不涂黑的 20 个单位除 Direct-LSTM 外逐位不变。k_rel 15 / 18 / 5；原始节奏 R² 中位数 Direct-Linear 0.647、Staged-T-Linear 0.681、Staged-rel-Linear 0.686、Direct-GB 0.693、Direct-LSTM 0.683。T13 的脚本下 Holm 后 R² 有 5 个显著的阶段对比。p3_bp_cR 提高 0.42；p9_bp 两个单位下降，原因是新检出的握瓶帧难预测。tex 的遮挡句改为 6 人，其余数字和目标候选段按新结果更新（PCA1 的 R² 中位数 0.711 高于 y 0.693，写成「低于 PCA1」）。见 steps.md「T3.b 记录」。

### T2 实现并运行 S1 关键点提取（2026-12-08 完成）
方法：方法详述 1.2；旧实现只作参照：`Multifeature/landmark_extractor.py`（`extract_landmarks`、`_parse_result`、`correct_handedness_by_continuity`）和 `Multifeature/pipeline.py`。

- 参数：MediaPipe Hand Landmarker（tasks API，VIDEO 模式），每个视频新建一个检测器，单线程；最多 2 只手，检测、跟踪置信度阈值都是 0.5；每帧 BGR→RGB 后水平翻转；时间戳 `int(帧号 × 1000 / 容器帧率)`；模型 `data/hand_landmarker.task`，启动时核对 sha256。
- 左右手连续性校正：按方法详述 1.2 走一遍帧，用 21 点均值作为每个槽上一次的位置。
- **待用户确认（CT2-1a）**：旧代码的两处行为——
  1. 同一帧两只手被标成同一侧时，后一只覆盖前一只（丢一只手）。
  2. 两个槽都出现过之前，单手帧会被分到唯一有历史的那个槽（距离对另一个槽按无穷大算）。
  选项 A 照旧复现；选项 B 修正（冲突时保留两只手并按连续性分配，无历史时按 x 位置；另一个槽没有历史时信任 MediaPipe 标签），并统计受影响的帧数。chat 里推荐 B。→ **已定（2026-12-08）：B，并保留 MediaPipe 原始检测**（decisions.md CT2-1a）。
- 输出：
  - `out/s1/<trial_id>.npz`：`raw`（T × 2 × 21 × 3，float32，归一化坐标，槽 0 = 左手、槽 1 = 右手，未检测为 0）、`detected`（T × 2，bool）、`width`、`height`、`fps_container`、MediaPipe 原始标签与置信度、`swapped` / `reassigned` / `collision`（T，bool）。
  - `out/s1/summary.csv`：每个试次每只手的检出率、交换帧数、重分配帧数、冲突帧数。
  - `out/s1/params.json`：全部参数、模型 sha256、库版本。
- 核对：每个 npz 的帧数等于 manifest 的 `n_frames`；报告检出率分布。**待用户确认**：用户本地若还有旧关键点（旧仓库 `p*/output/landmarks/`），另写一个只读的对照脚本（不进流程），比较新旧检出率和坐标差。→ **已定（2026-12-08）：不写。**
- 完成后：steps.md 的 S1 改为「已实现 / 已核对」并写记录；decisions.md 写 CT2-1a。
- **结果（2026-12-08）**：已实现并跑完 286 个视频，自检通过，记录和结果表见 steps.md「S1 记录」。核对中发现 CT2-1a 的规则仍会整段分反，且 MediaPipe 镜像后的标签与解剖学相反；用户随后决定 CT2-1b（取代 CT2-1a）：左右一律按解剖学（原始画面左侧是右手），两只手按位置分，单手沿用旧的连续性规则，并合并重复检测。槽位 0 = 解剖学左手、1 = 解剖学右手。留下一个待定问题：实验人员的手被检出（主要在 p5）。

### T1 运行 S0（2026-12-08 完成）
- 命令：`.venv\Scripts\python scripts\s0_inventory.py`
- 核对：286 个视频、19 组；1920×1080 的 17 个（p2 bp，除 9、10 号）；时长 1.33–12.47 s；解码帧数与文件头一致（会话环境的结果见 steps.md「S0 记录」）。不一致就停下报告。
- 结果：全部一致，并与旧关键点文件的逐视频帧数一致；记录见 steps.md「S0 记录」的本地运行一条。

### T0.a 代码、tex 和结果文件里的旧 C 编号换成新编号（不改功能、不重跑）（2026-12-08 完成）
- 2026-12-08 起决策按任务编号（如 C13 → CT3-1、C12 → CT2-1b），对照表在 decisions.md「旧编号对照」。把 `bgclean/`、`scripts/`、`tests/`、`docs/paper/methods_experiments.tex`（注释）、`results/` 里生成文件的说明文字（如 `params.json`、LaTeX 文件头）中的 C00–C27 换成新编号；生成文件的说明改脚本后随下一次生成更新即可。只改注释和说明，不改任何计算。在手头任务（T12.a、T3.b）的提交里一起做或单独一个提交都可以。
- **结果**：`bgclean/`、`scripts/` 和 tex 注释里的 84 处旧编号按 decisions.md 的对照表替换；T3.b 新写的 C27 是 CT3-3（对照表里的 C27 是 CT12-2b）。`tests/` 里没有旧编号。`results/` 里生成的文件随 T3.b 重新生成，已经没有旧编号。和 T3.b 同一个提交。
