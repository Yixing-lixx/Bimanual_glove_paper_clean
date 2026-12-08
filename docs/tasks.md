# 交接队列（chat → Claude Code）

**更新于 2026-12-08（T15 写入）。** 分工：在 Claude chat 里讨论并确认每一步（结论写进 steps / decisions）；本地 Claude Code 按本页逐条执行，跑完更新 steps.md 的状态和记录、context.md，并把本页对应条目移到「已完成」。

规则：
- 只做本页「待执行」里的条目，按顺序做。条目里标「待用户确认」的点，开始写代码前先问用户，答案写进 decisions.md。
- 方法细节以方法详述和 decisions.md 为准；本页只写要做什么、产出什么、怎么核对。
- 结果文件不入库；数字写进 steps.md 的记录时注明出处文件。

## 本地准备（第一次；2026-12-08 已在用户本机完成）

1. `git clone https://github.com/Yixing-lixx/Bimanual_glove_paper_clean`
2. Python 3.12 虚拟环境：`python -m venv .venv`；先装 CUDA 12.1 版 torch：`.venv\Scripts\pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121`，再 `.venv\Scripts\pip install -r requirements.txt`。OpenCV 只装 `opencv-contrib-python==5.0.0.93`（见 context.md「运行环境」）。
3. 把旧仓库根目录的 `hand_landmarker.task` 复制到 `data/`（sha256 应以 `fbc2a30080c3` 开头）。
4. 把原始视频（只要 mp4）复制到 `data/videos/`（里面是 `p1/`…`p10/`），设环境变量 `BG_VIDEO_ROOT` 指向它。

## 待执行

总目标：离线评估做完，产出 `results/` 里的表 1–5、图 A–F（清单在本节末尾）。中间数据放 `out/`（不入库）；最终表、图和它们的数据 csv 放 `results/`（入库，用户决定，2026-12-08）。

通用要求（每个任务都适用）：
- 方法以方法详述和 decisions.md 为准；旧代码只作参照（标出的旧文件在旧仓库 `a7bbdc8`），照抄时改成新命名（C10）和解剖学左右（C12、C15）。
- 每做完一个任务：steps.md 对应步骤改状态并写「Sx 记录」（参数、出处文件、检查结果、与旧版对照）；方法详述对应章节按新决策改写；本页条目移到「已完成」；一次提交。
- 能逐试次算、与折无关的量算一次缓存起来；按单位、按折的量在运行时算。每只手（L、R）都存，单位只是选哪只当 c。
- 与旧版对照时记住：C01/C14、C12、C13、C05 都会让数字和旧版不同，对照只看量级和趋势。

### T15 p5 涂黑后重跑检测，再重算到图表（C18·KP）
- 做法：S1 提取加一个遮挡选项（如 `--mask-right 0.90 --participants p5`）：在原始（未翻转）帧上把 x ≥ 0.90 W 的竖带填成黑色，再按原流程翻转、送 MediaPipe。只重跑 p5 的 30 个视频；遮挡参数写进 `out/s1/params.json`。之后 `--reassign`：C12 的分配和 C13 的区域排除照旧（p5 的排除区域保留作兜底）。
- 先核对遮挡本身：
  - 参与者自己的手没有被遮掉：p5 在原始 x 0.78–0.86 的检测（把瓶子放到点 2 的左手，T3 记录 214 个）应当还在或更多；逐试次比较 p5 每只手的检出帧，若有试次下降，抽帧看原因。
  - 实验人员的手不再被检出：遮挡后 x > 0.86 的检测还剩多少；若还有（手指伸到 0.90 以内），可以把遮挡起点在 0.88–0.92 内调整，调整和原因写进记录。
  - 报告 p5 每只手的未检出率、两手都检出率（前 / 后），以及 T3 记录里 8 个 p5 试次开头约 65 帧分错是否消失。
- 然后按原样从 S2 重算到 T14（T4–T14 的脚本和参数都不改；统计和 HMM 的改动由紧接着的 T16 做，T15 里先不改）。重算范围是 S2 之后的全部数据：试次筛选、预处理与目标、特征、k_rel 与阶段、节奏扰动缓存、T9 全部模型、T10 Direct-LSTM（预训练含 p5，全部 30 次运行都要重跑）、T11–T14。
- 核对：
  - S2：p5 的试次集合是否变化（p5 bp、cs 原来都是 15 个，预计不变）。
  - 除 Direct-LSTM 外，不含 p5 的 34 个单位在 T9 的结果应当与之前逐位相同（Direct-LSTM 的预训练包含 p5，会变）；k_rel、T11、T12 中不含 p5 的单位同样应不变。
  - 列出 p5 的 4 个单位前后的 R²（各模型、各节奏）和 38 个单位中位数的变化。
- 论文：tex 手部跟踪段加一句遮挡说明（例如 "For one participant, the image region occupied by the experimenter was masked before hand tracking."），数字按新结果更新。
- 论文（C20·TGT）：恢复 T14 删去的目标候选一节和表 2（tex 注释里留着），按重跑后的 T11 结果更新数字；写法按 C20：表里如实列出各候选的一致性中位数，正文用均值一致性、逐单位比较、Direct-GB R²、粗糙度说明为什么用 y，不写「y 的一致性中位数最高」（除非重跑后确实最高）。图 A 恢复 6 个候选 4 个指标的分布面板。
- 完成后：steps.md 加「T15 记录」；context.md 更新；本页 T15 移到「已完成」。

### T16 统计改为只检验 R²，论文写明 HMM 回退下限（C21·STAT、C22·PHASE；在 T15 之后做，不重跑模型）
- `scripts/s10_stats.py`：阶段对比只对 R² 做 Wilcoxon + Holm（每种节奏一族 4 个）；RMSE 只给两模型中位数、单位差中位数和改善的参与者 / 单位数，不算 p。分段检验（C17）不变。重新生成 `results/table5_stats.csv`、`.tex`，以及 `s11_tables.py` 里引用它的部分。
- tex：
  - 统计段改为「R² 为预先指定的检验指标，RMSE 描述性报告」，删去「R² 与 RMSE 各自成族」。
  - 在线 HMM 段（"with $a_{ij} = 0$ for $j < i$ and $a_{kk} = 1$"）改为写明转移矩阵在对数域加 10⁻¹² 的下限，使后验在观测证据极强时可以回到前面的阶段（离线分段仍严格单调，不改）。
- 方法详述 4.4、5.7 同步；steps.md「S10 记录」补一段；本页 T16 移到「已完成」。

## 已完成

### T14 图表与论文更新（2026-12-08 完成）
- 表：`results/` 下表 1–5（csv，另出一份 LaTeX 表格）。表 4 = 8 个模型 × 4 种节奏的 R²、RMSE 中位数，加上原始节奏下相对同学习器 Direct 的胜出单位数。附表：每折设定汇总。
- 图（`results/figures/`，pdf + png，绘图前读 dataviz 规范）：
  - 图 A 目标：典型单位全部试次按线性归一化时间、DBA 对齐各一张；6 个候选 4 个指标在 38 个单位上的分布。若 C16 判定删去候选比较，图 A 只保留 y 的轨迹。
  - 图 B 分段示例：典型单位逐试次的 rel / T 色带，叠加 y。
  - 图 C 分段比较：38 个单位 rel 与 T 的配对点（η²、在线追踪率）。
  - 图 D 主结果：原始节奏 8 个模型的 R²（单位点 + 箱线）。
  - 图 E 节奏稳健性：每个模型 4 种节奏的 R² 中位数与四分位距。
  - 图 F 示例预测：一个留出试次的 y 与各模型 ŷ，加阶段后验；原始节奏与暂停各一。
- 论文：按新结果更新 `docs/paper/methods_experiments.tex` 的数字和表；删去 Mirroring 段落和「三个参考基线」；按 C10 改名；数据段的写法按 context.md 里用户最后定的措辞。
- **结果**：表 1–5、附表 S1（csv + LaTeX）和图 A–F（pdf + png + 数据 csv）在 `results/`；论文 tex 按新结果和 C10、C12–C16 更新，C14 的数据段写法暂用 chat 建议并标 TODO，待用户定；图 A 按 C16 只画 y。见 steps.md「S11 记录」。

### T10 Direct-LSTM（C06·MODEL）（2026-12-08 完成）
- 方法：论文 tex 的 Direct-LSTM 段；协议同方法详述 4.6 的 Transformer（预训练 8 人、验证 1 人、早停、n* ∈ {0, 25, 50, 100, 200}、3 个种子平均）。参照：旧 `analysis/paper_transformer.py`。
- 结构：线性 68 → 64，3 层单向 LSTM（隐藏 64，层间 dropout 0.1，零初始状态），LayerNorm，线性输出。
- 产出：并入 `out/s7/units.csv` 与 `pred/`；`out/s7/lstm_runs.csv`（每次运行的验证损失、n*）。
- 核对：参数量 104 449；预训练和验证集不含测试参与者。
- **结果**：30 次运行全部通过核对（参数量 104 449，预训练 / 验证不含测试人，因果差 < 5 × 10⁻⁷）；n* 25 / 50 / 100 为 15 / 9 / 6 次；R² 中位数原始 0.688、全局 0.615、局部 0.584、暂停 0.584（旧 0.670 / 0.620 / 0.556 / 0.595）；原始节奏高于 Direct-GB 19 / 38 个单位（旧 21）。因果检查放在 CPU 副本上（GPU cuDNN 整段与单步差约 10⁻⁴）。出处 `out/s7/lstm_runs.csv`、`out/s7/units.csv`，见 steps.md「S7 记录 · Direct-LSTM」。

### T13 统计（C07·STAT、C17·EVAL）（2026-12-08 完成）
- 阶段对比：每种节奏 4 个对比（Linear、GMR 各自的 Staged-T、Staged-rel 对 Direct），单位差值在参与者内平均 → 10 人双侧 Wilcoxon → Holm（每种节奏一族）；报告差值中位数、改善的参与者数和单位数、rank-biserial。Direct-GB、Direct-LSTM 只描述。
- 分段比较：rel 与 T 的 η²、在线追踪率，同样做法，单独一族；只放在仓库里，不加进论文（C17）。
- 产出：`results/table5_stats.csv`、`results/seg_stats.csv`。
- **结果**：R² 的 16 个阶段对比单位差中位数全为正，Holm 后只有局部节奏 Staged-T-GMR 显著（p_Holm 0.039）；RMSE 6 个显著；分段：η² T 更高（p 0.004），在线追踪率 rel 更高（10/10 人，p 0.002）。R² 与 RMSE 各自成族（记入 C07 执行细节）。出处 `results/table5_stats.csv`、`results/seg_stats.csv`，见 steps.md「S10 记录」。

### T12 分段比较 rel 与 T（C08·EVAL、C17·EVAL）（2026-12-08 完成）
- 方法：方法详述 5.3 中与 rel、T 有关的部分。参照：旧 `analysis/paper_segmentation.py`。
- 每个单位用全部试次拟合 rel 分段（k_rel）和同 k 的 T；AMI(rel, T)（逐试次，单位内平均）；η²（每个试次计分帧，rel 与同段数 T）；在线追踪率（从 `out/s7/pred/` 读 Staged-rel 与 Staged-T 门控的 argmax γ，与该试次离线标签比较，全部帧，原始节奏）。
- 产出：`results/table3_segmentation.csv`、图 B、图 C 的数据。
- **结果**：AMI(rel, T) 0.654；η² rel 0.539、同段数 T 0.628（rel 更高 5/38）；在线追踪率 Staged-rel 0.924、Staged-T 0.765（rel 更高 37/38）；与旧版 0.669 / 0.542 / 0.631 / 0.891 / 0.729 一致（`results/table3_segmentation.csv`）。

### T11 目标候选（C16·TGT）（2026-12-08 完成）
- 方法：方法详述 5.4。参照：旧 `analysis/target_candidates.py`、`analysis/target_ceiling.py`。
- 每个单位：DBA 对齐后的一致性 C、粗糙度、噪声上限 R²_max、Direct-GB R²（留一试次、原始节奏，用 T9 的框架，PCA1 候选在训练试次上重新拟合）。
- 产出：`results/table2_target_candidates.csv`、图 A 的数据。
- 按 C16 判断：拇指–四指距离是否一致性中位数最高。结论写进 steps.md，不重跑任何模型。
- **结果**：一致性中位数 PCA1 0.751、y 0.746、四指屈曲 0.674；按 C16 论文删去候选比较、图 A 只画 y（判定边缘：均值、逐单位配对 26/38、单位内最高 20 对 6 都是 y 领先，见 context.md 未决问题）。y 的 Direct-GB R² 0.691 与 S7 逐单位相同；R²_max 0.997–0.999（`results/table2_target_candidates.csv`）。

### T9 S7：6 个主模型和 Direct-GB（C04·MODEL、C05·MODEL）（2026-12-08 完成）
- 方法：方法详述 4.5–4.6 与论文 tex 的 Direct and Phase-Conditioned Prediction Models。参照：旧 `analysis/paper_models.py`、`requests/R02/r02_analysisB.py`。
- 模型：Direct / Staged-T / Staged-rel × Linear / GMR，加 Direct-GB。Staged-Linear 输入 [x, S, x⊗γ]；Staged-GMR 复用本折 Direct-GMR 的 GMM，按训练帧责任度估计 w_{k|j}（κ = 10），运行时 w_k(t) = Σ_j γ_t(j) w_{k|j}。
- 每折拟合一次，预测 4 种节奏。
- 产出：`out/s7/units.csv`（单位 × 模型 × 节奏的 R²、RMSE）、`out/s7/folds.csv`（每折 s、k、保留列数、α、GMR 的 K）、`out/s7/pred/`（每个测试试次、每种节奏的逐帧 y、ŷ、掩码、γ，以及原始节奏下该试次的离线标签）。
- 核对：w_{k|j} 全取 w_k 时 Staged-GMR 与 Direct-GMR 预测逐位相同；GMR 的 K 是否每折都是 6；与旧版 6.3 的量级对照。
- **结果**：558 折全部 GMR K = 6、EM 收敛；Staged-GMR 退化核对最大差 1.1e-15。原始节奏 R² 中位数 Direct-Linear 0.633、Staged-T-Linear 0.676、Staged-rel-Linear 0.645、Direct-GMR 0.603、Staged-T-GMR 0.610、Staged-rel-GMR 0.626、Direct-GB 0.691（`out/s7/units.csv`）；都比旧版高 0.01–0.07，差别集中在受 C12–C14 影响的参与者（steps.md「S7 记录」）。

### T8 S8：评估协议与节奏扰动（2026-12-08 完成）
- 方法：方法详述 5.1、5.2、5.6。参照：旧 `analysis/paper_data.py` 的扰动、`Multifeature/time_warp_test.py`。
- 留一试次折、评分掩码 m(t)、R² 和 RMSE（每个单位 × 模型 × 节奏，计分帧合并）；三种扰动的 σ 与 𝒲，扰动后从原始像素关键点重做因果预处理、特征、状态（用本折的 s 和变换），目标对 y 做 𝒲。种子 crc32("p|task|cL 或 cR") mod 2³¹，按试次顺序、每个试次内全局 / 局部 / 暂停的顺序抽取（单位改名后种子与旧版不同，记在文档里）。
- 核对：原始节奏 σ 为恒等；三种扰动的长度符合 5.6；同一单位两次运行扰动相同。
- **结果**：扰动按单位缓存在 `out/s8/`；长度全部符合 5.6、可复现；种子串改为 cL / cR（与旧版抽样不同）；21 个测试通过。记录见 steps.md「S8 记录」。R²、RMSE 的合并计算在 T9 使用。

### T7 S6：阶段（C03·PHASE、C10·NAME）（2026-12-08 完成）
- 方法：方法详述 4.2–4.4（只做 rel 和 T）。参照：旧 `Multifeature/ordered_segmentation.py`、`analysis/paper_models.py` 的 k 选择、`Multifeature/cross_hand_test.py` 的 `OrderedHMMGate`。
- k_rel：每个单位用全部试次选一次（K = 2–6，5 折种子 0，NLL，Kneedle）；有序分段在 [𝐳_rel, φ] 上；T 是同 k 的等时切分；在线 HMM 输入 𝐳_rel。
- 产出：`out/s6/k.csv`（每个单位的 k_rel 与 NLL 曲线）；方法详述 4.2–4.4 改写。
- 核对：k 的分布（旧版 k_f2 = 3/4/5 为 13/19/6 个单位，只作对照）；抽 3 个单位画离线标签和在线后验。
- **结果**：k_rel 为 3 / 4 / 5 的单位 18 / 17 / 3 个，29 / 38 与旧 k_f2 相同；38 个单位的留出 NLL 都单调下降；示例图 `out/s6/examples.png`。记录见 steps.md「S6 记录」。

### T6 S5：特征与状态（C03·PHASE、C09·FEAT、C10·NAME）（2026-12-08 完成）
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

### T4 S2：试次筛选与单位（C01·DATA、C14·DATA、C15·NAME）（2026-12-08 完成）
- 每组先去掉时长不到本组中位数一半的试次（中位数用全部录制），再多于 15 个时按「两手都检出的帧占比」保留最高的 15 个（相同取编号小的）。
- 产出：`out/s2/trials.csv`（每个视频：是否保留、原因、时长、两手检出率）；`out/s2/units.csv`（38 个单位，`p3_bp_cL` 格式，c 槽位、a 槽位、试次列表）；`results/table1_dataset.csv`（每组：试次数、时长中位 [范围]、左右手检出率）。
- 核对：保留的试次总数（预计 279）、每组 11–15 个；列出被去掉的试次及原因。
- **结果**：279 个试次（39 642 帧），每组 11–15 个，38 个单位；去掉 p1_bp_02（短）和按两手检出率缩减的 p1_bp_15、p2_bp_07、p2_bp_09、p2_bp_10、p2_bp_15、p10_cs_13。记录见 steps.md「S2 记录」。

### T3 S1 收尾：实验人员的手（C13·KP）（2026-12-08 完成）
- 出一页截图：原始画面右边缘附近的检测（`out/s1` 原始检测里 x 在最右 10% 或 p5 的 0.8–0.93），每个受影响参与者几帧，标出检测框。
- 按参与者定排除区域（原始画面的 x 下限），在分配左右手之前丢弃区域内的检测，`--reassign` 重算。
- 判断：参与者自己的手是否被误删（检出率下降的试次逐个看）；跳变帧（39）是否明显减少。不奏效就按 C13 不处理，在 steps.md 写明。
- 产出：`out/s1/` 更新；`params.json` 记录区域；steps.md「S1 记录」补一段。
- **结果**：p1、p3、p5、p8、p9、p10 排除原始画面 x > 0.90 的检测（878 个，都是实验人员的手），跳变 39 → 6，采用。p5 里 0.78–0.86 的检测是参与者的左手，以前被按位置分成右手，现在改对。约 65 帧被单手规则分错；p5 被占掉名额的手找不回来（可选：涂黑后重跑，见 context.md）。记录见 steps.md「T3」。

### T2 实现并运行 S1 关键点提取（2026-12-08 完成）
方法：方法详述 1.2；旧实现只作参照：`Multifeature/landmark_extractor.py`（`extract_landmarks`、`_parse_result`、`correct_handedness_by_continuity`）和 `Multifeature/pipeline.py`。

- 参数：MediaPipe Hand Landmarker（tasks API，VIDEO 模式），每个视频新建一个检测器，单线程；最多 2 只手，检测、跟踪置信度阈值都是 0.5；每帧 BGR→RGB 后水平翻转；时间戳 `int(帧号 × 1000 / 容器帧率)`；模型 `data/hand_landmarker.task`，启动时核对 sha256。
- 左右手连续性校正：按方法详述 1.2 走一遍帧，用 21 点均值作为每个槽上一次的位置。
- **待用户确认（C11）**：旧代码的两处行为——
  1. 同一帧两只手被标成同一侧时，后一只覆盖前一只（丢一只手）。
  2. 两个槽都出现过之前，单手帧会被分到唯一有历史的那个槽（距离对另一个槽按无穷大算）。
  选项 A 照旧复现；选项 B 修正（冲突时保留两只手并按连续性分配，无历史时按 x 位置；另一个槽没有历史时信任 MediaPipe 标签），并统计受影响的帧数。chat 里推荐 B。→ **已定（2026-12-08）：B，并保留 MediaPipe 原始检测**（decisions.md C11）。
- 输出：
  - `out/s1/<trial_id>.npz`：`raw`（T × 2 × 21 × 3，float32，归一化坐标，槽 0 = 左手、槽 1 = 右手，未检测为 0）、`detected`（T × 2，bool）、`width`、`height`、`fps_container`、MediaPipe 原始标签与置信度、`swapped` / `reassigned` / `collision`（T，bool）。
  - `out/s1/summary.csv`：每个试次每只手的检出率、交换帧数、重分配帧数、冲突帧数。
  - `out/s1/params.json`：全部参数、模型 sha256、库版本。
- 核对：每个 npz 的帧数等于 manifest 的 `n_frames`；报告检出率分布。**待用户确认**：用户本地若还有旧关键点（旧仓库 `p*/output/landmarks/`），另写一个只读的对照脚本（不进流程），比较新旧检出率和坐标差。→ **已定（2026-12-08）：不写。**
- 完成后：steps.md 的 S1 改为「已实现 / 已核对」并写记录；decisions.md 写 C11。
- **结果（2026-12-08）**：已实现并跑完 286 个视频，自检通过，记录和结果表见 steps.md「S1 记录」。核对中发现 C11 的规则仍会整段分反，且 MediaPipe 镜像后的标签与解剖学相反；用户随后决定 C12（取代 C11）：左右一律按解剖学（原始画面左侧是右手），两只手按位置分，单手沿用旧的连续性规则，并合并重复检测。槽位 0 = 解剖学左手、1 = 解剖学右手。留下一个待定问题：实验人员的手被检出（主要在 p5）。

### T1 运行 S0（2026-12-08 完成）
- 命令：`.venv\Scripts\python scripts\s0_inventory.py`
- 核对：286 个视频、19 组；1920×1080 的 17 个（p2 bp，除 9、10 号）；时长 1.33–12.47 s；解码帧数与文件头一致（会话环境的结果见 steps.md「S0 记录」）。不一致就停下报告。
- 结果：全部一致，并与旧关键点文件的逐视频帧数一致；记录见 steps.md「S0 记录」的本地运行一条。
