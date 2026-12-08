# 关键决策（Clean 版）

旧仓库 `Yixing-lixx/Bimnual_rehab_softglove` 的 D01–D12（问题、数据、离线评估）默认沿用，以方法详述为准；D13–D33（在线控制台）不在本仓库范围内。本文件只记录 clean 版的新决策和相对旧方法的改动。

每条：**决定**（一句）、**原因**（一句）、**日期 / 依据**。新决策在末尾加一条，编号接着排；推翻旧条目时在标题后写「已废弃 → Cxx」，不删除。

---

### C00 建立 clean 复现仓库
- 决定：新建本仓库，除原始视频外，所有代码照抄旧功能或按方法详述重写，不 import 旧仓库，不复用旧的关键点、缓存和结果；旧结果只作对照，不进流程。
- 原因：旧的最终流程分散在 `analysis/paper_*.py`、`requests/R02/` 和 `Multifeature/` 之间，论文需要一个干净、可复现的版本。
- 日期 / 依据：2026-12-07；用户要求。

### C01 每组可用试次多于 15 个时缩减到 15 个（规则待定，尚未实现）
- 决定：筛选可用的示范试次后，某组（参与者 × 任务）多于 15 个时只保留 15 个。保留哪 15 个、与「短于中位时长一半」排除的先后顺序，在 S2 确认。
- 原因：用户要求。
- 日期 / 依据：2026-12-07；用户要求。旧数据中受影响的组：p1 bp（排除 1 个后 16 个）、p2 bp（19 个）、p10 cs（16 个）；若按旧排除规则再截到 15，总数 285 → 279。

### C02 基线改为 Direct-GB 和 Direct-LSTM；去掉 Direct-Transformer 和 Mirroring
- 决定：参考基线只有 Direct-GB 和 Direct-LSTM；不再实现 Direct-Transformer 和 Mirroring。
- 原因：用户更新了论文范围。
- 日期 / 依据：2026-12-07；用户要求。注意 `docs/paper/methods_experiments.tex` 里仍有 Mirroring 的定义和「三个参考基线」的写法，写论文时要删。

### C03 阶段与分段只用 T 和 f2；不用 F1 分段和只用 c 手的消融
- 决定：阶段定义只有等时切分 T 和 F2 有序分段 f2（共用 k_f2 与门控输入 z²）；去掉 c、ca、a 分段和只用 c 手的消融。F1 的 39 维特征集与 z¹ 不再计算。分段比较仍保留，但只比 f2 与 T（→ C08）。
- 原因：用户更新了论文范围；论文 Methods 里只有 Staged-T 和 Staged-f2。
- 日期 / 依据：2026-12-07；用户要求；`docs/paper/methods_experiments.tex`。回归状态保留 c 手 30 个静态量（→ C09）。

### C04 阶段条件只在 Linear 和 GMR 上比较；GB 只有 Direct
- 决定：主比较是 {Direct, Staged-T, Staged-f2} × {Linear, GMR} 共 6 个模型；GB 只作为 Direct-GB 基线。
- 原因：论文的 3 × 2 配对设计。
- 日期 / 依据：2026-12-07；`docs/paper/methods_experiments.tex`（Direct and Phase-Conditioned Prediction Models、Offline Evaluation）。

### C05 Staged-GMR 改为复用 Direct-GMR 的联合 GMM，按阶段调整分量权重
- 决定：Staged-GMR 不再在 [PCA10(x), S_t] 上重新拟合，而是用本折 Direct-GMR 的同一个 GMM，按训练帧责任度估计 w_{k|j}，向全局权重 w_k 收缩（κ = 10 帧），运行时 w_k(t) = Σ_j γ_t(j) w_{k|j}。
- 原因：旧做法下 Staged-GMR 两个都不如 Direct-GMR；新做法只增加 k × K 个参数，w_{k|j} = w_k 时退化为 Direct-GMR。
- 日期 / 依据：2026-12-07；`docs/paper/methods_experiments.tex`（Phase-Conditioned Policy Fusion）；旧版对照见旧仓库方法详述 6.3。

### C06 Direct-LSTM 取代 Direct-Transformer 作为序列基线
- 决定：输入 68 维 q(t)（c 为左手的单位先水平镜像，按预训练集标准化）→ 线性 68→64 → 3 层单向 LSTM（隐藏 64，层间 dropout 0.1，零初始状态，无时钟或位置编码）→ LayerNorm → 线性输出（104 449 个参数）。预训练、验证人选择、早停、微调步数 n* ∈ {0, 25, 50, 100, 200} 和 3 个种子取平均，都与旧 Transformer 协议相同。
- 原因：用户更新基线（C02）。
- 日期 / 依据：2026-12-07；`docs/paper/methods_experiments.tex`（Direct Policies and Reference Baselines）；旧协议见方法详述 4.6。

### C07 本轮做统计检验
- 决定：单位差值先在参与者内平均，再对 10 人做双侧 Wilcoxon 符号秩检验；Holm 校正按每种节奏 4 个对比（Linear、GMR 各自的 Staged-T、Staged-f2 对 Direct）；报告差值中位数、改善的参与者数和单位数、rank-biserial 效应量。参考基线只做描述，不进检验族。
- 原因：论文需要检验；取代旧 D11「本轮不做」和方法详述 5.7 的分族方式。
- 日期 / 依据：2026-12-07；`docs/paper/methods_experiments.tex`（Offline Evaluation 最后一段）。

### C08 结果里保留分段比较，只比 f2 与同 k 的等时切分 T
- 决定：每个单位比较 F2 有序分段 f2 和同样 k（k_f2）的等时切分 T，不再有 c、ca 和被辅助手参照分段 a。具体指标在 S9 确认。
- 原因：用户要求；用来说明按两手关系分段和按时间等分有什么不同，以及 Staged-T、Staged-f2 拿到的阶段信息有多准。
- 日期 / 依据：2026-12-07；用户要求。旧版做法见方法详述 5.3。

### C09 回归状态保留 c 手姿态：状态 = c 手姿态 + a 腕位置 + F2
- 决定：阶段估计（k 选择、f2 分段、在线 HMM）只用 F2；回归（离线与在线，Direct 和 Staged 的全部学习器，Direct-GB 基线）的 72 维状态由三块组成：c 手 30 个静态量（z 标准化 → PCA 8）、a 腕平面位置（z 标准化，2 维）、z²（F2 的 PCA 8），再加滞后 3、6 帧和 1 s EMA。Direct-LSTM 另用 68 维序列 q(t)。
- 原因：用户确认不去掉 c 手信息；与论文 tex 和旧版最终设定一致。
- 日期 / 依据：2026-12-07；用户确认；旧仓库 `analysis/paper_models.py` `State`、`state_x`。文档和论文里不再用 h、ω、w 这类易混的符号，新命名在 S5 确认。

### C10 改名：F2 → 两手关系特征 rel；三块输入不用 h、ω、w
- 决定：两手关系特征记为 𝐟_rel（24 维），降维后 𝐳_rel（8 维）；c 手姿态（30 个静态量的 PCA 8）记为 𝐳_post；a 腕平面位置（标准化，2 维）记为 𝐱_wr；状态 x_t = [𝐳_post, 𝐱_wr, 𝐳_rel] 加滞后与 EMA。阶段定义 f2 改称 rel，模型名 Staged-f2 改为 Staged-rel；k_f2 改为 k_rel。
- 原因：F1 已去掉（C03），F2 的编号没有意义；h、ω、w 在旧代码和文档里含义多次变化，容易混淆。
- 日期 / 依据：2026-12-07；用户确认。C01–C09 的条目保留当时的写法；方法详述在 S5–S7 改写时换成新名字。论文 tex 之后同步。

### C11 左右手分配修正旧代码的两处问题；保留 MediaPipe 原始检测
- 决定：S1 的左右手分配改两处。（1）同一帧两只手被标成同一侧时两只都保留：两个槽位都有历史时取距离之和较小的分配，只有一个槽位有历史时离它近的那只给它，都没有历史时均值 x 较大的给槽位 0（MediaPipe 'Left' 所在的一侧）。（2）只有一个槽位有历史时，单手帧按 MediaPipe 的标签分配，不再一律分给有历史的槽位。其余规则照旧。每个 npz 另存 MediaPipe 的原始检测（按其顺序的坐标、标签、置信度），并按旧规则重算一遍，只用来统计受影响的帧数（`summary.csv` 的 `n_collision`、`n_differ_from_old_rule`）。
- 原因：旧做法在标签冲突的帧里丢掉一只手；视频开头只出现过一只手时，另一只手单独出现会被分到错误的槽位。
- 日期 / 依据：2026-12-08；用户确认选项 B 并保留原始检测，不写与旧关键点的对照脚本。旧实现：旧仓库 `a7bbdc8` `Multifeature/landmark_extractor.py` 的 `_parse_result`（冲突时覆盖）和 `correct_handedness_by_continuity`（无历史的槽位距离按无穷大）。「只有一个槽位有历史时的冲突帧」和「都没有历史时按 x」的方向是实现时补充的细节；x 的方向第一次实现时写反了（按「左手在画面左侧」推理），核对时按实测改正（镜像画面里 'Left' 在 x 较大一侧的帧占 99.0%），见 steps.md「S1 记录」。
