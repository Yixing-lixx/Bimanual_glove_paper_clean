# 气动手套控制台（出气口 28）

旧仓库 `Yixing-lixx/Bimnual_rehab_softglove` 的 `glove_console/`（a7bbdc8）搬进本仓库（CO1-1，任务 O1）。网页、会话、稳压站、色块、安全机制照抄；逐帧策略、训练和手部检测改用 `bgclean`，与离线流程 S1–S7 是同一套代码。代码注释里的 D13–D33 是旧控制台的决策编号，只作出处引用。

三个独立的网页，各用一个命令启动（在仓库根目录下）：

```
.venv\Scripts\python -m glove_console.collect     # ① 采集  http://127.0.0.1:8765
.venv\Scripts\python -m glove_console.train       # ② 训练  http://127.0.0.1:8766
.venv\Scripts\python -m glove_console.control     # ③ 控制  http://127.0.0.1:8767
```

- 启动后浏览器自动打开页面（`--no-browser` 不打开，`--port` 改端口）。页面只监听本机。Ctrl+C 退出；控制页退出时会关闭出气口。
- 采集和控制共用一个摄像头：页面在浏览器里开着就占用摄像头，关掉它的浏览器标签约 10 s 后释放，另一个页面会自动接过去。训练页不用摄像头，可以和它们同时开。
- 三个页面之间只通过会话文件夹传数据（`glove_sessions/<日期>_<受试者>/`，视频以外入库，CT0-3），互不调用。
- 用 `.venv` 的 Python 启动（`.venv\Scripts\python`，包见 `requirements.txt`）。稳压站的串口要 pyserial：没装时页面提示「缺少 pyserial：.venv\Scripts\pip install pyserial」（O12）；系统自带的 `python` 没装这些包。
- `python -m glove_console` 只打印这三个命令。Windows 终端是 cp1252 时，要先设 `PYTHONIOENCODING=utf-8`，否则打印中文会报错。
- 需要 `data/hand_landmarker.task`（与 S1 相同，sha256 以 `fbc2a30080c3` 开头）。

## 左右手（CT2-1b）

页面、文件、模型名里的「左 / 右」一律是参与者自己的解剖学左右。

- 摄像头画面先水平镜像，再做检测与分配，规则与 S1 相同（`bgclean.landmarks`：按画面位置分两只手，合并重复检测，单手沿用连续性规则）。镜像后的画面里右手在右边。
- `landmarks.npy` 的槽位 0 = 左手、1 = 右手，与 S1 的 `raw` 相同；新 trial 的 `meta.json` 写 `'slots': 'anatomical'`。
- a 手 'L' / 'R' 是戴手套的手；c 手槽位 = `config.c_slot(a_hand)`（a = 右手时 c = 槽位 0，即左手）。对应的离线单位名是 `p2_bp_cL` 这种（c 手 = 左手）。
- 旧控制台的会话没有 `slots`，槽位按 MediaPipe 在镜像画面上的标签，与解剖学相反。`session.py` 读旧会话时把两个槽位对调，并把 a 手标签翻过来（`session.legacy`、`landmarks`、`a_hand_of`）。
- 画面左右翻转后像照镜子：参与者的右手在页面画面的右边。
- **在线不排除实验人员的手**（CO2-1b，O8）：实验时实验人员不进入画面；实时检测 = S1 的检测 + `Assigner`，不涂黑、不丢检测。S1 对实验人员的手的处理（CT3-1 排除区域、CT3-2 涂黑、CT3-3 逐试次修正）只在离线做。O2 时加过的排除带已去掉；旧会话 `session.json`、`console_last.json` 里留下的 `band_x_min` 不再读。
- **锁定对侧手**只看位置：排除离 a 腕色块近的检测，剩下唯一的候选放进 c 槽 `config.c_slot(a_hand)`，不用 MediaPipe 的左右标签，所以也按解剖学（`check_online hands`）。

## 模型

`bgclean.policy` 的 7 个模型（CT9-2、CT9-3、CT6-1、CT6-2）和 `bgclean.sequence` 的 Direct-LSTM（CT10-1；在线从 O7 起，CO9-1c），共 8 个：

| 结构 | Linear | GMR | GB | LSTM |
|---|---|---|---|---|
| Direct | Direct-Linear | Direct-GMR | Direct-GB | Direct-LSTM |
| Staged-T（等时分段，门控输入 𝐳_rel） | Staged-T-Linear | Staged-T-GMR | — | — |
| Staged-rel（两手关系分段，门控输入 𝐳_rel） | Staged-rel-Linear | Staged-rel-GMR | — | — |

- 没有 Mirroring、Transformer、Staged-GB；在线 HMM 的转移概率下限 10⁻¹²（CT7-2）。
- **Direct-LSTM**（O7）：从 T10 的预训练权重开始，在模型的 trial 上按 T10 微调一个测试折的做法微调。
  - 用哪个人的预训练：p1–p10 的部署模型用该单位的参与者（T10 中他为测试人时的 3 次运行，预训练集不含他）；会话模型用 `config.LSTM_PRETRAINED`（p2，在线评估的参与者）。
  - 微调：q = seq_raw / s（s 取自这些 trial），全批、AdamW 3 × 10⁻⁴，每次运行用它自己的 n\*，torch 种子 100 r + 参与者序号。有 GPU 时在 GPU 上（与 T10 相同），否则在 CPU 上（2 个线程约 1.2 s 一步，p2 的 n\* 25 / 25 / 50 共约 2 分钟）。3 次运行的 ŷ 取平均。
  - 在线：CPU 逐帧运行，每个 trial 开始时 (h, c) 清零，积压的帧也逐帧喂进去，只对最新一帧输出 ŷ；c 为左手的单位先水平镜像（与 S5 相同）。
  - T10 只存了预测，没有存权重。`python scripts/s7_lstm.py --states` 在 GPU 上按原顺序重放 T10 的 30 次运行（`torch.manual_seed` 同时重置 cuDNN 的 dropout 状态，所以重放与原来逐位相同，脚本逐位核对），把预训练权重、标准化参数、n\* 和每个留出试次微调后的权重存到 `<BG_OUT>/s7/lstm_states/`（不入库）。没有这些文件时模型里没有 Direct-LSTM，页面不列出它。
- 一个模型文件（bundle）= `bgclean.policy.fit_fold` 在一个单位的全部 trial 上拟合，k 按 S6 在全部 trial 上选；`deploy.fit_bundle(..., exclude=i)` 就是 S7 的第 i 折。格式标记 `'format': 'bgclean-1'`，旧控制台的模型不能载入（页面会提示重新训练）。
- 不按 R² 自动选模型（O4）：评估实验里每个试次用哪个模型由控制页的评估模式随机抽（O9，见下）；平时在控制页上选，载入新模型时保留已选的模型，没选过时是 `Staged-T-Linear`（`config.DEFAULT_METHOD`）。训练页和控制页把留一 R² 最高的模型标为「R² 最高」，只是描述。

## 流程

```
① 采集（裸手，戴或不戴色块）  →  会话文件夹  →  ② 训练（可选任何会话的 trial）  →  models/  →  ③ 控制（戴手套）
```

### ① 采集页（`collect.py`）

两只手都不戴手套，每个任务录 10–15 个 trial。这个页面没有气压站，不可能加压。

- **会话**：填受试者 ID 按「开始」（今天的会话），或从下拉里「继续」已有会话。
- **任务、a 手、采集方式**：
  - 带色块（推荐）：a 手腕戴色块，先取色。色块位置和裸手一起记录，模型直接用色块训练，与戴手套控制时的输入相同（D17）。
  - 裸手：不戴色块。模型只能用 MediaPipe 的 a 手腕训练；戴手套控制时色块位置直接当腕点（偏移 0，不标定，D32），两者之间的距离会成为固定偏差。
- **手部检测只在 trial 里运行**（D29）：按「开始」后倒计时，倒计时结束才建新的检测器并开始检测（每个 trial 从 0 开始，和 S1 每个视频新建检测器一样）。开始时两只手要已经在画面里。
- **取色**：冻结画面，在每块颜色上拖框，完成取色。颜色存进本会话的 `colours.json`，控制页自动载入。
- 每个 trial 录完马上算质量：

| 情况 | 处理 |
|---|---|
| a 手检出 < 50%，或（带色块时）色块检出 < 30% | 自动取消「用于训练」，标红 |
| a 手检出 50–80%、c 手检出 < 80%、帧率 < 25 fps、超过 5% 的帧来不及检测 | 标黄提示，仍用于训练 |
| 时长不到中位数一半 | 标出，训练时自动去掉（与 S2 相同） |

### ② 训练页（`train.py`）

不用摄像头。训练进程在页面启动时开始预热。

- **会话数据**：选任务和 a 手，勾选一个或多个会话，它们的采集 trial 一起训练。试次选择与 S2 相同（CT4-1b）：先去掉短于中位时长一半的，再按两手检出率保留最多 15 个（并列取编号小的）；少于 5 个不训练。
- 每个 trial 的处理与 S3、S5 相同：因果预处理的策略输入、特征、目标 y（a 手离线关键点的拇指–四指距离）、评分掩码（a 手检出）。
- 先用全部 trial 拟合（存盘后控制页就能载入），再逐个留出 trial 评估（S7 的协议，原始节奏），得到 8 个模型的留一 R²、RMSE。最好的 R² < 0.3 时标红「模型不可靠」。
- Direct-LSTM 在 7 个模型存盘后微调，加进同一个模型文件再存一次；它的留一折在 GPU 上由一个工作进程依次做（只开一个 CUDA 上下文），没有 GPU 时每折一个工作进程。
- **论文数据 p1–p10**：显示 S7 的留一结果（`out/s7/pred`，原始节奏），不重新训练；可以「构建部署模型」给控制页用。
- 存盘：`models/<任务>_a<手>.pkl`、`_report.json`、`_loo.pkl`；旧的先移到 `models/old/`。

命令行训练（与网页相同）：

```
.venv\Scripts\python -m glove_console.deploy --session 20261208_S01 --task bp --hand R [--no-loo]
```

### ③ 控制页（`control.py`）

a 手戴手套，c 手裸手。

- 打开页面时自动：打开**今天的**会话（今天有几个时先选有模型的、再选最新的；没有今天的会话就不打开，CO12-2），载入它的色块颜色和最新的模型；开启摄像头；勾上「试运行（不加压）」。
- **会话（O12，CO12-1）**：下拉选任何会话「打开」；或填受试者（默认 p2）点「新建 / 打开今天的会话」，会话名 `<日期>_<受试者>`，已有就打开。评估不做采集，所以不用先开采集页。在控制页取的色块颜色也存进本会话的 `colours.json`；会话没有颜色时「载入」用上次的颜色（`colours_last.json`）。
- 模型可以选任何会话的模型，或 p1–p10 的部署模型（`<BG_OUT>/deploy/<单位>.pkl`）。
- **锁定对侧手**：a 手腕来源选「腕部色块」并勾选「锁定对侧手」时，排除靠近 a 腕色块的检测，只在剩下一个合格候选时把它当作 c 手（a 手是右手时 c 手是左手，反之亦然，按解剖学）。没有色块、或合格候选为零个或多个时，这一帧算追踪丢失。默认关，试次中不可更改。
- **偏移**：本会话色块训练的模型用它自带的偏移；别的会话的模型用各训练会话偏移的中位数；MediaPipe 腕点训练的模型（p1–p10、裸手采集）偏移为 0。控制页没有偏移标定（D32）。
- **气压映射**：张开度 = clip((ŷ − y_lo)/(y_hi − y_lo), 0, 1)；默认「加压 = 闭合」（D33），u = 1 − 张开度；气压 = p_min + u (p_max − p_min)，默认 p_min = 0、p_max = 100 kPa。y_lo / y_hi 默认取训练数据中 a 手 y 的第 5 / 95 百分位。
- **手套测试**（O13，CO13-1、CO13-2、CO13-3；不需要摄像头和模型）：右栏常显的卡片。
  - 波形：正弦（默认，CPO2-1）、三角波、方波、阶跃、手动。参数直接写成气压：最低 / 最高 kPa（最高不能超过 p_max，否则拒绝开始），周期（s）、周期数；可填一串周期（如 `4, 2, 1, 0.5`），依次各跑 N 个周期，段与段之间降到 0 kPa 停 2 s。波形从最低开始；阶跃 = 保持最高 N 个周期；手动 = 保持最高、拖动即时生效、按「停止」结束。
  - 走控制 trial 同一个输出级：平滑、速率限制（150 kPa/s，不为测试放开）、p_max、急停、心跳、超压、无应答都照常。正弦最大斜率 π(最高 − 最低)/周期（三角波 2(最高 − 最低)/周期）超过速率限制时，卡片和日志提示哪些周期测到的是限速后的指令，并给出不限速所需的周期或幅度。
  - 总是记录（没有会话时自动用今天的 `<日期>_p2`），文件夹 `NNN_glovetest_<波形>/`（sine、triangle、square、step、manual）：`output.csv`（50 Hz）、`adc.csv`（每个 ADC 回复一行）、`meta.json` 的 `glovetest`（波形、kPa、周期、各段起止时间、出气口、速率限制、各周期的最大斜率和被限速的周期、ADC 设定和实际达到的采样率）。
  - ADC：测试期间查询频率从 20 Hz 提到「测试时 ADC 查询」（默认 50 Hz，上限 100），测试结束（含急停、心跳中断、串口断开）回到 20 Hz。提高后一次只发一个查询，上一个回复了（或 0.25 s 没回）才发下一个：稳压站回不了那么快时，实际采样率 = 它回复的速度，查询不会堆在阀门指令和急停 `s` 前面（CO13-2）。实际达到的采样率在卡片上实时显示，并写进 meta。要勾选「读取实测气压」。
  - 页面的气压图画指令和实测两条线（实测是 50 Hz 输出节拍上的保持值）。不做分析（PO2）。
- **急停**：右上按钮或 Esc。发送 `s` 关闭全部阀门，状态锁定，需要手动「解除急停」。

#### 评估模式（O9；CO9-2、CO9-3；`eval_mode.py`）

在线评估用（方法详述 7.2）。左栏「评估模式」卡片：

- 勾选「评估模式」后选任务 BP / BO：还没打开会话时先自动新建 / 打开今天的 `<日期>_p2`（日志里有一句，O12）；载入 p2 的 cL 部署模型（`p2_bp_cL` / `p2_cs_cL`，a = 右手；色块偏移 0，CO9-1d）。模型和方法下拉锁定（后台也拒绝改）。
- **下一个**：在该任务所有剩余名额上均匀随机抽一个模型（每个模型每任务 10 个计数名额，抽中不放回），设为当前方法。第 n 次抽取的随机数只由会话的种子和 n 定（`numpy.random.default_rng([种子, 任务, n])`）；种子在第一次打开评估模式时生成，存在会话的 `eval_state.json`。
- 抽到后：可以先试运行（不计数），然后做一个加压 trial。trial 结束后标 **成功 / 失败 / 不算**，标了才能抽下一个，也才能再开始加压 trial。「不算」退回名额；还没运行过加压 trial 的抽取（包括倒计时里取消的）只能标「不算」。
- 一次只开一个抽取（两个任务合起来）：没标记时不能再抽，也不能换任务。
- 改标记：按「下一个」之前，三个按钮改的是上一个 trial 的标记；统计、名额、终止跟着重算。
- 统计表：每个模型 BP、BO 各一列「成功 / 计数」和「剩余」；某模型在一个任务里前 5 个计数 trial 都失败，标「终止」（0 / 5），不再抽到（CO9-1c）。
- 关掉评估模式：模型和方法恢复可选，抽取状态保留；这期间的加压 trial 不计数。
- **记录（O10，CO10-1）**：评估的加压 trial 总是记录（不管「记录控制 trial」）；它的 `meta.json` 有 `eval`（任务、模型、标记、抽取序号、种子），标记和改标记会写回去。每次变化后重写会话的 `eval_state.json`（种子、全部抽取、评估模式是否开着、任务、剩余名额、终止的模型、统计）和 `eval_log.csv`（每个 trial 一行）。
- **恢复**：打开会话时（换会话，或页面进程重启后页面自动打开会话）从 `eval_state.json` 恢复抽取和统计；之前开着评估模式的会重新打开，未标记的抽取照旧等着运行或标记，接着抽的序列与没中断时相同。trial 进行中页面退出的，那次抽取还是「待运行」。
- 其余（安全、气压、色块、记录）与平时的控制页相同。

## 安全机制

照抄旧控制台，`console.py` 的安全检查（输出级 `_tick` 里的气压上限、速率限制、心跳、超压、无应答、串口断开，急停）与旧版逐字相同（见下面「核对」）；`_tick` 只有手套测试的分支按 O13 改了。稳压站的 ADC 查询和串口读法按 CO13-2 改（测试时一次只发一个查询，逐行计时），见 `docs/steps.md`「O13 记录」。

- 气压不超过 min(p_max, 200 kPa)，速率限制默认 150 kPa/s。
- 双手丢失超过设定时间：保持当前指令，或降到 p_min。
- 浏览器心跳中断 2 s，或达到最长时长：自动结束并泄压。
- 实测气压超过 max(p_max, 指令) + 余量并持续 0.3 s：急停。
- 串口断开、气压站 2 s 无应答、输出线程或策略出错：急停。
- STANDALONE 模式下禁止加压。
- 采集页没有气压站代码路径：连接和气压测试都会拒绝。

## 会话文件夹

```
glove_sessions/                     （环境变量 GLOVE_SESSIONS 可以指到别处）
  console_last.json                 上次用的摄像头
  colours_last.json                 上次的色块颜色
  20261208_S01/
    session.json                    受试者、创建时间、摄像头
    colours.json                    本会话的色块颜色：采集页写；控制页读，在控制页取色时也写（O12）
    eval_state.json                 评估模式（O9、O10）：种子、全部抽取、开关和任务、剩余名额、终止的模型
    eval_log.csv                    评估模式的加压 trial，每个一行：抽取序号、任务、模型、标记、trial
    001_bp_aR_collect/              采集 trial
    012_bp_aR_Staged-T-Linear_dry/  控制 trial（_dry = 试运行）
    015_glovetest_sine/             手套测试（O13，总是记录）：output.csv、adc.csv、meta.json
    models/bp_aR.pkl                会话模型，以及 _report.json、_loo.pkl
```

| 文件 | 内容 |
|---|---|
| `meta.json` | 全部设置、模型、开始时间、结束原因、事件标记、备注；`slots`、`role`、`patch_worn`、`use_for_training`、`problems`、`summary`；评估模式的加压 trial 另有 `eval`（O10） |
| `landmarks.npy` | (T, 2, 21, 3) 分配后的关键点，图像归一化坐标，镜像画面，槽位 0 = 左手 |
| `patch.npy` | 设了颜色时：(T, 2) 每帧的色块位置（镜像画面像素，没检出为 NaN） |
| `policy_input.npy` | 控制 trial、a 手腕来自色块时：策略实际得到的输入 |
| `frames.csv` | 逐帧：`lost`、检出、ŷ、u、`predicted`、阶段后验、计算时间（`compute_ms`）、检测耗时（`detect_ms`）、延迟（`latency_ms`） |
| `output.csv` | 50 Hz：u、目标与指令气压、mV、实测气压（最近一个 ADC 回复的保持值）；手套测试的 u 是波形值（0 = 最低、1 = 最高，段间泄压时为空） |
| `adc.csv` | 手套测试：每个 ADC 回复一行，`t`（收到的时间，从测试开始计，与 `output.csv` 同一时钟）、`seq`（稳压站的序号）、`p_meas`（出气口 28 的 kPa） |
| `video.mp4` | 可选，原始摄像头画面 |

## 摄像头与检测

- 摄像头的打开、交接、全黑判为被占用、Windows 节能节流的处理照抄旧控制台（D28–D30）。摄像头分辨率默认 1280×720，检测线程默认 2（CO9-1a）。
- 检测用 S1 的代码：`bgclean.landmarks.make_detector`、`detect_frame`（VIDEO 模式）、`Assigner`（逐帧版的 S1 分配，与批处理逐帧相同）。
- 帧要等双手都出现过一次才处理（批处理会把首次检出往前填）；积压的帧只更新状态，只预测最新一帧（D29）。
- 不排除实验人员的手，见上面「左右手」。
- `camera` 参数也可以是视频文件路径（回放测试）。视频文件不丢帧：检测跟不上时输入队列会积压（最多 15 帧），所以回放时的延迟不代表实时延迟。
- 「录像当摄像头」（`vision.HandTracker.emulate_camera = (W, H)`，只给核对用）：视频缩放到 W×H，按实时播放，检测跟不上时像摄像头一样丢帧。O6 的延迟就是这样测的（`check_online latency`）；它没有摄像头曝光和传输的延迟。
- `frames.csv` 的 `detect_ms`：从拿到摄像头帧到得出关键点（检测线程的排队 + MediaPipe）；`latency_ms`：从拿到摄像头帧到得出 ŷ。
- 控制台的进程只用 1 个 OpenMP 线程（`glove_console/__init__.py`）。不限时 Direct-GB 每帧的单行预测会用满所有核，空转的线程抢走 MediaPipe 检测线程的 CPU（CO6-1；O6 测到用 Direct-GB 时检测 51 ms、拍到帧 → ŷ 71 ms，其他模型约 25 ms、30 ms；限线程后见下面「实时性能」）。预测值不变；训练进程自己设 2 个线程（`train_worker.THREADS`）。

## 实时性能（O6，表 O2）

实验电脑（XPS 15 9530，i7-13700H），控制页试运行，2 个检测线程，p2 bp 的录像当摄像头（1280×720，30 fps），每个模型 3 个 trial（`check_online latency`，结果在 `results/online/latency.csv`；2026-12-08 O7 后重测，8 个模型）：

| 环节 | 中位数（8 个模型的范围） |
|---|---|
| 帧率、丢帧 | 30.1 fps，0 |
| 拍到帧 → 关键点（MediaPipe 2 个线程，含排队） | 24.5–25.5 ms（p95 36–42 ms） |
| 策略每帧计算 | 2.9–4.7 ms（Direct-LSTM 4.6 ms） |
| 拍到帧 → ŷ | 29.8–32.0 ms（p95 42–47 ms，最大 60–96 ms） |
| 输出线程周期 | 20 ms（p95 ≤ 22 ms） |

- 检测时间在 trial 之间可能在约 24 ms 和约 35 ms 两档间跳，与模型无关（O6 的测量里有，O7 后这次全在约 25 ms），所以各模型之间的差别主要是电脑状态。
- 录像当摄像头没有摄像头曝光和传输的延迟，也没有色块追踪。用摄像头测：`check_online latency --camera 0 --seconds 15`，两只手要在画面里。

## 部署模型（p1–p10）

每个单位用全部 trial 拟合 8 个模型（Direct-LSTM 需要 `s7_lstm.py --states` 先跑过），存在 `<BG_OUT>/deploy/<单位>.pkl`（不入库）：

```
.venv\Scripts\python -m glove_console.deploy                # 全部 38 个单位
.venv\Scripts\python -m glove_console.deploy p2_bp_cL       # 一个单位
.venv\Scripts\python -m glove_console.check_online deploy --workers 6   # 核对：S2 的试次、S6 的 k、y 范围、附带的 S7 R²、控制页能载入
```

控制页的模型下拉里「论文 p1–p10」一组列出全部部署模型（参与者 · 任务 · a 手），选中即载入；a 腕用 MediaPipe 训练，色块偏移为 0。

## 核对

```
.venv\Scripts\python -m glove_console.check_online safety                  # 安全机制，模拟稳压站
.venv\Scripts\python -m glove_console.check_online parts p3_bp_02          # 逐帧特征 = 批处理（S5）
.venv\Scripts\python -m glove_console.check_online policies p2_bp_cL --folds 0 3   # 在线策略 = S7 留一预测（含 Direct-LSTM）
.venv\Scripts\python -m glove_console.check_online vision p2_bp_03         # 实时检测（1 线程，不排除）= S1 关键点（p2、p4、p6、p7）
.venv\Scripts\python -m glove_console.check_online hands p2_bp_03          # 锁定对侧手、旧会话读取的左右
.venv\Scripts\python -m glove_console.check_online realtime --all --workers 6   # 实时检测（2 线程，不排除）对 R² 的影响（每个单位）
.venv\Scripts\python -m glove_console.check_online colour --workers 6     # 色块代替 a 手 p0：一致性与误差的代价
.venv\Scripts\python -m glove_console.check_online session                # 合成色块会话：训练输入的重建 = 控制时的策略输入
.venv\Scripts\python -m glove_console.check_online training --workers 6   # 会话训练流程 = S2、S6、S7（p2）
.venv\Scripts\python -m glove_console.check_online deploy --workers 6     # p1–p10 部署模型
.venv\Scripts\python -m glove_console.check_online latency                # 控制页的耗时与延迟（录像当摄像头；--camera 0 用摄像头）
.venv\Scripts\python -m glove_console.check_online eval                   # 评估模式（O9、O10）：模拟稳压站 + 录像当摄像头走 BP、BO，记录与恢复
.venv\Scripts\python -m glove_console.check_online today                  # O12：空的会话文件夹里只开控制页做评估（今天的 p2 会话、取色、重启恢复）
.venv\Scripts\python -m glove_console.check_online glovetest              # O13：手套测试（模拟稳压站）：adc.csv、output.csv、速率限制、慢稳压站、急停、心跳
.venv\Scripts\python -m unittest tests.test_glove_eval_mode              # 评估模式的规则（整场实验：名额、终止、改标记、可复现）
.venv\Scripts\python -m unittest tests.test_glove_test_plan              # 手套测试的周期列表、分段、波形和最大斜率
.venv\Scripts\python scripts/po2_glove_char.py                            # PO2：分析录好的正弦手套测试（延迟、超调、增益、RMSE），glove_char.py
.venv\Scripts\python scripts/po3_eval.py                                 # PO3：评估会话的成功数、逐试次描述、图 O3–O7 的输入（eval_results.py）
```

- `--all`：parts、hands 跑 279 个试次，vision 跑 286 个，policies、realtime 跑 38 个单位；`--workers N` 用 N 个进程，每个进程 1 个 BLAS / OpenMP 线程。
- `session`、`latency` 实时播放视频，要在电脑空闲时单独运行。`latency` 另把每个模型的汇总写进 `results/online/latency.csv`（表 O2，入库；`--camera` 的结果与录像的分开存）。
- `session`、`training`、`latency` 不给会话名时，`safety`、`eval`、`today`、`glovetest` 总是，在临时文件夹里建会话，不碰 `glove_sessions/`。
- 不经过网页时不启动摄像头守护线程，所以核对不会打开摄像头；只有 `latency --camera N` 会。

输出在 `<BG_OUT>/online_check/<核对>.csv`。核对结果见 `docs/steps.md`「O1 记录」到「O13 记录」。

## 代码

| 文件 | 内容 | 来源 |
|---|---|---|
| `collect.py`、`train.py`、`control.py`、`__main__.py` | 三个页面的入口 | 照抄，改路径和模型列表 |
| `web.py` | 共用的网页服务器 | 照抄 |
| `console.py` | 采集页和控制页共用的状态机：摄像头、色块腕、策略、输出线程、安全、记录、评估模式 | 照抄；模型载入、预热、左右改写；评估模式新写（O9） |
| `eval_mode.py` | 评估模式的抽取、标记、统计和终止规则，`eval_state.json` / `eval_log.csv` / `meta.json` 的内容（不碰摄像头和气压） | 新写（O9、O10） |
| `session.py` | 会话文件夹：读写、trial 列表和质量、模型列表；旧会话的槽位对调 | 照抄，加解剖学槽位 |
| `recorder.py` | 记录一个 trial | 照抄 |
| `regulator.py` | 稳压站串口（及模拟） | 照抄 |
| `wrist.py` | 色块与 a 手腕输入 | 照抄 |
| `vision.py` | 摄像头和 MediaPipe；检测与分配用 `bgclean.landmarks` | 打开 / 交接照抄，检测重写；每次打开用自己的停止事件（O9） |
| `online.py` | 逐帧策略：S3 的因果预处理、S5 的特征、状态与 LSTM 序列、S6 的 HMM、`bgclean.policy` 的 7 个模型和 Direct-LSTM（`bgclean.sequence.Stream`） | 重写 |
| `deploy.py` | 训练（会话 trial）、p1–p10 部署模型、论文结果 | 重写 |
| `config.py` | 路径、模型列表、稳压站常数、左右与单位名 | 重写 |
| `check_online.py` | 核对：safety、parts、policies、vision、hands、realtime、colour、session、training、deploy、latency、eval | 重写 |
| `__init__.py` | 进程设置：摄像头后端（MSMF 关硬件变换）、OpenMP 1 个线程、退出 Windows 节能节流 | 照抄，加 OpenMP（O6） |
| `train_worker.py` | 训练工作进程 | 照抄 |
| `static/` | `common.js`、`style.css` 和三个页面的 html / js | 照抄，模型列表改成 8 个 |
