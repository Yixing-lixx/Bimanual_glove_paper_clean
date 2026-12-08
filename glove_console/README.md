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
- 三个页面之间只通过会话文件夹传数据（`glove_sessions/<日期>_<受试者>/`，不入库），互不调用。
- `python -m glove_console` 只打印这三个命令。Windows 终端是 cp1252 时，要先设 `PYTHONIOENCODING=utf-8`，否则打印中文会报错。
- 需要 `data/hand_landmarker.task`（与 S1 相同，sha256 以 `fbc2a30080c3` 开头）。

## 左右手（CT2-1b）

页面、文件、模型名里的「左 / 右」一律是参与者自己的解剖学左右。

- 摄像头画面先水平镜像，再做检测与分配，规则与 S1 相同（`bgclean.landmarks`：按画面位置分两只手，合并重复检测，单手沿用连续性规则）。镜像后的画面里右手在右边。
- `landmarks.npy` 的槽位 0 = 左手、1 = 右手，与 S1 的 `raw` 相同；新 trial 的 `meta.json` 写 `'slots': 'anatomical'`。
- a 手 'L' / 'R' 是戴手套的手；c 手槽位 = `config.c_slot(a_hand)`（a = 右手时 c = 槽位 0，即左手）。对应的离线单位名是 `p2_bp_cL` 这种（c 手 = 左手）。
- 旧控制台的会话没有 `slots`，槽位按 MediaPipe 在镜像画面上的标签，与解剖学相反。`session.py` 读旧会话时把两个槽位对调，并把 a 手标签翻过来（`session.legacy`、`landmarks`、`a_hand_of`）。
- 画面左右翻转后像照镜子：参与者的右手在页面画面的右边。
- **实验人员排除带**（CO2-1，默认关）：采集页和控制页的摄像头卡片里设置，边界是原始摄像头画面的 x（默认 0.90）。打开后与 S1 对有排除带的 6 个参与者的做法相同（CT3-1、CT3-2b）：检测前把原始画面 x ≥ 边界的竖带涂黑，质心落在竖带里的检测也丢掉。页面画面已翻转，竖带显示在画面左边缘（变暗）。每个 trial 固定，trial 中不能改；存进会话的 `session.json` 和 `console_last.json`，打开会话时沿用；`meta.json` 的 `camera.band_x_min` 记下每个 trial 用的值。S1 的逐试次修正（CT3-3）只在离线做。
- **锁定对侧手**只看位置：排除离 a 腕色块近的检测，剩下唯一的候选放进 c 槽 `config.c_slot(a_hand)`，不用 MediaPipe 的左右标签，所以也按解剖学（`check_online hands`）。

## 模型

`bgclean.policy` 的 7 个模型（CT9-2、CT9-3、CT6-1、CT6-2）：

| 结构 | Linear | GMR | GB |
|---|---|---|---|
| Direct | Direct-Linear | Direct-GMR | Direct-GB |
| Staged-T（等时分段，门控输入 𝐳_rel） | Staged-T-Linear | Staged-T-GMR | — |
| Staged-rel（两手关系分段，门控输入 𝐳_rel） | Staged-rel-Linear | Staged-rel-GMR | — |

- 没有 Mirroring、Transformer、Staged-GB；在线 HMM 的转移概率下限 10⁻¹²（CT7-2）。Direct-LSTM 只在离线评估里，控制台不用。
- 一个模型文件（bundle）= `bgclean.policy.fit_fold` 在一个单位的全部 trial 上拟合，k 按 S6 在全部 trial 上选；`deploy.fit_bundle(..., exclude=i)` 就是 S7 的第 i 折。格式标记 `'format': 'bgclean-1'`，旧控制台的模型不能载入（页面会提示重新训练）。
- 控制页默认选留一 R² 最高的模型，没有留一结果时用 `Staged-T-Linear`（`config.DEFAULT_METHOD`）。这只是页面的默认值：评估实验里每个试次用哪个模型由方案决定（O9），在页面上选。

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
- 先用全部 trial 拟合（存盘后控制页就能载入），再逐个留出 trial 评估（S7 的协议，原始节奏），得到 7 个模型的留一 R²、RMSE。最好的 R² < 0.3 时标红「模型不可靠」。
- **论文数据 p1–p10**：显示 S7 的留一结果（`out/s7/pred`，原始节奏），不重新训练；可以「构建部署模型」给控制页用。
- 存盘：`models/<任务>_a<手>.pkl`、`_report.json`、`_loo.pkl`；旧的先移到 `models/old/`。

命令行训练（与网页相同）：

```
.venv\Scripts\python -m glove_console.deploy --session 20261208_S01 --task bp --hand R [--no-loo]
```

### ③ 控制页（`control.py`）

a 手戴手套，c 手裸手。

- 打开页面时自动：打开最新的有模型的会话（载入它的色块颜色）、载入会话最新的模型、开启摄像头、勾上「试运行（不加压）」。
- 模型可以选任何会话的模型，或 p1–p10 的部署模型（`<BG_OUT>/deploy/<单位>.pkl`）。
- **锁定对侧手**：a 手腕来源选「腕部色块」并勾选「锁定对侧手」时，排除靠近 a 腕色块的检测，只在剩下一个合格候选时把它当作 c 手（a 手是右手时 c 手是左手，反之亦然，按解剖学）。没有色块、或合格候选为零个或多个时，这一帧算追踪丢失。默认关，试次中不可更改。
- **偏移**：本会话色块训练的模型用它自带的偏移；别的会话的模型用各训练会话偏移的中位数；MediaPipe 腕点训练的模型（p1–p10、裸手采集）偏移为 0。控制页没有偏移标定（D32）。
- **气压映射**：张开度 = clip((ŷ − y_lo)/(y_hi − y_lo), 0, 1)；默认「加压 = 闭合」（D33），u = 1 − 张开度；气压 = p_min + u (p_max − p_min)，默认 p_min = 0、p_max = 100 kPa。y_lo / y_hi 默认取训练数据中 a 手 y 的第 5 / 95 百分位。
- **气压测试**（不需要摄像头和模型）：手动、阶跃、三角波、正弦、方波。
- **急停**：右上按钮或 Esc。发送 `s` 关闭全部阀门，状态锁定，需要手动「解除急停」。

## 安全机制

照抄旧控制台，`console.py` 的安全相关函数与旧版逐字相同（见下面「核对」）。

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
    colours.json                    本会话的色块颜色：采集页写，控制页读
    001_bp_aR_collect/              采集 trial
    012_bp_aR_Staged-T-Linear_dry/  控制 trial（_dry = 试运行）
    015_test_step/                  气压测试（勾了「气压测试也记录」时）
    models/bp_aR.pkl                会话模型，以及 _report.json、_loo.pkl
```

| 文件 | 内容 |
|---|---|
| `meta.json` | 全部设置、模型、开始时间、结束原因、事件标记、备注；`slots`、`role`、`patch_worn`、`use_for_training`、`problems`、`summary` |
| `landmarks.npy` | (T, 2, 21, 3) 分配后的关键点，图像归一化坐标，镜像画面，槽位 0 = 左手 |
| `patch.npy` | 设了颜色时：(T, 2) 每帧的色块位置（镜像画面像素，没检出为 NaN） |
| `policy_input.npy` | 控制 trial、a 手腕来自色块时：策略实际得到的输入 |
| `frames.csv` | 逐帧：`lost`、检出、ŷ、u、`predicted`、阶段后验、计算时间、延迟 |
| `output.csv` | 50 Hz：u、目标与指令气压、mV、实测气压 |
| `video.mp4` | 可选，原始摄像头画面 |

## 摄像头与检测

- 摄像头的打开、交接、全黑判为被占用、Windows 节能节流的处理照抄旧控制台（D28–D30）。摄像头分辨率默认 1280×720，检测线程默认 2（CO9-1a）。
- 检测用 S1 的代码：`bgclean.landmarks.make_detector`、`detect_frame`（VIDEO 模式）、`exclude_frame`、`Assigner`（逐帧版的 S1 分配，与批处理逐帧相同）。
- 帧要等双手都出现过一次才处理（批处理会把首次检出往前填）；积压的帧只更新状态，只预测最新一帧（D29）。
- 实验人员排除带见上面「左右手」。
- `camera` 参数也可以是视频文件路径（回放测试）。视频文件不丢帧：检测跟不上时输入队列会积压（最多 15 帧），所以回放时的延迟不代表实时延迟；实时性能在 O6 用摄像头测。

## 部署模型（p1–p10）

每个单位用全部 trial 拟合 7 个模型，存在 `<BG_OUT>/deploy/<单位>.pkl`（不入库）：

```
.venv\Scripts\python -m glove_console.deploy                # 全部 38 个单位
.venv\Scripts\python -m glove_console.deploy p2_bp_cL       # 一个单位
```

## 核对

```
.venv\Scripts\python -m glove_console.check_online safety                  # 安全机制，模拟稳压站
.venv\Scripts\python -m glove_console.check_online parts p3_bp_02          # 逐帧特征 = 批处理（S5）
.venv\Scripts\python -m glove_console.check_online policies p2_bp_cL --folds 0 3   # 在线策略 = S7 留一预测
.venv\Scripts\python -m glove_console.check_online vision p5_bp_02         # 实时检测（1 线程 + S1 的排除带）= S1 关键点
.venv\Scripts\python -m glove_console.check_online hands p2_bp_03          # 锁定对侧手、旧会话读取的左右
```

输出在 `<BG_OUT>/online_check/<核对>.csv`。realtime、colour、session 三项在 O3 加。核对结果见 `docs/steps.md`「O1 记录」「O2 记录」。

## 代码

| 文件 | 内容 | 来源 |
|---|---|---|
| `collect.py`、`train.py`、`control.py`、`__main__.py` | 三个页面的入口 | 照抄，改路径和模型列表 |
| `web.py` | 共用的网页服务器 | 照抄 |
| `console.py` | 采集页和控制页共用的状态机：摄像头、色块腕、策略、输出线程、安全、记录 | 照抄；模型载入、预热、左右改写 |
| `session.py` | 会话文件夹：读写、trial 列表和质量、模型列表；旧会话的槽位对调 | 照抄，加解剖学槽位 |
| `recorder.py` | 记录一个 trial | 照抄 |
| `regulator.py` | 稳压站串口（及模拟） | 照抄 |
| `wrist.py` | 色块与 a 手腕输入 | 照抄 |
| `vision.py` | 摄像头和 MediaPipe；检测与分配用 `bgclean.landmarks` | 打开 / 交接照抄，检测重写 |
| `online.py` | 逐帧策略：S3 的因果预处理、S5 的特征与状态、S6 的 HMM、`bgclean.policy` 的 7 个模型 | 重写 |
| `deploy.py` | 训练（会话 trial）、p1–p10 部署模型、论文结果 | 重写 |
| `config.py` | 路径、模型列表、稳压站常数、左右与单位名 | 重写 |
| `check_online.py` | 核对：safety、parts、policies、vision、hands | 重写 |
| `train_worker.py` | 训练工作进程 | 照抄 |
| `static/` | `common.js`、`style.css` 和三个页面的 html / js | 照抄，模型列表改成 7 个 |
