# data/

视频不入库；`hand_landmarker.task`（MediaPipe 模型）入库（CT0-3）。

## 原始视频

本地把视频复制到 `data/videos/`，用环境变量 `BG_VIDEO_ROOT` 指定其根目录（放在别处也可以，指向那里即可）。只复制旧仓库 `p*/{bp,cs}/` 里的 mp4，同一文件夹里旧的 `.npy`、`_labels.csv`、`.png` 不复制。目录结构保持和旧仓库一致：

```
<BG_VIDEO_ROOT>/p1/bp/bp (1).mp4
<BG_VIDEO_ROOT>/p2/cs/cs (1).mp4
...
```

共 286 个 mp4：p1 只有 bp，其余 9 人 bp、cs 都有。

## 模型

`data/hand_landmarker.task`：MediaPipe Hand Landmarker 模型，从旧仓库根目录复制，sha256 以 `fbc2a30080c3` 开头。

## 本仓库生成的数据

都在 `out/`（入库，被重跑取代的旧快照除外，CT0-3；环境变量 `BG_OUT` 可改位置），每一步一个子文件夹，里面有 `params.json` 记录参数和库版本。

- `out/s0/manifest.csv`：每个视频一行，`trial_id`（如 `p1_bp_02` = `p1/bp/bp (2).mp4`）、分辨率、容器帧率、解码帧数、时长。
- `out/s1/<trial_id>.npz`：关键点（S1，CT2-1b）。
  - `raw`（T × 2 × 21 × 3，float32）：槽位 0 = 解剖学左手、1 = 解剖学右手；镜像后画面的归一化 x、y（x_镜像 = 1 − x_原始，右手 x 较大）和相对腕的 z；未检测到为 0。
  - `detected`（T × 2，bool）：检测指示 d。
  - `swapped`（两只手的位置与 MediaPipe 标签矛盾）、`reassigned`（单手的分配与标签矛盾）、`collision`（两份检测标签相同）、`duplicate`（同一只手检测了两次，已合并）：T，bool，只作记录。
  - `excluded`（T × 2，bool）：原始检测（按 MediaPipe 顺序）是否落在 CT3-1 的排除区域或 CT3-3 的排除框、在分配前被丢弃。
  - `det_index`（T × 2）：每个槽位来自第几个原始检测（−1 = 无）。
  - MediaPipe 原始检测（按其输出顺序）：`det_xyz`（T × 2 × 21 × 3）、`det_label`（镜像画面上的标签：0 = 'Left' = 解剖学右手，1 = 'Right' = 左手，−1 = 无）、`det_score`、`n_det`。
  - `width`、`height`、`fps_container`、`trial_id`，`mask_x_min`（CT3-2a、CT3-2b：检测前原始画面从这个 x 起涂黑，p1、p3、p5、p8、p9、p10 为 0.90；未遮挡为 NaN），`mask_first_frame`（从这一帧起涂黑；CT3-3 只有 p9_bp_04 为 40，其余为 0）。
- `out/s2/trials.csv`（每个录制是否保留及原因）、`out/s2/units.csv`（38 个单位：`<参与者>_<任务>_cL / _cR`，c、a 手与槽位，试次列表）：S2（CT4-1b、CT4-2）。
- `out/s3/<trial_id>.npz`：S3、S4（T5），每个保留试次两只手的像素坐标、检测指示、因果关键点 `P`、离线关键点 `P_off`、目标 `y`、候选 `cand` / `cand_raw`、关节角 `ang_off` / `ang_raw`（格式见 `scripts/s3_preprocess.py` 顶部）。
- `out/s5/<trial_id>.npz`：S5（T6），每个保留试次、c = 左（`c0_*`）和右（`c1_*`）各一份与 s 无关的特征部分；`unit_check.csv`：每单位全部试次拟合一次的保留列数、解释方差、镜像核对。
- `out/s6/k.csv`：S6（T7），每个单位的 k_rel 与 K = 2–6 的留出 NLL；`examples.png`：离线标签与在线后验示例。
- `out/s9/segmentation/units.csv`、`labels/<unit>.npz`：S9 分段比较（T12），每个单位的 AMI、在线追踪率（T12.a 起不算 η²），逐试次 rel / T 标签。
- `out/s9/targets/units.csv`、`aligned/<unit>.npz`：S9 目标候选（T11），单位 × 候选的一致性、粗糙度、噪声上限、Direct-GB R²，DBA 对齐后的候选轨迹。
- `out/s7/units.csv`、`folds.csv`、`pred/<unit>.npz`：S7（T9），单位 × 模型 × 节奏的 R²、RMSE，每折设定，逐帧预测与门控后验。
- `out/s7/lstm/<q>_s<r>.npz / .json`、`lstm_runs.csv`、`lstm_units.csv`、`lstm_steps.csv`、`lstm_params.json`：Direct-LSTM（T10），每次运行的预测与日志、汇总；结果已并入 `units.csv` 和 `pred/`。
- `out/s8/<unit>.npz`、`warps.csv`：S8（T8），每个单位每个试次 4 种节奏的特征部分、y、评分掩码和 σ。
- `out/deploy/<unit>.pkl`：在线控制台的 p1–p10 部署模型（O1、O5；`python -m glove_console.deploy`），每个单位用全部试次拟合 7 个模型。
- `out/online_check/<核对>.csv`：在线控制台的核对（O1、O3；`python -m glove_console.check_online`）：`safety`、`parts`、`policies`。
- `out/s1/summary.csv`：每个试次的检出率与各类帧数（含 `n_excluded` 被 CT3-1 / CT3-3 排除的检测数、`mask_x_min`、`mask_first_frame`、`n_jump` 跳变帧、`n_edge_detections` 原始画面最右 7% 内的原始检测数）；`out/s1/run.log`：第一次完整运行的日志；`c13_*.jpg`：T3 的截图页；`summary_subset.csv`、`params_subset.json`：只跑部分视频时（如 T3.a 的 `--participants p5`）的汇总。
- `out/_t3a/`：T3.b 重跑前 `out/` 的备份（只供对照 T3.a 与 T3.b，流程不读它）；`out/_t3b_run2/`：T3.b 第二遍（p9_bp_04 用排除框）的关键结果；`out/t3b_compare3.txt`、`out/t3b_units.csv`、`out/t3b_*.jpg`：T3.b 的对照输出和截图。
- `out/_t14/`：T3.a 重跑前 `out/` 的备份（只供对照 T14 与 T3.a，流程不读它）；`out/t15_p5_units.csv`：p5 4 个单位逐模型逐节奏的前后 R²；`out/t15_new_frames.jpg`：p5_bp_cL 找回帧的抽样图。
- 入库的图表（T14.a，CT14-2）：图在 `p/figures/`，表在 `p/tables/`（表 1–3 的 csv 由 S2、S9 写，其余由 `p/tables.py` 写）；统计结果 `results/table5_stats.csv`、`results/seg_stats.csv` 由 S10 写。
