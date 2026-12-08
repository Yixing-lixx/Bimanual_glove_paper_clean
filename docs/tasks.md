# 交接队列（chat → Claude Code）

**更新于 2026-12-08。** 分工：在 Claude chat 里讨论并确认每一步（结论写进 steps / decisions）；本地 Claude Code 按本页逐条执行，跑完更新 steps.md 的状态和记录、context.md，并把本页对应条目移到「已完成」。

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

（暂无。下一步是 S2，等 chat 写入；另有 S1 的待定问题「实验人员的手被检出」，见 context.md。）

## 已完成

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
