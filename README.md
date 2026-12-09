# Bimanual_glove_paper_clean

双手康复软体手套论文的 clean 复现版：从原始视频出发，严格按 `docs/方法详述(可复现).md` 一步步重做离线评估（因果估计被辅助手的拇指–四指距离 y）。

- 步骤与确认状态：[docs/steps.md](docs/steps.md)
- 决策与相对旧方法的改动：[docs/decisions.md](docs/decisions.md)
- 当前进展：[docs/context.md](docs/context.md)
- 旧仓库（只作参照）：`Yixing-lixx/Bimnual_rehab_softglove` @ `a7bbdc8`

环境：Python 3.12，依赖见 `requirements.txt`。

运行顺序（每个脚本顶部 docstring 写输入输出；`BG_VIDEO_ROOT` 指向原始视频，`BG_OUT` 默认 `out/`）：

```
python scripts/s0_inventory.py
python scripts/s1_landmarks.py
python scripts/s2_trials.py
python scripts/s3_preprocess.py
python scripts/s5_features.py
python scripts/s6_phases.py
python scripts/s8_tempo.py          # S7 reads its caches
python scripts/s7_models.py
python scripts/s7_lstm.py           # GPU
python scripts/s9_targets.py
python scripts/s9_segmentation.py
python scripts/s10_stats.py
python scripts/s11_tables.py
python scripts/s11_figures.py
```

入库的结果在 `results/`（表 csv + LaTeX、统计、图）；中间结果在 `out/`（也入库，旧快照除外；视频不入库，CT0-3，见 `data/README.md`）。测试：`python tests/test_<名字>.py`。
