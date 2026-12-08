# data/

不入库。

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

关键点和后续缓存的位置与格式在 S0、S1 确认后写在这里。
