# 课堂展示复现

这里收录荷叶承重实验、五段局部视频和旋转片尾的制作代码。它们读取[正式压强版](../Naiwa_Final/variants/lotus_buoyant/showcase/README.md)的模型、影片和求解记录。请保留完整的仓库目录，在仓库根目录执行命令。

## 环境

使用 Python 3.11 或 3.12。安装 Python 依赖后可以先运行荷叶实验。

```sh
python -m pip install -r Classroom/requirements.txt
python Classroom/leaf/leaf_load.py --check
```

| 任务 | 使用的工具 |
| --- | --- |
| 荷叶数值检查 | NumPy |
| 交互窗口 | PySide6、Matplotlib 和中文字体 |
| 从已有影片截取局部视频 | FFmpeg，需支持 libx264 |
| 腹部子步重算 | NumPy、支持 C++17 的 g++ 或 clang++ |
| 腹部剖面和旋转镜头 | Blender Cycles、FFmpeg。旋转镜头还用到 Pillow、C++17 及 FFmpeg 的 drawtext |

本次使用 Blender 5.2 和 FFmpeg 6.1。将 `blender`、`ffmpeg` 和编译器加入 PATH，或用 `BLENDER_BINARY`、`FFMPEG_BINARY` 指向可执行文件。Blender 自带 Python 和 bpy。渲染默认使用 CPU，支持 NVIDIA OptiX 的机器可加 `--device gpu`。无需在本机重算整缸水。

输出默认保存在 `Classroom/build/<任务名>/`，Git 会忽略这些文件。可用 `--out` 指定其他输出目录，同一任务的各个阶段要使用相同的目录。请给生成的帧和中间数据预留约 1 GB 空间。

## 荷叶承重实验

```sh
python Classroom/leaf/leaf_load.py
```

在叶面上点击选择落点，拖动滑块调节载荷。`1`、`2`、`3` 切换 0.5 倍、1 倍和 2 倍兔子重量，`R` 复位，`F11` 切换全屏。Windows 也可以运行 [run.cmd](leaf/run.cmd)。无窗口测试用 `python Classroom/leaf/leaf_load.py --smoke`。

[leaf_load.py](leaf/leaf_load.py) 在 2,305 个节点上分配标准差为 72 mm 的高斯载荷，投影到 44 个弹性模态。程序分别求解叶片弯曲、叶柄连接点平移和叶柄转动，再按载荷分布计算平均挠度。这里展示准静态平衡，成片中的动态碰撞还包含惯性和阻尼。

默认落点为叶片局部坐标 (0.58, 0.10) m。启动时程序会调用项目的[静载检查](../Naiwa_Final/variants/lotus_buoyant/checks/check_lotus_load.py)，逐项核对以下三组结果。

| 相对载荷 | 质量 | 平均向下挠度 |
| --- | ---: | ---: |
| 0.5 倍 | 9.57 kg | 9.76 mm |
| 1 倍 | 19.14 kg | 19.52 mm |
| 2 倍 | 38.29 kg | 39.04 mm |

## 局部慢放

```sh
python Classroom/make.py clips
python Classroom/make.py impact
```

[剪辑脚本](slow_motion/cuts.py) 从 468 帧正片按帧号取景。普通局部镜头把仿真每秒记录的 24 帧按 20 fps 播放，分段重复展示全景和局部。腹部剖面使用更高频率的力学状态。

| 页码 | 输出 | 内容 | 帧数和时长 |
| --- | --- | --- | --- |
| 5 | `clips/leaf.mp4` | 荷叶受载 | 144 帧，7.20 秒 |
| 6 | `impact/belly.mp4` | 第一次落腹及回弹 | 198 帧，8.25 秒 |
| 7 | `clips/roll.mp4` | 第四只兔子滚落 | 176 帧，8.80 秒 |
| 8 | `clips/push.mp4` | 奶蛙排开水体 | 107 帧，5.35 秒 |
| 9 | `clips/recoil.mp4` | 水压反馈 | 81 帧，4.05 秒 |

可以单独运行 `python Classroom/make.py impact --stage replay`，只生成 `impact.npz` 和 `metrics.json`。另外两步为 `--stage render` 和 `--stage encode`。

1. [重算力学子步](slow_motion/replay.py) 从入水第 6 秒的姿态和荷叶状态恢复场景，读取正式版已经求出的水压冲量。每个水步推进两个力学子步，并把第一只兔子的坐标与已存子步记录比对。每 16 步再与存档的腹面高度场比对，允许的最大分量差为 0.1 mm。
2. [绘制剖面](slow_motion/section.py) 在奶蛙体坐标系中采样腹部。虚线为静止轮廓，黄点跟踪网格节点 (73, 43)。课堂版本中该点在第 579 步下陷 11.79 cm，到第 618 步回到 0.63 cm，间隔约 0.102 秒。这个量表示局部形变，不包括整只奶蛙的升沉。
3. 先播放 36 帧全景定位，再逐帧播放第 528 至 689 步的 162 张剖面图。按 24 fps 播放 384 Hz 的力学状态，剖面段相对物理时间慢 16 倍。

## 连续旋转片尾

```sh
python Classroom/make.py orbit
```

默认输出 `orbit/ending.mp4`，共 396 帧、16.5 秒。添加 `--warmup` 则在开头停留 1.5 秒，输出课堂放映版 `orbit/ending_warm.mp4`，共 432 帧、18 秒。标题优先使用本机的衬线斜体字。可用 `--font` 指定原展示所用的 Liberation Serif Italic 字体文件。

| 阶段 | 作用 |
| --- | --- |
| `--stage keys` | [camera.py](orbit/camera.py) 将物体固定在仿真起始状态，导出 19 个网格和 181 组相机矩阵，沿约 164° 的路径每隔 15 帧用 Cycles 渲染一个光照参考视图。 |
| `--stage project` | [build.py](orbit/build.py) 编译 [reproject.cpp](orbit/reproject.cpp)。程序在每个新视角重新光栅化网格，用物体编号和深度测试筛选 13 个视图中的可见颜色。 |
| `--stage encode` | 从正片选取 156 帧，按物理时间的 3 倍速倒放 6.5 秒。随后相机用 7.5 秒转至正面，最后停留约 2.5 秒并叠加[致谢文字和倒影](orbit/title.ffscript)。 |

[首帧水面](orbit/entry_surface.npz) 来自正式仿真的 F0000.npz。加载时会核对[原始渲染清单](../Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/results/showcase_inputs/entry.json)中的 SHA-256。这个片尾只改变观看位置和灯光，不增加新的物理时间。多视图重投影近似了视角相关的反射和遮挡，局部高光可能和逐帧路径追踪略有区别。

[制作入口](make.py) 在编码后逐帧解码并检查时间戳、帧数和帧率。不同渲染器版本、字体和视频编码器可能造成少量像素差异。
