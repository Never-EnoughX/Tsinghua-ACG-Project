# 悠闲的奶蛙 · 荷叶与玻璃水槽

[**固定全景主片**](Naiwa_Lotus_Buoyant_Showcase.mp4)　[侧面](Naiwa_Lotus_Buoyant_FixedSide.mp4)　[俯拍](Naiwa_Lotus_Buoyant_Overhead.mp4)　[近景](Naiwa_Lotus_Buoyant_Detail.mp4)　[核查记录](docs/AUDIT.md)

主镜头从奶蛙下落开始，持续拍到第 4 只兔子浮出水面、第 5 只在蛙腹上稳定下来。固定透视相机向下约 60°，焦距 81.728 mm，水平传感器宽 36 mm。方形取景同时保留了起落高度、盆栽、整张荷叶、玻璃缸四边和底部。相机参数见 [showcase_camera.py](rendering/showcase_camera.py)。

## 源码导航

先看 [produce.py](produce.py) 的 `run()`，再按下表从上到下阅读。所有命令均以本目录为工作目录。

| 阶段 | 从哪里开始 | 关注的结果 |
| --- | --- | --- |
| 1　奶蛙入水 | [fluid/simulate_entry.py](fluid/simulate_entry.py) → [dynamics/body_deep.py](dynamics/body_deep.py) | 计算落水后 6 秒的姿态和水体，保存续算状态 |
| 2　水与物体交换冲量 | [fluid/run_online_water.py](fluid/run_online_water.py) ↔ [dynamics/online_bunnies.py](dynamics/online_bunnies.py) | 每个水步对应两个力学子步 |
| 3　荷叶、兔子和肚皮 | [dynamics/lotus_contact.py](dynamics/lotus_contact.py) · [rotating_contact.py](dynamics/rotating_contact.py) · [bunny_contact.py](dynamics/bunny_contact.py) | 弯曲、转动和接触。C++ 碰撞加速代码也在 [dynamics](dynamics/) |
| 4　水面重建 | [geometry/mesh_entry_rolloff.py](geometry/mesh_entry_rolloff.py) · [mesh_bunny_water.py](geometry/mesh_bunny_water.py) | 把体积密度和液滴转换为逐帧网格 |
| 5　渲染 | [rendering/render_showcase.py](rendering/render_showcase.py) → [render_lotus.py](rendering/render_lotus.py) | Blender 逐帧读取网格与姿态，设置灯光、材质和相机 |
| 6　编码 | [film/encode_showcase.py](film/encode_showcase.py) · [playback_timing.py](film/playback_timing.py) | 将 468 帧画面编码为 24.375 秒的影片 |

**复查实验**　[measurements](measurements/) 计算滚落、浸没和事件时间。[checks](checks/) 核查物理、几何和影片。[benchmarks](benchmarks/) 比较性能和对照实验。[tests](tests/) 可以用 `python -m unittest discover` 运行。[cluster](cluster/) 存放 Slurm 脚本和分帧程序。

**数据位置**　[cache](cache/) 存输入和仿真状态，[results](results/) 存测量结果、对照实验和渲染记录，[receipts](receipts/) 存四个机位的文件校验清单。[docs](docs/) 包括核查记录和辅助机位说明。新试验使用 [prepare_trial.py](prepare_trial.py)，归档校验使用 [release_manifest.py](release_manifest.py)。

## 看哪一段

以下使用成片时间。碰撞时刻按物理子步计，完全浸没和重新露出按相机采样时刻计。第 2 只先擦到腹部边缘，再压上白色腹面。第 4 只受第 5 只碰撞后滚落，第 5 只短暂离开腹面后重新落回。

| 兔子 | 释放 | 初触叶片 | 离叶 | 初触腹部区域 | 整体在水下的画面 | 露出并达到漂浮判据 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.70 s | 7.98 s | 8.96 s | 9.28 s | 11.04–11.67 s | 11.72 s |
| 2 | 9.89 s | 10.19 s | 11.10 s | 11.23 s | 13.33–14.06 s | 14.22 s |
| 3 | 12.08 s | 12.32 s | 13.38 s | 13.51 s | 14.64–16.56 s | 16.61 s |
| 4 | 14.26 s | 14.51 s | 15.41 s | 15.56 s | 19.43–20.68 s | 20.83 s |
| 5 | 16.45 s | 16.76 s | 17.78 s | 18.14 s | 留在腹面 | — |

[事件时间轴](results/lotus_timeline.json)同时记录物理秒、播放秒与从零起算的源帧号。播放速率为物理时间的 0.8 倍，物理状态按 24 Hz 输出，以 96/5 fps 编码。前段有 145 个状态，后段有 325 个，两段共用一个交接状态。成片取 144 + 324 个帧区间的左端点，保持 468 帧连续，时长 24.375 秒。最后一个状态只用于边界和续算检查。

## 运行和查看

本目录是唯一场景，统一入口为 [produce.py](produce.py)。以下命令均在本目录执行。流体、奶蛙和玻璃水槽模块已合并到这里，公共代码、模型与环境光仍在上两级的 [Naiwa_Final](../../)。推荐 Python 3.11、Taichi 1.7.4 和 Blender 5.2.2。Windows 上可以使用下列 PowerShell 设置。

```powershell
$py = "$env:LOCALAPPDATA\NaiwaACG\runtime\Scripts\python.exe"
$blender = "$env:ProgramFiles\Blender Foundation\Blender 5.2\blender.exe"
& $py release_manifest.py
& $py produce.py --check-only
```

- **快速看效果**　用播放器打开主片，或双击 [Inspect_Lotus.cmd](Inspect_Lotus.cmd) 加载可拖动的 Blender 时间轴。顶部菜单可以选择水面实面、线框和隐藏。标记包括五次触叶、五次触腹、兔间碰撞与四次沉浮。Blender 第 391 帧对应成片 20.3125 秒。
- **核对文件**　完整本地版本运行 `release_manifest.py`。纯 Git 副本省略 `cache/{entry_water,water}/F####.npz` 和 `cache/entry_restart.npz`，使用 `release_manifest.py --allow-sparse`。此时仍检查成片和归档记录，不能重验缺失的 470 个水面文件。部分拷贝的水面会被拒绝。
- **复核数值**　`produce.py --check-only` 在独立的临时目录运行，保留发布时的结果。加 `--refresh-evidence` 才会就地更新检查记录。仿真模式会写入新结果，使用独立副本。
- **回读影片**　`check_workstation_playback.py` 用 Blender 解码，完整检查会写入一份新的机器回读记录。分发版已有本机回读结果。

## 源码和输入

- [body_deep.py](dynamics/body_deep.py) 计算奶蛙运动。[entry_water.py](fluid/entry_water.py) 和 [water_deep.py](fluid/water_deep.py) 实现粒子与网格更新，[slip_tank.py](fluid/slip_tank.py) 处理固壁。
- [cache/geometry/tank.json](cache/geometry/tank.json) 仅保存建立水槽需要的网格和物理参数。同目录的 SDF 和表面采样来自奶蛙模型。重新仿真从这些输入出发，无需加载其他场景的运动轨迹。
- [render_entry.py](rendering/render_entry.py) 组织玻璃水槽和水体材质，调用 [render_entry_base.py](rendering/render_entry_base.py) 和 [render_entry_surface.py](rendering/render_entry_surface.py) 中的 Blender 工具函数。
- 原片和逐帧记录保持不变。[render_provenance.json](results/render_provenance.json) 记录归档帧表及迁移前后的源码摘要。仅验证原始帧表时使用历史摘要，并检查迁移后的源码。新渲染和断点续渲始终使用当前源码摘要。

## 从物理状态到画面

1. [入水计算](fluid/simulate_entry.py)求解六秒钟的水、蛙体和叶片状态，保存粒子、速度场和叶柄状态。[入水网格](geometry/mesh_entry_rolloff.py)构建玻璃边界处的光学表面。
2. [流体步进](fluid/run_online_water.py)每秒推进 192 步。[力学步进](dynamics/online_bunnies.py)在每次压力交换之间算两个子步，处理刚体旋转、摩擦、叶片形变、弹性腹面和接触约束。释放只给定时间、位置、高度和朝向。五只均从静止开始。
3. 在同一初态下运行无兔、仅禁用 4 与 5 之间接触、移除第 5 只这三组对照。它们用于区分入水余波、碰撞及额外负载的影响。
4. [表面重建](geometry/mesh_bunny_water.py)和[接触处细化](geometry/refine_water_contact.py)把计算出的水体、脱离水面的液滴与湿润玻璃交给 Cycles。几何检查和回放读取同一套状态。光学水面是离散流体的重建，误差另见[核查记录](docs/AUDIT.md)。
5. [主片渲染](rendering/render_showcase.py)逐帧检查相机、场景文件、轨迹、水面与 PNG。通过后用 [Blender 编码](film/encode_showcase.py)，验证 MP4 时钟、画幅和每帧图像。既有三部辅助影片同样使用当前轨迹。

## 重算与渲染

渲染需要逐帧水面。重新求解需要 NVIDIA CUDA 及支持 C++17 的 g++ 或 clang++。独立环境先运行 `python -m pip install -r ../../requirements.txt`。

### 核查或重渲染归档影片

下列命令各自独立。重渲染会生成新影片，建议先复制完整目录。

```powershell
# 在隔离目录复查 384 Hz 接触、实体网格和相机可见性
& $py produce.py --check-only --geometry-checks --substeps --blender $blender

# 使用归档物理状态和原镜头重渲染主片
& $py produce.py --camera showcase --blender $blender

# 在 Blender 中重新解码并核对影片
& $blender -b --factory-startup --python-exit-code 1 -P checks/check_workstation_playback.py -- --view showcase
```

### 从零开始独立实验

[创建实验目录](prepare_trial.py)会复制源码、几何、材料和数值初始条件，保留原片及归档数据不动。另一次入水的水花可能飞得更高，因此实验目录使用 [79 mm 固定镜头](rendering/trial_camera.py)。保持机位、朝向、画幅及 2% 留白检查不变，主片保留原来的 81.728 mm 镜头。新目录必须尚不存在。

```powershell
$trial = Join-Path (Resolve-Path ../../../..).Path "Naiwa-Study-A"
$trialScene = & $py prepare_trial.py $trial
if ($LASTEXITCODE -ne 0) { throw "Could not create an independent study" }
Push-Location -LiteralPath $trialScene
try {
    & $py produce.py --from-entry --simulate --stable-sums --geometry-checks --substeps --check-only --blender $blender
    if ($LASTEXITCODE -ne 0) { throw "The numerical or geometric checks failed" }
}
finally {
    Pop-Location
}
```

若已有与该实验匹配的六秒入水检查点和水面，在**实验目录中**去掉 `--from-entry` 可从湿态开始。要查看新实验，在实验目录中运行 `& $py produce.py --camera showcase --blender $blender`。数值试验与光学拍摄分开执行，实验影片有自己的相机标识和输入校验值。

`--camera` 也可以选择 `detail`、`overhead`、`fixed_side`。在 Linux 集群使用 [Slurm 入口](cluster/cluster_showcase.sbatch) 和 [分帧程序](cluster/render_queue.py)。在共享目录用 `prepare` 建立计算清单，使用 `worker cpu` 或 `worker gpu` 领取批次。待每个批次都有完成记录，再用 `assemble` 合并。相机或源数据改变后需新建队列目录。

**复现范围**　主片和辅助片来自同一次 FP32 流固仿真。要还原片中的事件和时刻，请直接用归档状态。独立 CUDA 重算时，浮点累加顺序和平台差异会影响接触点、滚落路径与时间。一次单独的 FP32 试算中，第 4 只虽落水后浮回，最深时仍有约 8.6 cm 露在水面上方，逐顶点检查据此拒绝了该次输出。

新算例可使用 `--stable-sums`，将粒子和冲量归并改为定点累加。这个选项只在重算时起作用。它保留重力、材料和接触参数，会产生独立于主片的新轨迹。两份独立目录在同一台 RTX 4060 上重算后，470 份数值文件的校验值全部一致。[两次计算的逐项对照](results/stable_repeat.json)与[主片和附加实验的差异](results/rebuild_comparison.json)分别记录这两类问题。具体操作见 [AUDIT.md](docs/AUDIT.md)。
