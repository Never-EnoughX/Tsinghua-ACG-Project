# 斜视细节版

[观看 1080p 斜视成片](Naiwa_Lotus_Buoyant_Detail.mp4) · [侧面全景](Naiwa_Lotus_Buoyant_FixedSide.mp4) · [正俯拍](Naiwa_Lotus_Buoyant_Overhead.mp4)

[三幅原分辨率对照图](results/detail_stills/Detail_Contact.jpg)取自成片9.32、17.86与20.52秒，分别展示首次着腹、两兔碰撞与4号没入水下。

镜头以约42°俯角、54.5 mm 焦距，对着荷叶出口、蛙腹和东侧入水区。可以同时观察兔子转动、蛙腹受压以及入水后的水面响应。五只兔子的运动、荷叶形变和水面与另两部影片使用同一仿真。播放约17.84秒时，5号兔子撞到4号。约19.74秒时，4号兔子滚入开放水域。约20.99秒时，它开始持续浮在水面。

成片为1920 × 1080，Cycles 每像素64次采样。物理时间共19.5秒，以0.8倍速呈现为24.375秒，固定帧率19.2 fps。片头144帧和五兔续段324帧使用同一机位。

## 复现

在本变体目录运行下列 PowerShell 命令。第一条 Python 命令可单独运行，检查分发的成片。随后三条从已有物理与水面缓存重新渲染、编码并核对。

```powershell
$py = "$env:LOCALAPPDATA\NaiwaACG\runtime\Scripts\python.exe"
$blender = "$env:ProgramFiles\Blender Foundation\Blender 5.2\blender.exe"
& $py verify_detail.py
& $py render_detail.py --blender $blender
& $blender -b --factory-startup --python-exit-code 1 -P encode_detail.py
& $py verify_detail.py --render-directory .render_work/detail
```

集群任务使用 `cluster_detail.py` 和 `cluster_detail.sbatch`。两段各自的源图清单存于 `results/detail_inputs/`。全片468帧的回读结果、电影时钟、相机与成片的 SHA-256 记录在[本机位的编码核验报告](results/detail_playback.json)。
