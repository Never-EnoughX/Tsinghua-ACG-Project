# 固定俯拍版

[打开俯拍成片](Naiwa_Lotus_Buoyant_Overhead.mp4) · [打开侧面成片](Naiwa_Lotus_Buoyant_FixedSide.mp4)

镜头位于玻璃缸正上方，垂直向下。俯拍便于跟踪兔子在荷叶、奶蛙与水面上的水平位移，以及波纹到达玻璃边界后的变化。需要查看兔子与水线的垂直距离时，可切换到同一时刻的侧面版。

两部影片使用同一条仿真、同一组水面和同一播放时钟。每部共有468帧，画幅为1280 × 720。完整物理时间为19.5秒，以0.8倍速播放，时长24.375秒。播放到约10.73秒可找见1号自然滚入开放水域，约17.84秒可看5号撞到4号，约19.74秒可看4号滚入水中。

## 在本目录运行

```powershell
$py = "$env:LOCALAPPDATA\NaiwaACG\runtime\Scripts\python.exe"
$blender = "$env:ProgramFiles\Blender Foundation\Blender 5.2\blender.exe"
& $py verify_overhead.py
& $py render_overhead.py --blender $blender
& $blender -b --factory-startup --python-exit-code 1 -P encode_overhead.py
& $py verify_overhead.py --render-directory .render_work/overhead
```

第一条命令读取本地 MP4 的实际采样时间，复核468条光学水面与渲染输入记录、固定机位及全部解码帧的画质报告。其余三条用于重新渲染俯拍、编码、逐帧回读以及复核新输出。集群分片渲染与合并使用 `cluster_overhead.py` 与 `cluster_overhead.sbatch`。完整的仿真参数、事件时刻与力学核查见[项目说明](README.md)。
