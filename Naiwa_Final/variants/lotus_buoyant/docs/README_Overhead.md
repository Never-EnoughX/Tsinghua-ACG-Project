# 固定正俯拍

[打开俯拍](../Naiwa_Lotus_Buoyant_Overhead.mp4)　[主片](../Naiwa_Lotus_Buoyant_Showcase.mp4)　[侧面](../Naiwa_Lotus_Buoyant_FixedSide.mp4)　[近景](../Naiwa_Lotus_Buoyant_Detail.mp4)

相机从上方垂直向下，便于跟踪荷叶到蛙腹的水平位移、兔子的滚落方向和波纹触及玻璃边界的过程。镜头方向和画幅固定，1280 × 720，Cycles 每像素最多 40 个样本。四部成片共用一条仿真记录和一组水面。物理过程长 19.5 秒，播放时长 24.375 秒。

- 约 10.31 秒，第 1 只自行滚入开放水域。
- 约 17.84 秒，第 5 只撞到第 4 只。
- 约 18.91 秒，第 4 只滚入开放水域。切到同一时刻的[侧面](../Naiwa_Lotus_Buoyant_FixedSide.mp4)可以核对水线和深度。

## 核对和重渲染

在有全套水面缓存的独立副本中运行。环境变量和工具版本见[项目说明](../README.md)。

```powershell
& $py checks/verify_overhead.py
& $py produce.py --camera overhead --blender $blender
& $blender -b --factory-startup --python-exit-code 1 -P checks/check_workstation_playback.py -- --view overhead
```

[相机范围](../results/overhead_framing.json)　[编码核验](../results/overhead_playback.json)　[本机逐帧复核](../results/overhead_workstation_readback.json)
