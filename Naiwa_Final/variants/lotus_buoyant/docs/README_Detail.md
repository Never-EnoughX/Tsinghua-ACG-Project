# 固定斜视近景

[打开 1080p 近景](../Naiwa_Lotus_Buoyant_Detail.mp4)　[主片](../Naiwa_Lotus_Buoyant_Showcase.mp4)　[侧面](../Naiwa_Lotus_Buoyant_FixedSide.mp4)　[俯拍](../Naiwa_Lotus_Buoyant_Overhead.mp4)

这个机位侧重荷叶出口、蛙腹和入水区。新轨迹中第 4 只滚得较远，因此重新选了 [D 机位](../rendering/detail_camera.py)。焦距 52.2 mm，俯角约 47°。相机从头到尾固定，同步保留主片的 468 帧与 24.375 秒时长，画幅为 1920 × 1080，Cycles 每像素最多 64 个样本。

![首次触腹、两兔碰撞以及第 4 只完全浸没的细节](../results/detail_stills/Detail_Contact.jpg)

上图依次对应播放 9.32、17.86 和 20.52 秒。每幅图按一个源像素对应一个输出像素裁切。[裁切记录](../results/detail_stills/Detail_Contact.json)保存源帧、坐标和校验值。第 4 只在约 18.91 秒进入开放水域，19.43 秒开始全身位于连通水面以下，约 20.83 秒达到持续漂浮判据。

[取景检查](../results/detail_framing.json)比较四个相机姿态和若干关键时刻的玻璃边缘遮挡。[逐帧视线测试](../results/detail_sightlines.json)覆盖所有可见的兔子及其直接投影。直接投影不包含玻璃折射，水下形状仍需对照实际渲染。

## 核对和重渲染

在包含完整光学缓存的独立副本中运行。环境变量和工具版本见[项目说明](../README.md)。

```powershell
& $py checks/verify_detail.py
& $py produce.py --camera detail --blender $blender
& $blender -b --factory-startup --python-exit-code 1 -P checks/check_workstation_playback.py -- --view detail
```

[编码记录](../results/detail_playback.json)包含视频时钟、SHA-256 和逐帧解码误差。[本机复核](../results/detail_workstation_readback.json)在取回 MP4 后独立检查画面连续性。
