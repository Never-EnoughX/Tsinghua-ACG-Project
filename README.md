# 悠闲的奶蛙 · Laid-Back Naiwa

清华大学高级计算机图形学课程项目 · Physical Simulation

奶蛙落入玻璃水槽，翻身仰浮。五只 Stanford Bunny 依次落到荷叶上，压弯叶片，滑向奶蛙的肚皮。第 1 只自行滚落，第 4 只则在第 5 只的碰撞后落水。三个机位共用同一组仿真状态。

[1080p 斜视细节](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Detail.mp4) · [固定侧面全景](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_FixedSide.mp4) · [固定俯视](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Overhead.mp4) · [期中报告](Midterm_Report/Midterm%20report.pdf)

![兔子落上蛙腹、两兔碰撞及兔子没入水中的三个时刻](Naiwa_Final/variants/lotus_buoyant/results/detail_stills/Detail_Contact.jpg)

## 从哪里看起

| 内容 | 入口 |
| --- | --- |
| 运行流程、事件时间和量测 | [荷叶版说明](Naiwa_Final/variants/lotus_buoyant/README.md) · [仿真入口](Naiwa_Final/variants/lotus_buoyant/produce.py) |
| 荷叶弯曲、刚体接触和弹性腹面 | [荷叶模态](Naiwa_Final/variants/lotus_buoyant/lotus_contact.py) · [接触冲量](Naiwa_Final/variants/lotus_buoyant/rotating_contact.py) |
| PIC/FLIP 水体和液固耦合 | [粒子与网格](Naiwa_Final/variants/tank_entry_v3/water_deep.py) · [压力投影](Naiwa_Final/variants/lotus_buoyant/slip_tank.py) · [水压反馈](Naiwa_Final/variants/lotus_buoyant/rotating_water_solids.py) |
| 数值对照 | [滚落原因](Naiwa_Final/variants/lotus_buoyant/results/rolloff_events.json) · [沉浮记录](Naiwa_Final/variants/lotus_buoyant/results/resurfacing.json) · [压力交换](Naiwa_Final/variants/lotus_buoyant/results/pressure_exchange.json) |
| 报告材料 | [中英文 LaTeX 工作稿与配图](Midterm_Report/Lotus_Update/) |

## 复现

使用 Python 3.11，在仓库根目录运行以下命令。CPU 检查会读取随仓库提供的运动轨迹、接触记录和水位数据，重新计算验证结果。

```sh
python -m pip install -r Naiwa_Final/requirements.txt Pillow
cd Naiwa_Final/variants/lotus_buoyant
python produce.py --check-only
```

完整重算需要 NVIDIA CUDA、支持 C++17 的 g++ 或 clang++ 以及 Blender 5.2。把 Blender 加入 PATH 后，在上述目录运行

```sh
python produce.py --from-entry --simulate --blender blender
```

这条命令从奶蛙入水开始，重建逐帧水面和续算检查点，再计算五兔场景与对照组并渲染侧视成片。Git 中省略了约 1.09 GiB 的逐帧水面和续算检查点。直接重渲染、Blender 时间轴回放和逐帧来源核验需要这些文件。重算会更新缓存和结果，建议在独立副本中运行。

## 素材与参考

奶蛙网格、贴图和建模脚本见[模型目录](Naiwa_Final/assets/naiwa/)，造型参考[社区三视图](https://naiwahub.com/zh/memes/community-naiwa-46284fb72302)。兔子使用 Stanford University Computer Graphics Laboratory 的扫描模型。第三方素材的来源与使用条件见 [Stanford Bunny](Naiwa_Final/assets/bunny/SOURCE.md) 和 [Poly Haven](Naiwa_Final/assets/lighting/license.txt)。

水体呈现参考了 [SPH_Project](https://github.com/jason-huang03/SPH_Project)、[ACG-Project](https://github.com/Tbl0x7D6/ACG-Project) 和 [Stable-Fluid](https://github.com/RYQ-22/Stable-Fluid)。Codex 协助实现、调试、渲染与整理项目材料。
