# 悠闲的奶蛙 · Laid-Back Naiwa

清华大学高级计算机图形学课程项目 · Physical Simulation

[**观看主片**](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Showcase.mp4)　[侧面](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_FixedSide.mp4)　[正俯视](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Overhead.mp4)　[腹部近景](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Detail.mp4)

一只奶蛙落入玻璃水槽，翻身仰浮。五只 Stanford Bunny 依次从静止落到荷叶上，压弯叶片，滑向奶蛙的肚皮。第 1 只自行滚入水中。第 5 只撞到了第 4 只，改变了它的支撑状态。前四只先后完全没入水中，又浮回水面。

主片采用 2880 × 2880 固定斜俯视，时长 24.375 秒。四个机位共用同一组物理状态和播放时钟。可以从 1.77 秒看入水，从 7.70 秒看第一只兔子落到叶面，从 17.84 秒看碰撞，从 20.31 秒看腹部支撑和水下的兔子。

![初次触腹、兔间碰撞和第 4 只浸没时的 1:1 近景](Naiwa_Final/variants/lotus_buoyant/results/detail_stills/Detail_Contact.jpg)

## 从哪里看起

[源码导航](Naiwa_Final/variants/lotus_buoyant/README.md#源码导航)按运行顺序列出文件。直接看实现可从 [力学](Naiwa_Final/variants/lotus_buoyant/dynamics/) · [流体](Naiwa_Final/variants/lotus_buoyant/fluid/) · [水面重建](Naiwa_Final/variants/lotus_buoyant/geometry/) · [Blender 渲染](Naiwa_Final/variants/lotus_buoyant/rendering/) · [视频编码](Naiwa_Final/variants/lotus_buoyant/film/) 开始。

唯一场景在 [lotus_buoyant](Naiwa_Final/variants/lotus_buoyant/)。用 [Inspect_Lotus.cmd](Naiwa_Final/variants/lotus_buoyant/Inspect_Lotus.cmd) 可以在 Blender 中逐帧查看。入水和兔子阶段共用本目录的求解代码，入口为 [produce.py](Naiwa_Final/variants/lotus_buoyant/produce.py)。

| 内容 | 入口 |
| --- | --- |
| 复现与核查 | [本地操作说明](Naiwa_Final/variants/lotus_buoyant/README.md) · [数值、图像和局限](Naiwa_Final/variants/lotus_buoyant/docs/AUDIT.md) · [项目入口](Naiwa_Final/variants/lotus_buoyant/produce.py) |
| 叶片与接触 | [荷叶模态和叶柄](Naiwa_Final/variants/lotus_buoyant/dynamics/lotus_contact.py) · [刚体与弹性腹面](Naiwa_Final/variants/lotus_buoyant/dynamics/rotating_contact.py) · [物理子步](Naiwa_Final/variants/lotus_buoyant/dynamics/online_bunnies.py) |
| 水体与耦合 | [PIC/FLIP](Naiwa_Final/variants/lotus_buoyant/fluid/water_deep.py) · [固壁压力投影](Naiwa_Final/variants/lotus_buoyant/fluid/slip_tank.py) · [水压反馈](Naiwa_Final/variants/lotus_buoyant/fluid/rotating_water_solids.py) |
| 数值对照 | [滚落原因](Naiwa_Final/variants/lotus_buoyant/results/rolloff_events.json) · [沉浮](Naiwa_Final/variants/lotus_buoyant/results/resurfacing.json) · [片尾抖动](Naiwa_Final/variants/lotus_buoyant/results/jitter_history.json) |
| 期中材料 | [PDF](Midterm_Report/Midterm%20report.pdf) · [中英文 LaTeX 工作稿与配图](Midterm_Report/Lotus_Update/) |

## 快速检查

使用 Python 3.11，在仓库根目录运行以下命令。第一项检查复核文件、物理记录与影片时钟，第二项在单独目录重新计算接触、沉浮和时间轴等指标。

```sh
python -m pip install -r Naiwa_Final/requirements.txt
cd Naiwa_Final/variants/lotus_buoyant
python release_manifest.py --allow-sparse
python produce.py --check-only
```

Git 省略了两段共 470 个水面文件和湿态续算检查点。带完整缓存的本地项目可以直接渲染。要重新计算物理过程，需要支持 CUDA 的 NVIDIA GPU、C++17 编译器和 Blender 5.2。重新仿真会更新缓存。建议在独立副本中运行，详细命令和复现范围见[操作说明](Naiwa_Final/variants/lotus_buoyant/README.md)。

## 素材与参考

奶蛙网格、贴图和建模脚本见[模型目录](Naiwa_Final/assets/naiwa/)，造型参考[社区三视图](https://naiwahub.com/zh/memes/community-naiwa-46284fb72302)。兔子使用 Stanford University Computer Graphics Laboratory 的扫描模型。第三方素材的来源与使用条件见 [Stanford Bunny](Naiwa_Final/assets/bunny/SOURCE.md) 和 [Poly Haven](Naiwa_Final/assets/lighting/license.txt)。

水体呈现参考了 [SPH_Project](https://github.com/jason-huang03/SPH_Project)、[ACG-Project](https://github.com/Tbl0x7D6/ACG-Project) 和 [Stable-Fluid](https://github.com/RYQ-22/Stable-Fluid)。Codex 协助实现、调试、渲染与整理项目材料。
