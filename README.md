# 悠闲的奶蛙 · Laid-Back Naiwa

清华大学高级计算机图形学课程项目 · Physical Simulation

[**观看新版全景**](Naiwa_Final/variants/lotus_buoyant/showcase/Naiwa_Lotus_Buoyant_Showcase.mp4)　·　[下载 MP4](https://raw.githubusercontent.com/Never-EnoughX/Tsinghua-ACG-Project/main/Naiwa_Final/variants/lotus_buoyant/showcase/Naiwa_Lotus_Buoyant_Showcase.mp4)　·　[仿真源码、轨迹与复现步骤](Naiwa_Final/variants/lotus_buoyant/showcase/)

奶蛙落入玻璃水槽，翻身仰浮。五只 Stanford Bunny 依次压弯荷叶，滑到弹性腹部。第四只在约 15.57 秒接触腹部后侧卧，第五只在约 17.94 秒撞到它。两只随后先后滚落。五只兔子都曾完全没入水中，最终浮回水面。

本次在 H100 上从入水开始重新仿真全缸水体，使用 Blender Cycles 渲染 468 帧。固定斜俯视全景为 2880 × 2880，按 0.8 倍速播放，全长 24.375 秒。

![第五只兔子与第四只在奶蛙腹部相遇](Naiwa_Final/variants/lotus_buoyant/showcase/contact.png)

## 当前版本

| 内容 | 入口 |
| --- | --- |
| 复现与校验 | [运行说明](Naiwa_Final/variants/lotus_buoyant/showcase/README.md) · [组装场景与仿真](Naiwa_Final/variants/lotus_buoyant/showcase/run.py) · [核查脚本](Naiwa_Final/variants/lotus_buoyant/showcase/verify.py) |
| 本次更新的动力学 | [荷叶与释放点](Naiwa_Final/variants/lotus_buoyant/showcase/dynamics/lotus_contact.py) · [刚体接触](Naiwa_Final/variants/lotus_buoyant/showcase/dynamics/rotating_contact.py) · [物理子步](Naiwa_Final/variants/lotus_buoyant/showcase/dynamics/online_bunnies.py) |
| 共用模块 | [流体求解](Naiwa_Final/variants/lotus_buoyant/fluid/) · [水面重建](Naiwa_Final/variants/lotus_buoyant/geometry/) · [渲染](Naiwa_Final/variants/lotus_buoyant/rendering/) · [编码](Naiwa_Final/variants/lotus_buoyant/film/) |
| 实测结果 | [承重姿态](Naiwa_Final/variants/lotus_buoyant/showcase/cache/new_audit.json) · [沉浮](Naiwa_Final/variants/lotus_buoyant/showcase/results/resurfacing.json) · [碰撞](Naiwa_Final/variants/lotus_buoyant/showcase/results/bunny_pairs.json) · [成片校验](Naiwa_Final/variants/lotus_buoyant/showcase/results/showcase_playback.json) |
| 期中材料 | [PDF](Midterm_Report/Midterm%20report.pdf) · [中英文 LaTeX 工作稿与配图](Midterm_Report/Lotus_Update/) |

## 历史四机位

本次只重新渲染了全景。以下四段影片、原目录中的缓存与检查记录对应上一次仿真。原版的运行入口和检查方法见[四机位说明](Naiwa_Final/variants/lotus_buoyant/README.md)。

[旧版全景](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Showcase.mp4)　[侧面](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_FixedSide.mp4)　[正俯视](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Overhead.mp4)　[腹部近景](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Detail.mp4)

## 素材与参考

奶蛙网格、贴图和建模脚本见[模型目录](Naiwa_Final/assets/naiwa/)，造型参考[社区三视图](https://naiwahub.com/zh/memes/community-naiwa-46284fb72302)。兔子使用 Stanford University Computer Graphics Laboratory 的扫描模型。第三方素材的来源与使用条件见 [Stanford Bunny](Naiwa_Final/assets/bunny/SOURCE.md) 和 [Poly Haven](Naiwa_Final/assets/lighting/license.txt)。

水体呈现参考了 [SPH_Project](https://github.com/jason-huang03/SPH_Project)、[ACG-Project](https://github.com/Tbl0x7D6/ACG-Project) 和 [Stable-Fluid](https://github.com/RYQ-22/Stable-Fluid)。Codex 协助实现、调试、渲染与整理项目材料。
