# Physical Simulation

清华大学高级计算机图形学课程项目 · Physical Simulation

[**观看压强版全景**](Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/Naiwa_Lotus_Buoyant_Showcase.mp4)　·　[下载 MP4](https://raw.githubusercontent.com/Never-EnoughX/Tsinghua-ACG-Project/main/Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/Naiwa_Lotus_Buoyant_Showcase.mp4)　·　[仿真方法、分段时间与复现步骤](Naiwa_Final/variants/lotus_buoyant/showcase/README.md)

奶蛙落入玻璃水槽，翻身仰浮。五只 Stanford Bunny 依次压弯荷叶，滑到弹性腹部。第四只先碰到第二只，约 15.83 秒接触腹部，随后滚入水中。第 1、3、4 只完全浸没后浮回水面，第 2、5 只留在腹部。

奶蛙与兔子共用[网格面压强积分](Naiwa_Final/variants/lotus_buoyant/showcase/fluid/pressure_faces.py)。每个流体步从液体侧压强计算作用在固体上的冲量和角冲量，弹性腹面还会受到局部压力。水体使用 2,983,160 个粒子，物理仿真时长 19.5 秒。

H100 集群使用 Blender Cycles 重新渲染全部 468 帧。固定斜俯视全景为 2880 × 2880，按 0.8 倍速播放，全长 24.375 秒。

![五只兔子同框，三只在水里，两只在奶蛙腹部附近，播放时间约 18.39 秒](Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/stills/rabbit/frame_0209.png)

## 源码与已发布的成片

| 内容 | 入口 |
| --- | --- |
| 复现与校验 | [运行说明](Naiwa_Final/variants/lotus_buoyant/showcase/README.md) · [组装场景与仿真](Naiwa_Final/variants/lotus_buoyant/showcase/run.py) · [核查脚本](Naiwa_Final/variants/lotus_buoyant/showcase/verify_pressure.py) |
| 动力学 | [入水与压力反馈](Naiwa_Final/variants/lotus_buoyant/showcase/fluid/simulate_entry.py) · [弹性腹面](Naiwa_Final/variants/lotus_buoyant/showcase/dynamics/pressure_body.py) · [荷叶与释放点](Naiwa_Final/variants/lotus_buoyant/showcase/dynamics/lotus_contact.py) · [刚体接触](Naiwa_Final/variants/lotus_buoyant/showcase/dynamics/rotating_contact.py) · [物理子步](Naiwa_Final/variants/lotus_buoyant/showcase/dynamics/online_bunnies.py) |
| 共用模块 | [流体求解](Naiwa_Final/variants/lotus_buoyant/fluid/) · [水面重建](Naiwa_Final/variants/lotus_buoyant/geometry/) · [渲染](Naiwa_Final/variants/lotus_buoyant/rendering/) · [编码](Naiwa_Final/variants/lotus_buoyant/film/) |
| 实测结果 | [奶蛙压强](Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/frog_pressure.json) · [承重姿态](Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/posture.json) · [沉浮](Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/resurfacing.json) · [碰撞](Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/results/bunny_pairs.json) · [成片校验](Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/results/showcase_playback.json) |
| 课堂展示 | [运行说明](Classroom/README.md) · [荷叶承重实验](Classroom/leaf/leaf_load.py) · [腹部慢放](Classroom/slow_motion/replay.py) · [局部镜头](Classroom/slow_motion/cuts.py) · [旋转片尾](Classroom/orbit/camera.py) |
| 期中材料 | [PDF](Midterm_Report/Midterm%20report.pdf) · [中英文 LaTeX 工作稿与配图](Midterm_Report/Lotus_Update/) |

## 历史成片

本次重新渲染了全景。[上一版 H100 全景](Naiwa_Final/variants/lotus_buoyant/showcase/Naiwa_Lotus_Buoyant_Showcase.mp4)和下方更早的四个机位各自保留原有仿真记录。旧版运行入口和检查方法见[四机位说明](Naiwa_Final/variants/lotus_buoyant/README.md)。

[旧版全景](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Showcase.mp4)　[侧面](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_FixedSide.mp4)　[正俯视](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Overhead.mp4)　[腹部近景](Naiwa_Final/variants/lotus_buoyant/Naiwa_Lotus_Buoyant_Detail.mp4)

## 素材与参考

奶蛙网格、贴图和建模脚本见[模型目录](Naiwa_Final/assets/naiwa/)，造型参考[社区三视图](https://naiwahub.com/zh/memes/community-naiwa-46284fb72302)。兔子使用 Stanford University Computer Graphics Laboratory 的扫描模型。第三方素材的来源与使用条件见 [Stanford Bunny](Naiwa_Final/assets/bunny/SOURCE.md) 和 [Poly Haven](Naiwa_Final/assets/lighting/license.txt)。

水体呈现参考了 [SPH_Project](https://github.com/jason-huang03/SPH_Project)、[ACG-Project](https://github.com/Tbl0x7D6/ACG-Project) 和 [Stable-Fluid](https://github.com/RYQ-22/Stable-Fluid)。Codex 协助实现、调试、渲染与整理项目材料。
