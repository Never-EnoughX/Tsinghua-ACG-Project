# 悠闲的奶蛙 · 流固压强耦合

[**观看压强版全景**](pressure_results/Naiwa_Lotus_Buoyant_Showcase.mp4) · [下载 MP4](https://raw.githubusercontent.com/Never-EnoughX/Tsinghua-ACG-Project/main/Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results/Naiwa_Lotus_Buoyant_Showcase.mp4) · [逐帧记录](pressure_results/results/showcase_playback.json) · [复查脚本](verify_pressure.py)

这段 24.375 秒的固定全景由 H100 集群上的 Blender Cycles 渲染。镜头焦距 79 mm，画面为 2880 × 2880，采样上限为 128。前 144 帧展示奶蛙入水，后 324 帧展示五只兔子依次下落。两段在仿真第 6 秒共用同一张水面网格，衔接处只编码一次。仿真按 24 Hz 记录，成片按 19.2 帧/秒播放。

| 播放时间 | 仿真事件 |
| --- | --- |
| 9.34、11.32 秒 | 第一只、第二只先后接触腹面。 |
| 13.44–14.19 秒 | 第三只先碰到第二只，约 14.04 秒接触腹面，随后与第一只碰撞。 |
| 15.60–16.55 秒 | 第四只先碰到第二只，约 15.83 秒接触腹面，随后滚入水中。 |
| 17.98–18.41 秒 | 第五只碰到第二只，随后落到腹面。 |
| 收尾 | 第一、三、四只浮在水面，第二、五只留在奶蛙身上。 |

### 复查本次成片

使用 Python 3.11 或 3.12，从仓库根目录运行下列命令。复查不需要 GPU。脚本读取影片时钟，复核 468 帧的水面、轨迹与渲染输入，检查集群上的逐帧解码记录，并从轨迹重算压强传递、腹部接触和沉浮。沉浮一项会显示五只兔子各自的结果。

~~~sh
python -m pip install -r Naiwa_Final/requirements.txt
cd Naiwa_Final/variants/lotus_buoyant/showcase
python -B verify_pressure.py
~~~

Git 保留[两段轨迹和冲量](pressure_results/cache/)、[渲染与几何检查](pressure_results/results/)和[文件校验值](pressure_results/files.json)。重新生成逐帧水面和原始渲染序列时，[run.py](run.py) 会在仓库之外组装场景，先校验原始静态输入，再装入下列求解代码。

| 环节 | 实现 |
| --- | --- |
| 压强积分 | [pressure_faces.py](fluid/pressure_faces.py) 用固体单元中心的距离场判定归属，每个接水网格面仅累加一次。压强取自当前投影的液体侧。 |
| 入水阶段（0–6 秒） | [simulate_entry.py](fluid/simulate_entry.py) 在重力下释放奶蛙。以 192 Hz 积分躯干的平动和转动，保存最后一次待施加的水压冲量。此阶段腹面随躯干一起运动。 |
| 后续 13.5 秒 | [run_online_water.py](fluid/run_online_water.py) 恢复水粒子、速度、压强和待施加冲量。[online_bunnies.py](dynamics/online_bunnies.py) 把每次冲量平均分给两个 384 Hz 力学子步。 |
| 弹性腹面 | [pressure_body.py](dynamics/pressure_body.py) 按表面速度插值的转置，将水压投影到腹部模态和局部组织自由度。刚体总冲量只更新一次。 |

设法向量从固体指向水，网格间距为 $h$，物理压强为 $p$。投影场存储 $P=p\,\Delta t/(\rho h)$。单面冲量为 $\Delta\mathbf J=-\mathbf n\rho h^3P$，关于质心的角冲量为 $(\mathbf x_f-\mathbf x_c)\times\Delta\mathbf J$。静水浮力已包含在面压强之中。浸没体积只用于诊断，躯干不再叠加排水浮力或经验阻力。该离散模型采用阶梯状体素边界、显式滞后一个水步的法向压力反馈，没有另外求解黏性切向应力。

### H100 实测

采用 2,983,160 个水粒子，模拟 19.5 秒。初次试算中，奶蛙下落时与荷叶外缘相交。对比多组初值后，选用的[初始质心](pressure_results/cache/entry_water/solver.json)为 $(1.735,-0.03,3.95)$ m，初速度为 $(-0.98,0.035,0)$ m/s，初始倾角为 14° 和 2°。这些参数只用于释放时刻。后续轨迹由重力、接触和水压决定。

* [入水第一秒](pressure_results/results/entry_clearance.json)的荷叶处于重力平衡，尚未受到水体冲量。用记录的压力冲量按 192 Hz 重放奶蛙下落过程，193 个状态均未检测到奶蛙与荷叶、叶柄的三角形相交。另按 24 Hz 检查[入水段](pressure_results/results/entry_character_plant.json)和[兔子段](pressure_results/results/character_plant.json)的植株、奶蛙与玻璃。这些离散检查不能排除两个采样时刻之间的所有接触。

* [奶蛙压力检查](pressure_results/frog_pressure.json) 覆盖 1,152 个入水步和 2,592 个后续水步。最大线冲量分量传递误差为 $6.76\times10^{-13}$ N·s 以内。该误差衡量程序施加的冲量是否与积分值一致，不能用来估计连续流体模型的误差。
* [落点检查](pressure_results/drop_sequence.json) 记录了五只兔子各自的首次腹部接触。腹面网格最大下陷约 13.3 cm。[姿态记录](pressure_results/posture.json) 中，第四只承重时的最大倾角为 108.39°。以局部向上轴相对世界竖直向上的夹角达到 135° 为倒立标准，五只承重时的倒立时长均为零。
* [沉浮检查](pressure_results/resurfacing.json) 显示第 1、3、4 只完全浸没后回浮，第 2、5 只最终仍在肚皮上。因此要求五只全部完全浸没再回浮的检查结果为 false。
* 玻璃接触采用躯干外表面采样点，接触时单独计算法向冲量。报告中的躯干间隙按 24 Hz 复查，[兔子与玻璃](pressure_results/bunny_glass.json) 按 384 Hz 检查。弹性腹面形变参与流体边界，躯干对玻璃的接触代理仍采用未变形外壳。
* 水面重建后，检查靠近奶蛙的顶点、三角形重心和边中点。按 6 mm 的容差，[入水段](pressure_results/results/entry_liquid_triangles.json)最大测得穿入深度为 5.83 mm，[兔子段](pressure_results/results/rabbit_liquid_triangles.json)为 4.27 mm。

### 运行压强仿真

使用项目 Python 环境，从本目录运行。每条命令使用仓库外尚不存在的目录。仅计算物理过程时无需 Blender。

~~~sh
python -B run.py /path/to/pressure-check --prepare-only
python -B run.py /path/to/pressure-solve --physics-only
python -B run.py /path/to/pressure-render --blender /path/to/blender
~~~

进入新目录的 `Naiwa_Final/variants/lotus_buoyant` 后，可运行 `python -B tests/test_pressure_faces.py` 和 `python -B tests/test_pressure_body.py`。前一项默认使用 CPU，设置环境变量 `NAIWA_TEST_CUDA=1` 可在 CUDA 上重复检查。物理计算完成后，[check_frog_pressure.py](checks/check_frog_pressure.py) 逐步比较压强积分结果和实际动量变化，并核对两阶段交接。结果写到新目录的 `results/frog_pressure.json`。

如改变入水姿态后有水滴超出第二阶段的网格，可给启动命令加上 `--air-top 9`，单位为米。在本目录运行 `python -B checks/check_frog_pressure.py` 可单独复查压强版的两段奶蛙冲量。

## 上一版 H100 全景

[播放成片](Naiwa_Lotus_Buoyant_Showcase.mp4) · [姿态检查](cache/new_audit.json) · [沉浮记录](results/resurfacing.json) · [逐帧校验记录](results/showcase_playback.json)

从奶蛙入水开始重算全缸 2,983,160 个水粒子。仿真时长 19.5 秒，刚体与薄壳每秒推进 384 步，流体每秒推进 192 步。每秒记录 24 帧，以每秒 19.2 帧播放。固定 79 mm 全景镜头，2880 × 2880，Cycles 采样上限为 128。

### 上一版成片时间

| 播放时间 | 画面 |
| --- | --- |
| 约 1.7 秒 | 奶蛙入水，水花沿身体两侧向外扩张 |
| 9.28、11.23、13.51 秒 | 前三只兔子依次接触腹部 |
| 15.57 秒 | 第四只接触后转为侧卧 |
| 17.94 秒 | 第五只与第四只开始碰撞 |
| 18.74、19.36 秒 | 第五只、第四只依次结束腹部接触 |
| 约 20.37 秒 | 第四只质心降过静水面高度，继续下沉后回升 |
| 收尾 | 五只兔子都回到水面漂浮 |

### 该成片使用的受力模型

- 头耳单独支撑且转速较低时，把抗滚力臂限制在 8 毫米内。第四只的初始释放点沿世界 Y 负方向移动 3 厘米。落下后由接触、重力和水压决定姿态。
- 兔子间先用凸包筛查，继续用两边的扫描网格和距离场求间隙与法线。对腹部和兔子相互挤压造成的位置误差做交替投影，不重复施加冲量。
- 启用稳定求和。水压和转矩来自本次全缸求解，下一流体步反馈给兔子。躯干使用当步估计的入射水面与排水体积计算浮力。水面重建后做几何贴合修正，不改兔子与奶蛙的物理轨迹。

### 校验与复现旧成片

从仓库根目录使用 Python 3.11 运行。校验脚本检查文件哈希、影片时钟、468 帧的渲染记录和解码记录，并从轨迹重算压力交换、下落顺序和五只兔子的沉浮。

~~~sh
python -m pip install -r Naiwa_Final/requirements.txt
cd Naiwa_Final/variants/lotus_buoyant/showcase
python -B verify.py
~~~

仅在需要复现旧成片时使用 `--published`。旧版的 [online_bunnies.py](published/online_bunnies.py) 与其他输入均按原 [inputs.json](inputs.json) 核验。

~~~sh
python -B run.py /path/to/scene-check --published --prepare-only
python -B run.py /path/to/scene-production --published --blender /path/to/blender
~~~

重算需要 NVIDIA CUDA、C++17 编译器和 Blender 5.2。集群使用 Taichi 1.7.4 和 Blender 5.2.2。批量渲染可按帧分配给不同 GPU，本地入口按顺序执行。不同硬件和版本可能导致浮点差异。Git 保留了主要轨迹、水位测点和水面文件清单，逐帧水面网格与续算检查点需要重新生成。

[碰撞检查](results/) 采用离散采样。兔子之间及兔子与玻璃按 384 Hz 检查，兔子与奶蛙、荷叶按 24 Hz 检查。重建水面与奶蛙模型的近表面检查采用 6 毫米容差。
