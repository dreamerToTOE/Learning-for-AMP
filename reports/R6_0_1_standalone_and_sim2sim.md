# R6-0 / R6-1 · G1 Actor 独立推理与原生 MuJoCo 闭环

2026-12-03 · 从项目 main `137dbd9` 开始。R6-0 为 `COMPLETE`，R6-1 为 `COMPLETE_WITH_LIMITATIONS`。R2 单技能策略在原生 MuJoCo 的 35 个配对初态都走满 10 秒，保留约 2.6 m 的横向漂移。R3 普通判别器策略在两档速度下各有 10/12 个回合跑满，高速档仍未观察到持续慢跑。 [逐回合与汇总 JSON](r6_0_1_summary.json)

## 模型、环境和数值回归

沿用原模型。MimicKit 固定 `a2c41528c2a34b638611f6c618e4a59f0e151179`。历史后端使用 Newton 1.6.1、Warp 1.17.0、MuJoCo-Warp 3.12.0。本次使用 Python 3.12.14、PyTorch 2.8.0+cu128、NumPy 2.5.5、SciPy 1.18.1、原生 MuJoCo 3.12.0。继承 R2 隔离环境中的依赖版本，阶段产物写到同级 `../r6/`。全过程设 `CUDA_VISIBLE_DEVICES=""`，PyTorch 在测评前后检查 CUDA 初始化状态。原生物理在 CPU 运行，软件渲染使用 Mesa。R6 进程未分配 GPU 显存。 [R2 依赖锁定](r2_g1_single_skill/requirements.lock.txt)

| 策略 | checkpoint SHA-256 | 独立文件 / SHA-256 |
| --- | --- | --- |
| R2 步行，seed42，4,194,304 交互步 | `81e0d7de6f62fd38eba67cf94357a2744bf42b2197e04ef8adce756dae973bc1` | `../r6/models/r2_actor.pt`，3,139,205 B，`11f21b9b8e4d4aef479b85009a6e2d45c41f37fe5ec453778a0103b4bdeb80e0` |
| R3 普通判别器控速，seed42，4,194,304 交互步 | `7e5e4deedf99116b752604c27522dbfde4c7cdee26bfb052ab347b4520a03314` | `../r6/models/r3_actor.pt`，3,143,301 B，`e14eb9d5fab4a3efa315c0c521614a337fe3e3019eb6cf8a1f910c0ce4aec79d` |

导出文件只含 Actor MLP 和已冻结的观测及动作归一化张量。相同输入权重重复导出逐字节一致。原版 `AMPAgent` 在 CPU 以原 Agent 配置、同样的 Gymnasium 空间和 `TEST` 模式加载完整 checkpoint，调用确定性 `_decide_action`。比较输入来自 59 回合闭环实际记录，两条推理路径读取相同的 float32 观测。单线程 i7-10700F 预热 100 次，计时 2,000 次，计入有限值检查、归一化、MLP、反归一化和动作限幅。 [导出](../scripts/r6_export_actor.py) · [独立运行器](../scripts/r6_actor.py) · [对照入口](../scripts/r6_check_actor.py)

| 策略 | 实际观测 | 批量原始 / 批量限幅 / 逐条限幅的最大误差 | CPU P50 / P95 / P99 |
| --- | ---: | ---: | ---: |
| R2 | 10,500 | 0 / 0 / 0 rad | 0.146 / 0.227 / 0.259 ms |
| R3 | 6,055 | 0 / 0 / 0 rad | 0.145 / 0.179 / 0.210 ms |

独立运行器逐条重算的目标与两个策略实际下发的全部 480,095 个关节目标分量一致。6 项 CPU 单元测试通过，覆盖输入防护、动作边界、初态抽样、支撑滑移、观测和物理控制时钟。原 Actor 与独立 Actor 的回归冻结的是相同观测上的映射。另用含非零根旋转、两种根速度和 29 关节速度的测试输入，对照原 MimicKit 编码器验证原生观测，容差为 `6e-7`。59 个实际初态也对比了相同接口，最大观测差分别为 R2 `8.49e-7`、R3 `5.60e-6`，最大差出现在脚踝相对位置分量，单位为 m。上述推理耗时低于 33.33 ms 控制周期，计时范围仅包含 Actor 本身。

## 观测、关节、归一化与控制契约

训练环境设置 `global_obs=True` 和 `root_height_obs=True`。以下为 Python 切片，含左端、不含右端。R2 和 R3 分别需要 237、238 维有限的 CPU float32 输入。 [MimicKit 原观测计算](https://github.com/xbpeng/MimicKit/blob/a2c41528c2a34b638611f6c618e4a59f0e151179/mimickit/envs/char_env.py)

| 观测索引 | 物理量与坐标系 |
| --- | --- |
| `[0]` | 世界系骨盆根原点 z，单位 m。 |
| `[1:7]` | 根旋转后的局部 +X 与 +Z，依次展开为世界系的两个 3D 向量。 |
| `[7:10]` / `[10:13]` | 骨盆刚体质心世界线速度（m/s）和世界角速度（rad/s）。 |
| `[13:193]` | 30 个非根相对关节旋转各取旋转后 +X、+Z，按角色遍历顺序展开。铰链用局部轴与当前 DOF 角度构造旋转，固定 `head_link` 槽为恒等旋转。 |
| `[193:222]` | 29 个关节角速度（rad/s），顺序与动作相同。 |
| `[222:237]` | 左踝、右踝、头、左腕、右腕的刚体原点位置减根原点位置，各自按世界轴 xyz 表示，单位 m。 |
| R3 `[237]` | 外部给定的世界 +X 目标速度（m/s）。R2 没有该维。 |

每侧腿按 `hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll`，先左后右。接下来为 `waist_yaw, waist_roll, waist_pitch`。每侧手臂按 `shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw`，先左后右。附加 `left_` / `right_` 前缀和 `_joint` 后缀即 MJCF 名称。头部槽位于腰和左臂之间，在关节旋转块里占 6 维。原生模型验证 `nq=36`（根 7 + 铰链 29）、`nv=35`（根 6 + 铰链 29）、`nu=29`。实际轴、位置范围、PD、armature 和力矩限幅按同一顺序逐项保存于评估 JSON。

观测按 checkpoint `(x − mean) / std` 标准化后夹在 `[-10, 10]`。训练端计算标准差时下限为 `1e-4`，导出使用保存的原向量，两组的归一化计数均为 4,194,304。R2 每维方差范围约 `1e-8` 至 `18.18`，R3 至 `39.64`。网络为 `237/238 → 1024 ReLU → 512 ReLU → 29`。输出层是高斯策略均值的线性层，测试采用确定性均值。这个均值乘以冻结 action std 并加 action mean。每个关节的 mean 为 0，std 为 `1.4 × max(abs(q_min), abs(q_max))`。反归一化后限在等效动作空间上下限，送出单位为 rad 的绝对目标。独立模块检查输入输出有限性。主评估的动作未触到扩展动作限幅，目标超出实际铰链限位的分量占 R2 1.28%、R3 2.30%。保留这一训练接口与物理铰链约束，目的是比较同一策略。

两个 Actor 均未输入重力投影、参考相位、历史观测或未来参考帧。初始参考相位仅生成重置状态。R5 的 DeepMimic 按未来参考帧做显式跟踪，与本次冻结 AMP 策略的运行输入不同。R6 仍使用理想全局根姿态、速度和仿真关键连杆运动学。部署时这些量需要状态估计和运动学重建，端到端控制延迟与真机安全链路仍待验证。

## 原生物理闭环与接口审计

加载原 G1 MJCF，其 SHA-256 为 `adab92061ba6d5a7f6739bc1a86090ed6139955d63ecca3e5cba95c7988ef8e0`。每 33.33 ms 从当前 `mjData` 构造观测并计算一次动作，写入 `data.ctrl` 后调用 `mj_step(..., nstep=8)`，以 240 Hz 推进刚体和接触。最后在当前积分状态做 `mj_forward`，取得对齐时间的运动学和接触指标。59 回合共 132,440 个物理步，CPU 核心闭环及监测耗时约 25.24 s，未计模型加载和写盘。按复跑命令重新准备初态、导出模型并执行三组原生评估，初态与模型二进制一致，除计时外的 690 个轨迹数组和逐回合指标一致。 [闭环实现](../scripts/r6_sim2sim.py) · [MuJoCo 仿真 API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-step)

| 审计点 | 已对齐接口与实测差异 |
| --- | --- |
| 根状态 | Newton 采用 `xyzw`，原生 MuJoCo 的自由根 `qpos` 采用 `wxyz`。MuJoCo 自由根线速度是骨盆原点的世界速度，角速度在根局部系。通过 `omega_world = R · omega_body` 和 `v_COM = v_origin + omega_world × (R · body_ipos)` 得到原观测定义，重置时做逆变换。原生骨盆 COM 相对原点为 `[0, 0, -0.07605]` m。 |
| 关节与执行器 | 原生位置伺服使用单位传动，等效 `clip(kp * (q_target − q) − kd * qdot, ±effort)`，探针对实际 `qfrc_actuator` 的最大力矩误差为 0 N·m。增益从 MJCF 的 stiffness/damping 迁入伺服，清零原被动增益以免重复。保留局部轴、armature（约 0.00361–0.02510 kg·m²）和关节摩擦损失 0.1 N·m。kp 约 14.25–99.10 N·m/rad，kd 约 0.907–6.309 N·m·s/rad，各关节的绝对力矩上限为 5 至 139 N·m，具体值见 JSON。 |
| 接触与求解 | 共用 Newton 求解器、`implicitfast`、pyramidal cone、100 次迭代、50 次线搜索、`impratio=10`，关闭 multiccd。原生单地面是 MJCF `floor`，摩擦参数为 `[1, .005, .0001]`，geom `solref=[.02,1]`、`solimp=[.9,.95,.001,.5,2]`。训练后端另加共面的 `ground_plane`（滑动摩擦 `1e-4`）。历史 `ground*` 传感器只读后者。单地面主实验读唯一地面，额外用双地面对五个 R2 固定初态复测。表中摩擦与 solref/solimp 是几何参数，接触对还受两侧参数混合和引擎实现影响。 |
| 接触采样 | 原生 `mj_forward` 刷新最终积分状态的接触。历史 Warp 使用子步积分前保存的接触约束，采样时刻最多差一个物理子步（约 4.17 ms）。Newton 会按 `update_data_interval=1` 在每个物理子步同步状态。这些差异可能改变接触判定及滚动轨迹。 |
| 质量与初态 | 原生模型总质量 36.9146 kg，项目历史 Newton 的 `../r2/runs/amp_walk_seed42_env128_to4m/eval_0000001023.log:92` 记录为约 36.185 kg。已确认数值差异，未单独定位导入、合并或质量计算路径中的来源。重置沿用历史参考片段和配对相位，不改物理参数拟合单个 seed。 |

固定基准采用 R2 `43000–43004`，留出组采用 `43100–43129`，共 35 个步行参考相位。CPU 复刻了历史 ATen CUDA Philox 的对应标量抽样，两个有独立相位记录的初态逐位匹配，五个历史固定初态的初始航向差最大 `8.69e-7°`。R3 按历史存档的动作片段与相位重建，12 个相位（6 个步行、6 个慢跑）各测试 1.0 和 1.9 m/s，初始世界 XY 与历史档案差最大 `4.77e-7 m`。CPU 和历史 GPU 原始观测的字节哈希有差别，因此用可查的相位和物理量检验配对。留出相位来自同一参考步行片段。 [初态与历史配对脚本](../scripts/r6_prepare_cases.py) · [R2 历史协议](R2_g1_single_skill.md) · [R3 历史协议](R3_speed_amp.md)

## 59 回合配对结果

每步 1/30 s，满 300 个控制步为 10 秒。R2 依据上游允许膝、踝接触的规则终止，并另看左右交替支撑与实际位移。R3 延续骨盆高度低于 0.66 m、骨盆倾角超过 50° 或非足端接地力超过 5 N 的终止规则。以相同配对 ID 比较历史 Newton 和本轮原生 MuJoCo，均值包含提前终止回合。箭头左侧为 Newton。横漂按最终世界 Y 位移绝对值取平均。 [完整指标、逐回合配对与脚本](r6_0_1_summary.json) · [汇总入口](../scripts/r6_summarize.py)

| 组别 | 跑满 / 总数 | 跌倒率 | 平均前进（m） | 平均绝对横漂（m） | 左右支撑切换次数 |
| --- | --- | --- | --- | --- | --- |
| R2 固定 | 5/5 → 5/5 | 0% → 0% | 9.20 → 8.87 | 2.52 → 2.61 | 22.60 → 22.80 |
| R2 留出 | 30/30 → 30/30 | 0% → 0% | 9.17 → 8.90 | 2.57 → 2.60 | 22.90 → 23.07 |
| R3 指令 1.0 m/s | 9/12 → 10/12 | 25.0% → 16.7% | 8.80 → 9.94 | 0.28 → 0.74 | 19.08 → 21.25 |
| R3 指令 1.9 m/s | 9/12 → 10/12 | 25.0% → 16.7% | 10.75 → 12.43 | 0.79 → 1.00 | 20.83 → 23.33 |

- **R2 步态。** 原生 35 个回合各前进 8.42–9.19 m，左右交替支撑 22–25 次，骨盆高度第 5 百分位为 0.746–0.750 m。没有测到双脚腾空。
- **控速。** 整个 10 秒的世界前速 MAE 在跌倒后的缺口以 0 m/s 补齐。1.0 m/s 档为 0.386 → 0.345 m/s，1.9 m/s 档为 0.839 → 0.682 m/s。只看存活区间分别为 0.361 → 0.358、0.508 → 0.428 m/s。R2 无速度指令，前进速度是描述值。
- **脚滑。** 可配对指标把同脚在相邻两个采样均接触时的脚踝原点水平路径累加，包含脚掌滚动和枢转。R3 1.0 和 1.9 m/s 档双脚合计为 1.082 → 1.300 m 和 1.209 → 1.415 m。R2 原 Newton 历史缺可重建的逐帧数据，原生固定和留出组分别为 1.099、1.168 m。原生还按接触法向力加权接触点切向速度，积分为 R2 固定 0.831 m、留出 0.827 m，R3 低速 1.401 m、高速 1.467 m。两种指标观测的物理点和接触口径不同。
- **跌倒与步态。** 两个指令下，原生都在慢跑初态 `46102`、`46103` 因骨盆过低在 0.40–0.53 s 终止，其中后者高速档还过度倾斜。这两个初态在历史 Newton 同样失败。`46104` 两档在原生跑满，历史 Newton 两档均提前终止。两个引擎中，每档六个步行初态都跑满。原生所有回合过了首秒后，未测到一次同时满足双脚力低于 5 N 且离地超过 1 cm 的腾空起点。高速档提高了前进速度，仍无持续慢跑所需的腾空证据。
- **接触敏感性。** 原生双面诊断 5/5 跑满，平均前进 8.851 m，平均有符号横移 −2.549 m。相对单面，首个控制步的最大根位置差约 12.3 µm、最大关节角差约 0.000481 rad。10 秒后配对前进差最高 0.307 m、横移差最高 0.229 m。地面实现能累积改变轨迹。R2 在两种地面设置中均保留稳定步行和相同的漂移方向。

相同输入上的零动作误差、观测编码对照和零伺服力矩误差支持接口正确。历史与原生 R3 在首个控制步后已出现偏差。按 24 个配对比较，根位置差最大 0.128 mm，根旋转的相对角最大 0.694°，关节差最大 0.0291 rad，后两者均出现在 `46100_jog`。R2 的漂移在原训练引擎已经存在，原生迁移后仍出现。R3 的同类初态在两个引擎都困难，且一个边界初态有可观测的引擎差异。接触采样、地面、状态同步、质量和求解路径共同存在差异。五个 R2 初态的对照隔离了原生地面表示的影响，R3 的回合差异仍无法归因到单个参数。原生结果基于两个冻结策略和各自有限的初态集合。

## 代表录像与本机工件

R3 的对照录像左右并列显示同一初态下的历史 Newton 轨迹与原生 MuJoCo CPU 轨迹。视频为离线渲染，两侧的被渲染状态均来自实际闭环。录像以 HOLD 动作的参考相位初始化，包含本仓库生成的仿真和画面标注。HOLD 由 RAI Institute 和 Boston Dynamics 发布，许可为 CC BY 4.0。G1 模型来自 Unitree Robotics 的 BSD-3-Clause 资产，此处发布仿真画面。R2 的步行参考许可继续待核，R2 录像和全部原始轨迹均为本机工件。 [HOLD 来源与署名](https://github.com/rai-opensource/hold/tree/f80b04d384d4ec8922c88deada878c88597a3cf9#research-using-hold) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [G1 资产与许可核验](R2_g1_single_skill.md#资产与动作)

| R3 普通 D 配对案例 | 两侧实测 | 录像和带时间标注的关键帧 |
| --- | --- | --- |
| `46000_walk`，步行初态，指令 1.0 m/s | 两侧都走满 10 秒 | [MP4](r6_sim2sim/media/46000_walk.mp4) · [关键帧](r6_sim2sim/media/46000_walk_frames.png) |
| `46102_jog`，慢跑初态，指令 1.9 m/s | 两侧均在 0.50 秒跌倒 | [MP4](r6_sim2sim/media/46102_jog.mp4) · [关键帧](r6_sim2sim/media/46102_jog_frames.png) |

录像的时间和接触标注来自各自轨迹。失败录像在最后一帧停留 1.5 秒，模型实际终止时刻以画面时间为准。软件渲染器实测为 Mesa `llvmpipe (LLVM 15.0.7, 256 bits)`。R2 `43000` 的 MP4 与关键帧保存在本机 `../r6/media_r2/`，其中 MP4 为 258,920 B，SHA-256 为 `205ba01a2fcfbee70adedf3ddd0374432b567bf818de71ff4139d6980e70208e`。 [媒体哈希与帧数](r6_sim2sim/media/manifest.json)

原生原始轨迹路径为 `../r6/runs/single_all/traces.npz`，大小 21,132,658 B，SHA-256 为 `ff777ecc0356c2253ff0c371b9394ed8b19056dc957cffc9ac5cdcb2b0af3643`。评估细节在同目录的 `episodes.json`，双地面诊断在 `../r6/runs/dual_fixed/`，初态与历史对照在 `../r6/{cases,newton_comparison}.json`。本地 Actor、原始轨迹、原始动作及第三方权重由原机保管。

## 复跑

从仓库根目录执行。需已有 R2/R3 的冻结权重、原始运行记录和相应动作及 G1 资产。生成目录名改为未占用的名称。Shell 环境和缓存指向 R6，原 MimicKit 与数据目录只读。

```bash
unset PYTHONPATH PYTHONHOME
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1
r6="$(realpath ../r6)"
export XDG_CACHE_HOME="$r6/cache" WARP_CACHE_PATH="$r6/cache/warp"
export CUDA_CACHE_PATH="$r6/cache/cuda" TMPDIR="$r6/tmp"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
py=../r2/mimickit-venv/bin/python
up="$(realpath ../r2/upstream/MimicKit)"
out="$r6/repro"
"$py" scripts/r6_prepare_cases.py --output-dir "$out"
"$py" scripts/r6_export_actor.py --manifest configs/r6/policies.json --output-dir "$out/models"
"$py" scripts/r6_sim2sim.py --xml "$up/data/assets/g1/g1.xml" \
  --models "$out/models" --cases "$out/cases.json" --output "$out/runs/single_fixed" --select fixed-r2
"$py" scripts/r6_sim2sim.py --xml "$up/data/assets/g1/g1.xml" \
  --models "$out/models" --cases "$out/cases.json" --output "$out/runs/single_all"
"$py" scripts/r6_sim2sim.py --xml "$up/data/assets/g1/g1.xml" \
  --models "$out/models" --cases "$out/cases.json" --output "$out/runs/dual_fixed" \
  --select fixed-r2 --floor dual
"$py" scripts/r6_check_actor.py --manifest configs/r6/policies.json --models "$out/models" \
  --upstream "$up" --r2-observations "$out/runs/single_all/traces.npz" \
  --r3-observations "$out/runs/single_all/traces.npz" --output "$out/runs/actor_check.json"
"$py" scripts/r6_summarize.py --r6-dir "$out" --output "$out/summary.json"
"$py" -m unittest discover -s scripts -p 'r6_test_*.py' -v
```

当前机器 Mesa 的软件 EGL 设备序号为 1。以下参数在已设置 CPU 环境的 shell 中执行，历史轨迹只读。

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json MUJOCO_EGL_DEVICE_ID=1
export LP_NUM_THREADS=4
media_py=../r3/data-venv/bin/python
"$media_py" scripts/r6_render.py --xml "$up/data/assets/g1/g1.xml" \
  --native "$out/runs/single_all/episodes.json" \
  --newton ../r3/runs/r3_2_speed_seed42_pelvis_4m/eval_fixed_0000001023.json \
  --output "$out/media_r3" 46102_jog 46000_walk
"$media_py" scripts/r6_render.py --xml "$up/data/assets/g1/g1.xml" \
  --native "$out/runs/single_all/episodes.json" --output "$out/media_r2" r2_43000
```

R6-2 的起点是固定当前初态和冻结策略，每次只改变一项接触参数或执行延迟，并量化横漂、终止和失效阈值。探索慢跑时可用本轮的两个共同失败相位和 `46104` 对照，将参考初态难度和持续腾空能力分开评估。部署前还需核对可观测输入、端到端延迟、控制限幅和传感器状态估计。
