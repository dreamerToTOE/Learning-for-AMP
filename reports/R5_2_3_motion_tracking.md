# R5-2/R5-3 · G1 全身参考跟踪

2026-12-03，KST。**R5-2 `PARTIAL`，R5-3 正式训练 `BLOCKED_GPU_MEMORY`。** 上游镜像步行已复测。直接换用 HOLD 参考的四回合均提前跌倒。训练阶段所需的显存门禁未通过。 [结果 JSON](r5_motion_tracking/summary.json)

## R5-2 · 镜像步行复测

复核通用工件清单、镜像权重 SHA-256、G1 资产和启动前显存。用上游原始 `g1_walk.pkl` 和确定性 Actor，在 seed 43000、43001 各运行 300 个控制步。续用热缓存的记录如下。

| seed | 完成 / 明显跌倒 | 平均根位置误差 m | 根旋转 rad | 29 关节角 MAE rad | 关键连杆世界位置 m | 关键连杆相对根 m |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 43000 | 10 s / 否 | 0.108 | 0.060 | 0.036 | 0.114 | 0.023 |
| 43001 | 10 s / 否 | 0.121 | 0.065 | 0.037 | 0.128 | 0.024 |

完成率 2/2，明显跌倒 0/2。每个回合左右脚交替支撑 19 次，无实测双脚腾空。两回合平均根线速度误差约 0.173 m/s，关节速度 MAE 约 0.483 rad/s。关键连杆包含双踝、头和双手腕。原始镜像动作的再分发许可未闭合，成功录像保存在本机 `../r5/runs/mirror_walk_retry/media/`。 [输入来源](R5_0_motion_tracking_entry.md#已核验的环境和上游)

## R5-2/R5-3 · HOLD 合法轨迹上的零样本探针

同一镜像权重保持冻结，只换成 HOLD 短动作。每条轨迹从时长约 10% 的相位开始，各跑一回合。表中「训练源」和「留出源」指将来训练的预先划分，此次 PPO 更新次数为 0。四条均为独立上游试次。

| 技能 / 分组 | 试次 | 存活 s | 完成 / 明显跌倒 | 根位置 m / 旋转 rad | 关节角 MAE rad | 关键连杆世界误差 m | 足端支撑 L/R | 腾空段 / 交替支撑 |
| --- | --- | ---: | --- | --- | ---: | ---: | --- | --- |
| 步行 / 训练源 | S0 | 0.500 | 0/1 · 1/1 | 0.332 / 0.783 | 0.410 | 0.303 | 13% / 27% | 2 / 0 |
| 步行 / 留出源 | S1 | 0.533 | 0/1 · 1/1 | 0.296 / 0.477 | 0.334 | 0.316 | 75% / 0% | 1 / 0 |
| 慢跑 / 训练源 | s3 | 0.433 | 0/1 · 1/1 | 0.276 / 0.953 | 0.410 | 0.302 | 0% / 54% | 1 / 0 |
| 慢跑 / 留出源 | u4 | 0.467 | 0/1 · 1/1 | 0.321 / 0.446 | 0.500 | 0.346 | 71% / 0% | 2 / 0 |

两条慢跑尝试均出现短暂双脚离地并跌倒，足端交替支撑为 0。当前证据确认原步行权重未能在这四个 HOLD 初态下零样本跟踪。受限预算下经训练的走跑策略和留出泛化仍待实测。原四条轨迹的姿态、帧同步和足底问题另见 R5-1。 [HOLD 运动学审计](R5_1_motion_retargeting.md)

### 代表回放

下列为实际闭环失败，画面标签显示时间、根误差、两足接触和结束标记。参考来自 RAI Institute 与 Boston Dynamics 的 HOLD（CC BY 4.0），本项目对参考做了裁剪和坐标对齐，并用其驱动镜像 Actor 的零样本探针。 [参考数据及许可](R5_1_motion_retargeting.md#数据与许可)

| 案例 | MP4 和时间标注帧 |
| --- | --- |
| 步行 S1 留出源，0.53 s 跌倒 | [MP4](r5_motion_tracking/media/hold_zero_shot_walk_1.mp4) · [帧](r5_motion_tracking/media/hold_zero_shot_walk_1_frames.jpg) |
| 慢跑 u4 留出源，0.47 s 跌倒 | [MP4](r5_motion_tracking/media/hold_zero_shot_jog_3.mp4) · [帧](r5_motion_tracking/media/hold_zero_shot_jog_3_frames.jpg) |

## 资源与停止决定

| 运行 | 并行环境 | 整卡启动空闲 / 过程最低空闲 MiB | 整卡使用峰值 MiB | 耗时 | 退出 |
| --- | ---: | ---: | ---: | ---: | --- |
| 镜像第一次 | 2 | 2843 / 1962 | 5857 | 90.15 s | 124，90 s 外层超时。启动耗时较长，临近退出时已写出数据 |
| 镜像热缓存复测 | 2 | 2842 / 1858 | 5961 | 25.29 s | 0 |
| HOLD 四条零样本 | 4 | 2332 / 1877 | 5941 | 14.97 s | 0 |

采样间隔 500 ms，包括桌面及外部进程。第一次超时后只重跑一次，采用新建 R5 缓存中已加载的核。两个有效运行未见 OOM、非有限值、求解缓冲溢出或物理发散。2026-12-03 00:12:16 KST 的训练门禁快照显示 RTX 3070 8192 MiB、使用 5436 MiB、空闲 **2383 MiB**，同卡有 Isaac Sim 进程。正式训练预算维持为 0 步。所有外部进程保持由原使用者管理。 [资源和结果 JSON](r5_motion_tracking/summary.json)

## 协议

保留 MimicKit `a2c41528c2a34b638611f6c618e4a59f0e151179` 的 DeepMimic PPO、G1 29 DoF、Newton 仿真 240 Hz、位置控制 30 Hz 和既有容量补丁。参考跟踪奖励、终止判据和模型结构沿用已锁定的 G1 配置。先验证上游镜像步行权重，再检查经许可及离线审计的 HOLD 步行与慢跑。 [R5-0 版本和资产](R5_0_motion_tracking_entry.md) · [R5-1 离线审计](R5_1_motion_retargeting.md)

- **完成和跌倒分别计数。** 循环参考跑到 10 秒记 `TIME`，非循环 HOLD 轨迹真实走到参考末帧记 `SUCC`。探针超出给定步数记 `PROBE_LIMIT`。上游 `FAIL` 可由超姿态误差和非许可接触触发，物理跌倒另以任一步骨盆低于 0.55 m 或倾角大于 60° 标记。
- **逐步误差。** 在仿真控制周期结束后，逐步读取 Actor 产生的真实状态和同刻参考。根位置使用世界系欧氏误差，旋转使用最短四元数角差，29 个铰链关节记录逐关节绝对误差。关键连杆同时记录世界位置误差、消除根平移后的位置误差和姿态角差。NPZ 保留逐步结果，JSON 记录各回合均值和 P95。原配置关闭上游聚合误差日志，逐步误差由评估入口独立采集。
- **接触与腾空。** 足端取左右 ankle roll 身体的地面力范数，阈值 5 N。实测腾空同时要求两足力低于阈值和 MJCF 两侧最底碰撞球底距地超过 1 cm。参考没有测得的地面力，只报告参考碰撞球的几何离地信号。单次腾空可以出现在摔倒前，持续慢跑需有重复腾空、实际交替支撑和完整运动窗口。样本间隔约 33.33 ms，子步触地可能漏检。
- **初态分组。** HOLD 每技能的训练源与留出源属于不同的上游试次。两组以各自片段相对时间定义重置相位。只有评估配置包含留出片段。未训练的零样本测试使用相同分组作为预定用途标签。
- **硬件门禁。** 启动前记录整卡和在运行的进程。低于 5,500 MiB 时仅尝试 2–4 环境闭环探针，正式训练入口拒绝启动。探针内复查空闲显存并在资源逼近不足时停止本进程。训练以及评估出现非有限状态、OOM 或发散时结束，保留实际日志。

## 复现入口

从本仓库根运行，在 `../r5/` 存缓存、JSON、逐步 NPZ 和日志。评估已准备的权重会先检查 SHA-256。示例中的输出选用新目录。

```bash
r5=$(realpath ../r5)
r2=$(realpath ../r2)
upstream="$r2/upstream/MimicKit"
weight="$r2/assets/MimicKit/deepmimic_g1_walk_model.pt"
digest=5adec8cdbd90389f4aac981307a676a452e5cb478cab1ddddb27869e4cdaab4d

nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu --format=csv
env -u PYTHONPATH -u PYTHONHOME PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 \
  XDG_CACHE_HOME="$r5/cache" WARP_CACHE_PATH="$r5/cache/warp" CUDA_CACHE_PATH="$r5/cache/cuda" \
  "$r2/mimickit-venv/bin/python" scripts/r5_eval_tracking.py --upstream "$upstream" \
  --checkpoint "$weight" --sha256 "$digest" --seeds 43000 43001 --seconds 10 \
  --output "$r5/runs/reference_repro/baseline"
```

`--case-file` 选择明确的 motion ID、相位秒数和分组，`--env-config` 指向准备好的评估 YAML。可用 CPU 软件 Mesa 从逐步状态离线渲染。报告展示经核验的轨迹来源及其署名。

HOLD 探针使用 `--env-config ../r5/tracking/multi_eval_env.yaml --case-file ../r5/tracking/probe_cases.json --seconds 3` 替换镜像评估命令的 `--seeds ... --seconds 10`。两个有效原档在 `../r5/runs/{mirror_walk_retry,hold_zero_shot}/`，包含逐步 NPZ、seed/相位、显存 CSV、运行命令及 stdout。

```bash
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json GALLIUM_DRIVER=llvmpipe \
  XDG_CACHE_HOME="$r5/cache" ../r3/data-venv/bin/python scripts/r5_render_tracking.py \
  "$r5/runs/reference_repro/baseline.json" --xml "$upstream/data/assets/g1/g1.xml" \
  --output "$r5/runs/reference_repro/media"
```

## 部署范围

当前 Actor 使用当前机器人状态、未来 1/2/3 个控制步约 33/67/100 ms 的目标位姿，以及全局根坐标。上游测试在仿真内能直接取得这些量。独立推理需要参考序列和时间同步、可用的状态估计、相同关节映射与控制频率。R2/R3 使用的 AMP Actor 接口与本实验不同。这里验证的是 MimicKit DeepMimic 的显式参考跟踪。视频由 Newton 闭环的实际位姿在 MuJoCo 离线绘制，闭环后端仍为 Newton。 [上游观测和奖励](R5_0_motion_tracking_entry.md#跟踪任务的输入和奖励)

## 解除显存阻塞后的最小预算

CPU 已验证单动作及双动作的训练和评估 MotionLib 可加载，训练配置无留出试次。门禁满足时，先对每个模式使用 16 环境、4,096 交互步验证训练及保存。两轮 smoke 有限且稳定时，再各以 64 环境最多 524,288 步实测一个 seed42 趋势，随后按训练源和留出源分别测 4 个固定相位。先形成重复走或跑周期，再讨论更长预算。

```bash
bash scripts/r5_train_tracking.sh single ../r5/tracking ../r5/runs/single_smoke 16 4096
bash scripts/r5_train_tracking.sh multi ../r5/tracking ../r5/runs/multi_smoke 16 4096
```
