# R5-1 · G1 动作重定向和离线质量审计

2026-12-02 至 12-03，KST。仓库从 `bc08f30` 开始。新增评估数据、缓存和运行记录都在同级 `../r5/`，复用 `../r2/` 的 G1 MJCF 和 MimicKit venv 以及 `../r3/` 的数据与解析环境。

## 数据与许可

HOLD 由 RAI Institute 与 Boston Dynamics 发布，固定版本 `f80b04d384d4ec8922c88deada878c88597a3cf9`，许可为 CC BY 4.0。这里使用其已经重定向到 G1 的 29 DoF H5 作为对照和 DeepMimic 小样本。源文件、SHA-256、帧区间和按上游试次划分的训练/留出用途见配置。发布的预览包含本项目的坐标对齐或裁剪，仓库保留署名与源链接。 [HOLD 发布说明](https://github.com/rai-opensource/hold/tree/f80b04d384d4ec8922c88deada878c88597a3cf9) · [HOLD 许可](https://github.com/rai-opensource/hold/blob/f80b04d384d4ec8922c88deada878c88597a3cf9/LICENSE) · [锁定试次](../configs/r5/hold_tracking.json)

CMU Graphics Lab 原始动作数据的官方 FAQ 明确允许复制、修改和再分发。采用同一骨架的两条完整试次，从官方地址获取 ASF 和 AMC。HTTP 与 HTTPS 获取的原始文件逐字节一致，SHA-256 在质量报告中记录。LAFAN1 未进入本轮数据路径。 [CMU 许可及单位](https://mocap.cs.cmu.edu/faqs.php) · [试次与 120 Hz 标注](https://mocap.cs.cmu.edu/search.php?subjectnumber=35) · [ASF 骨架](https://mocap.cs.cmu.edu/subjects/35/35.asf) · [35_01 步行](https://mocap.cs.cmu.edu/subjects/35/35_01.amc) · [35_17 跑/慢跑](https://mocap.cs.cmu.edu/subjects/35/35_17.amc)

## 关节、单位和坐标

G1 浮动根采用米和单位四元数，关节角用弧度。HOLD H5 的根四元数是 wxyz，MimicKit 文件中写为旋转向量，运行时转换成 xyzw。H5 关节名按实际 MJCF 调整后再写入，平移及旋转一起对齐前进航向，速度按同一时间基准核对。用 MJCF 和 MimicKit 运动学断言 30 个非根姿态槽位、29 个可驱动关节。固定 `head_link` 有姿态槽位和关键连杆位置，但速度与动作无需新增一维。

## CMU 人体到 G1 重定向

读取 AMC 根平移和欧拉角。用 ASF 的骨骼局部轴和 DOF 顺序计算每帧骨向，长度按官方比例 `0.0254 / 0.45` 转米，角度从度转换。CMU 的前、左、上是 +Z、+X、+Y，换到 G1 的 +X、+Y、+Z 后用全段根位移将航向对齐到 +X。平移按两条腿的骨长比例缩放到 0.5857 倍，仍使用原时间轴。 [Acclaim 轴与自由度定义](https://graphics.cs.cmu.edu/nsp/course/cs229/info/ACCLAIMdef.html)

以两侧大腿、小腿、上臂、前臂、胸到头的骨向，以及双脚前向为目标，用 MJCF 正运动学和解析 Jacobian 做有界最小二乘。关节自由度由实际 MJCF 铰链决定，上一帧解用于热启动和平滑，未约束的旋转有中立姿态正则。根高度只有一个按脚底低分位数求出的全段常数平移。导出 `[root_xyz, root_rotvec, 29 joints]`，原始 120 Hz 和 CLAMP。两条导出都在 MimicKit CPU MotionLib 成功读取，起点、中间和终点的速度、旋转均为有限值。 [重定向入口](../scripts/r5_retarget_cmu.py) · [逐足时序、哈希和指标](r5_motion_retargeting/cmu_quality.json)

| CMU 试次 | 帧数 / 时长 | G1 前速 m/s | 硬 / 软限位越界 | 左/右支撑比例 | 左/右滑移代理 m | 左/右代理速度 m/s | 根速度最大帧间变化 m/s |
| --- | --- | ---: | --- | --- | --- | --- | ---: |
| 35_01 步行 | 358 / 2.975 s | 0.755 | 0% / 0.51% | 29.9% / 9.2% | 0.230 / 0.056 | 0.266 / 0.231 | 0.596 |
| 35_17 官方 run/jog | 167 / 1.383 s | 1.862 | 0% / 1.92% | 22.2% / 11.4% | 0.170 / 0.085 | 0.584 / 0.600 | 0.276 |

根四元数模长误差不超过 $2.3\times10^{-16}$。步行/跑动相邻根位置最大变化 1.24/1.85 cm，根旋转最大变化 0.055/0.090 rad。脚底最低约 −2.5/−5.8 mm。代理支撑左右不均，步行也有 60.9% 的双足几何离地帧。当前 IK 主要保留骨向、运动时序和可关节化姿势，下一轮如需将其用作训练数据，应先改进接触对齐和落脚，再跑闭环。 [CMU 步行关键帧](r5_motion_retargeting/media/cmu_35_01_preview.jpg) · [CMU 跑/慢跑关键帧](r5_motion_retargeting/media/cmu_35_17_preview.jpg)

## HOLD 完整轨迹和选用片段

四条完整原始试次在 CPU 上用 MuJoCo 前向运动学审计，采样率均为 **134.174 Hz**。硬限位取 G1 MJCF，允许 0.0001 rad 浮点容差。软限位诊断区间取硬范围中央 90%。越界比例分母为各试次所有帧的 29 个关节样本。每个源帧使用原始根位姿、归一化根四元数及核对顺序后的关节角。

用脚底碰撞球最低点距地 ≤2 cm 估计支撑，逐足输出半开时间区间。滑移代理沿相邻两帧均低于阈值的同一脚底球积分水平位移，选两帧都最靠近地面的球。脚底滚动、近地摆腿、拐弯和源模型与当前碰撞形状差异均会影响此量。完整试次的累计值会随长度增加，片段比较同时看速度、左右支撑切换和脚底穿透。

| 完整试次 | 帧数 / 时长 | 软限位越界 | 最低脚底 m | 交替支撑 | 左/右累计滑移代理 m | 左/右平均代理速度 m/s | 根速度最大帧间变化 m/s |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| 步行 S0 | 10,471 / 78.03 s | 2.97% | −0.029 | 92 | 17.78 / 24.71 | 1.26 / 1.35 | 0.032 |
| 步行 S1 | 9,907 / 73.83 s | 2.33% | −0.042 | 82 | 14.98 / 21.95 | 1.25 / 1.36 | 0.099 |
| 慢跑 s3 | 12,231 / 91.15 s | 1.12% | −0.051 | 219 | 41.56 / 47.78 | 2.34 / 2.64 | 0.142 |
| 慢跑 u4 | 11,070 / 82.50 s | 1.33% | −0.056 | 164 | 26.85 / 31.48 | 1.95 / 2.14 | 0.132 |

完整试次和四条选用片段的硬限位越界率均为 **0%**。全试次根四元数模长偏差最大为 $1.19 \times 10^{-5}$。根位置最大相邻帧跃迁不超过 2.31 cm，根旋转不超过 0.048 rad。根线速度与原字段的差异中位数，完整步行约 0.004–0.005 m/s，完整慢跑约 0.026–0.030 m/s。 [全部数值与逐足区间 JSON](r5_motion_retargeting/hold_quality.json)

| 跟踪片段 | 时长 s | 前向速度中位数 m/s | 双足同时高于 2 cm 的比例 | 左/右滑移代理 m | 左/右平均代理速度 m/s |
| --- | ---: | ---: | ---: | --- | --- |
| S0 `[1432,1849)` | 3.100 | 0.92 | 34.1% | 1.14 / 1.86 | 1.37 / 1.61 |
| S1 `[3136,3553)` | 3.100 | 1.08 | 39.8% | 1.29 / 1.81 | 1.61 / 1.83 |
| s3 `[11584,11907)` | 2.400 | 1.98 | 63.5% | 0.96 / 1.47 | 2.73 / 3.19 |
| u4 `[100,369)` | 1.997 | 1.95 | 63.2% | 0.81 / 0.98 | 2.32 / 3.06 |

片段通过文件、关节及加载校验，接触质量仍有局限。尤其步行样本也有大量几何离地帧，近地球速度偏高。不能把这两个量直接当真机滑动或闭环步态成功的证据。短片段适合先做同资产跟踪探针。训练要以实测交替支撑、足端力和双脚腾空周期复核。

带时间标注的静态预览通过软件 Mesa llvmpipe 渲染固定姿态。 [S0 步行](r5_motion_retargeting/media/walk_S0_normal_walk_0_preview.jpg) · [s3 慢跑](r5_motion_retargeting/media/jog_s3_jog_001_preview.jpg)

## 复现入口

从仓库根执行。CMU 读取上述三个官方文件，HOLD 读取固定哈希的历史原件，均写入新的 R5 目录。

```bash
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 ../r3/data-venv/bin/python \
  scripts/r5_audit_hold.py --output ../r5/analysis/hold_quality_repro.json
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 ../r3/data-venv/bin/python \
  scripts/r5_prepare_tracking.py --selection configs/r5/hold_tracking.json --output ../r5/tracking_repro
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ../r3/data-venv/bin/python scripts/r5_retarget_cmu.py \
  --asf ../r5/cmu_raw/35.asf --amc ../r5/cmu_raw/35_01.amc ../r5/cmu_raw/35_17.amc \
  --output ../r5/cmu_repro
```

```bash
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json GALLIUM_DRIVER=llvmpipe \
  XDG_CACHE_HOME="$(realpath ../r5)/cache" ../r3/data-venv/bin/python scripts/r5_preview_motion.py \
  --xml ../r2/upstream/MimicKit/data/assets/g1/g1.xml --output ../r5/analysis/previews_repro \
  ../r5/cmu_repro/cmu_35_01.pkl ../r5/cmu_repro/cmu_35_17.pkl \
  ../r5/tracking_repro/walk_S0_normal_walk_0.pkl ../r5/tracking_repro/jog_s3_jog_001.pkl
```

## 使用范围

R5-1 已完成转换和离线质量量化。CMU 用于重定向方法验证，R5 的 GPU 探针使用已对齐的 HOLD。脚底高度和脚滑指标描述参考运动学，闭环时另用接触力和脚底高度组合判断腾空。两类轨迹均以 CLAMP 到真实末帧结束。原始和派生动作、全量中间产物留在本机 R5 目录。 [闭环协议与部署边界](R5_2_3_motion_tracking.md)
