# 法线朝向复测

单图方法从一张 RGB 图及相机内参推理。沿用 NORMALS.md 的 DSINE 环境。用原图和 1.25 倍图各做一次双视图预测，插值回原尺寸，先按相机射线统一朝向，再求单位化向量和。主任务仍输出 normal。运行示例为 `python run.py --multiscale-normals --out output/room_multi`。

辅助方法适用于带物体编号和相机姿态的 Hypersim 场景。每条相机轨迹额外取 8 个在评分清单之外的已标注视角，每隔 3 像素抽样法线，用视线判断是否背向相机。按实体 ID 与最接近的世界坐标轴方向分组，在轨迹上按帧编号差的高斯权重加 0.02 投票，带宽 10 帧。累计至少 100 个样本且背向票重超过 60% 时才翻转。待评帧仅给校准器提供预测法线、实体 ID、相机姿态及帧编号，待评真值只用于评分。校准需额外标注和渲染数据，属于同场景辅助实验，不能作为普通单图泛化结果。参数在复测期间调整过。

在 [正式实验](NORMALS.md)之后运行。拓展脚本按清单下载同一场景的参考法线、渲染编号和相机旋转。输出目录与正式方案分开，复用正式几何缓存。

```powershell
python download_orientation.py
python connect.py --geometry-only --manifest results/geometry143/manifest.csv --reuse-geometry output/primary143 --orientation-refs results/normals143/calibration.csv --out output/aux143
python summarize_joint.py output/aux143 --manifest results/geometry143/manifest.csv
```

多尺度校准平均有向误差 11.84°，最差帧 28.73°。ai_031_008 首帧从 20.24° 退化至 28.73°。参考视角不足、同一实体内有多个平行表面时仍会误判。[校准示例](results/normals143/compare.jpg)

normal_mesh 只用于对齐模型原始面朝向。可见面法线 normal 保留给光照处理。normal_deg 仍为原始有向角，calibrated_mesh_deg 单列辅助结果。普通照片不要使用 --orientation-refs。保持模型默认设置不变。

## [实验结果](results/normals143)

- [manifest.csv](results/geometry143/manifest.csv) 是 143 帧评分清单，[calibration.csv](results/normals143/calibration.csv) 是互不重叠的 328 帧参考清单。ai_048_008 第 0 帧仍按原长度阈值排除，仅 142 帧有法线分数。
- scores.csv 和 scenes.csv 分别为逐帧与逐场景结果。previous 为上版，low_blend 和 blend 分别为小尺寸、放大尺寸与原图融合。high 仅使用放大图。by_object 只用 3 个参考帧按实体校准。calibrated 和 cal_blend 是 8 帧辅助校准，对应上版和多尺度版。_90 为误差超过 90° 的有效像素比例，_axis 为无向角，wrong_sign 与 corrected 来自 calibrated。
- summary.csv 的 over90 和 over30 是单帧有向角均值超过相应阈值的帧数，pixel90 是帧内超过 90° 的像素比例再对帧取平均。评分时未用真值修正待测法线。每帧等权，人工检查了成功和失败案例。所有结论限定于这批开发复测样本。
