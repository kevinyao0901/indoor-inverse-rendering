# 免训练几何增强

在项目根目录、已有联合实验环境中运行。本页记录上一版几何实验，请显式指定 --enhanced。当前默认使用[多尺度 DSINE](NORMALS.md)。用 --legacy 复现旧版 392 单次推理。增强模式使用同一份 indoor.pth，输入短边 518，原图及水平镜像各推理一次。逆深度平均后，按原算法拟合法线。对融合深度 z 超出 18 米的部分，令 t = clip((20−z)/2, 0.001, 1)，将 z + 6(t−1−ln t) 截断到最大 50 米。这个连续外推是经验估计，无法恢复所有真实尺度。extrapolated 标识参与外推的像素，点云采用外推后的深度，法线采用外推前的表面，避免放大导数噪声。法线仍遵循可见表面朝向相机的假设。

```powershell
python run.py assets/room.png --enhanced --out output/room_enhanced
python connect.py --enhanced --geometry-only
python connect.py --enhanced
python -m unittest test_connect test_enhanced
```

联合命令需已按 JOINT.md 准备同一清单的图像及本征预测。默认输出为 output/geometry_enhanced 或 output/joint_enhanced。复用旧版缓存和生成旧版缓存时均需指定 --legacy。旧的点云和原有 59 帧本征分解结果保持不变。

## 复现实验

仓库已包含[143 帧清单](results/geometry143/manifest.csv)。已有原始 HDF5 时跳过下载。比较脚本不运行本征分解。

```powershell
python part_a/scripts/download_samples.py --manifest results/geometry143/manifest.csv
python compare_geometry.py results/geometry143/manifest.csv --out output/recheck.csv
```

- 先在 59 帧上比较尺度和外推方案，在查看 84 帧结果后将法线与外推解耦。两组都属于开发期复测，不能视为全新盲测。143 帧来自 41 个 Hypersim 测试场景。逐帧等权，几何预测只使用输入图像和相机参数。对比图是选例。
- old/new 为两版共同有效区域上的法线有向角误差，original/updated 为各自有效区域。coverage 为数据有效区域中算法输出有效法线的比例。unsigned 忽略方向，仅用于诊断。ai_048_008_cam_00_frame0000 的真值长度均约为 0.5，严格评价保留原 >0.9 阈值，法线项缺失。norm_old/norm_new 单列该帧单位化后的诊断值。
- old_rmse、fused_rmse、new_rmse 分别为原始、翻转融合、融合加外推的轴向深度均方根误差（米）。rel 为绝对相对误差。far、extended 分别是真值、增强预测超过 20 米的像素占比。near47、far37 按新增帧中是否含真值超过 20 米的像素分组。
- summary.csv 的 wins 和 scene_wins 分别为法线改善帧数、场景数，depth_wins 为深度 RMSE 改善帧数。ci_low 与 ci_high 是按场景重采样 10000 次所得法线平均改善量的 95% 区间。coupled 是早期直接用外推后深度计算法线的消融记录，最终对比脚本只运行定版流程。
- 新版 143 帧共同区域有向误差 30.43° 降至 27.44°，深度 RMSE 4.48 米降至 3.94 米。仍有 51 帧深度 RMSE 未改善，尤其不能将外推值当作准确测量。ai_013_010 有向误差从 127.17° 升至 127.84°，该场景的正反方向歧义仍然存在。
