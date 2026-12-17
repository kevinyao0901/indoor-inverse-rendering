# 正式方案 · 多尺度 DSINE

在仓库根目录运行，先按 [README](README.md#快速开始) 配好 Python 3.12、CUDA 版 PyTorch、torchvision、深度网络和 indoor.pth。预测使用一张图及相机内参，未提供内参时 run.py 按图像尺寸近似。多尺度模式目前支持最长边不超过 1587 像素，建议使用 1024×768。

## 安装直接法线模型

在新电脑上需要 CUDA、项目依赖、geffnet、[DSINE 官方代码](https://github.com/baegwangbin/DSINE)和[预训练权重](https://huggingface.co/camenduru/DSINE)。请先查阅[上游许可](https://github.com/baegwangbin/DSINE/blob/main/LICENSE)。本实验使用单独的本地目录，不分发第三方代码和权重。仅在尚未安装时执行以下步骤。

```powershell
python -m pip install geffnet
git clone https://github.com/baegwangbin/DSINE.git output/DSINE
git -C output/DSINE checkout ef0c2afa32b4dd19cb8ca4567c652802cd92591c
curl.exe -fL https://huggingface.co/camenduru/DSINE/resolve/eb7c7991e19351cef4ead99811fc1117595b6bff/dsine.pt -o output/dsine.pt
```

## 使用与复测

```powershell
python run.py --out output/room_multi
python -m unittest discover
```

默认执行 4 次法线推理，每个尺度先融合正向与水平镜像，将高分辨率结果缩回原图，再融合两种尺度并单位化。输出 normal 是正式法线，normal_geometry 保留几何法线，掩码保持一致。非标准相机用近似针孔内参输入 DSINE，使用完整射线检查朝向。

| 参数 | 法线方法 |
|---|---|
| 无参数或 --multiscale-normals | 原尺寸和 1.25 倍的双视图融合 |
| --direct-normals | 仅原尺寸双视图 |
| --enhanced | 上一版增强深度反算法线 |
| --legacy | 最初的 392 单次深度推理 |

先安装 [联合环境](JOINT.md)，143 帧几何复测可跳过 Intrinsic 推理。默认 50 帧联合运行与完整复测使用不同清单。

```powershell
python part_a/scripts/download_samples.py --manifest results/geometry143/manifest.csv
python part_a/scripts/prepare_samples.py --manifest results/geometry143/manifest.csv
python connect.py --geometry-only --manifest results/geometry143/manifest.csv --out output/primary143
python summarize_joint.py output/primary143 --manifest results/geometry143/manifest.csv
```

[正式结果](results/normals143/summary.csv)的 blend 对应默认模式 18.25°。对比原尺寸融合下降约 0.18°。校准另见 [ORIENTATION.md](ORIENTATION.md)。下表为引入多尺度之前的消融，对应 [direct_summary.csv](results/normals143/direct_summary.csv)。

## 对照实验

143 帧沿用 results/geometry143/manifest.csv。这些样本已用于开发和复测，未核实预训练数据与全部测试场景是否重叠。以帧为单位等权平均，按场景重采样 10000 次，固定随机种子 42。法线长度阈值仍为 0.9。ai_048_008 首帧原始真值长度约 0.5，严格指标不计入，额外单位化诊断记录在 normalized_v2 和 normalized_flip 中。

| 142 帧有效样本 | 原深度法线 v2 | 单次 DSINE single | 双视图 flip |
|---|---:|---:|---:|
| 原始有向角误差 | 27.52° | 18.60° | 18.43° |
| 无向角误差 axis | 19.99° | 11.40° | 11.23° |
| 按可见面定向的有向误差 visible | 21.00° | 11.57° | 11.39° |
| 误差小于 11.25° 的像素占比 | 58.84% | 73.50% | 73.49% |
| 误差小于 30° 的像素占比 | 70.84% | 84.21% | 84.01% |

双视图先将镜像主点改为 W−1−cx，恢复预测时同时反转像素位置和法线的横向分量，然后求单位化向量和并按照相机射线定向。主要改善来自更换法线估计器，双视图对平均角误差另有约 0.17° 的改善，两个阈值指标略低于单次网络。模型没有校正远景绝对深度。两帧联合入口测试中核对了深度、掩码与本征输出不变。

## 区分表面朝向与倾斜

主指标为预测和原始单位真值的点积取反余弦。axis 仅取点积绝对值。visible 先用相机射线调整真值朝向，对所有模型做相同处理，未按预测选择真值方向。另在真值深度 3×3 邻域最大值小于最小值 1.03 倍的区域，以真实深度反投影后的中心差分叉积生成可见面法线，仅用于诊断。gt_depth_opposite 是该法线与原始标注夹角大于 90° 的比例。

两个退化样本为 ai_013_010 与 ai_048_010 的第 99 帧。前者即使用真实深度反算，仍有 79.6% 的平滑区方向相反。单张照片不能唯一确定建模时的网格绕序。若要求与原始标注完全相同的符号，需要额外的定向信息。展示中不隐藏此类失败案例。
