# 同一帧的本征分解、深度与法线

项目根目录运行。默认清单为 [sample_list.csv](part_a/data/sample_list.csv)，每个场景 5 帧，共 50 帧。[额外验证](extra_test.csv) 使用另一个厨房、美术馆、阶梯教室的 0、50、99 帧，与主清单及原 18 帧都没有场景重叠。主清单包含早期开发用的厨房，不能把全部 50 帧称为新的独立测试。两套清单均取自 Hypersim v1 test。

## 复现流程

默认使用[多尺度 DSINE](NORMALS.md)，请先安装该模型。若要复现之前的 50 帧与 9 帧结果，请给所有 connect.py 命令加上 `--legacy`，并将下述输出路径中的 `_enhanced_direct_multi` 去掉。不同模式的几何缓存不能混用。复现增强深度几何法线请使用 --enhanced 和 _enhanced 后缀。

使用 Python 3.12。准备 Git、适合设备的 PyTorch 和 torchvision，按 [README](README.md#快速开始) 获取 upstream 与 indoor.pth。Intrinsic 依赖来自 [官方仓库](https://github.com/compphoto/Intrinsic)，首次运行需下载约 1.78 GB 的五个 stage 权重。预留约 20 GB 数据空间。

```bash
python -m pip install -r requirements-joint.txt
python verify.py
python -m unittest test_connect
python part_a/scripts/download_samples.py
python part_a/scripts/prepare_samples.py
python part_a/scripts/run_intrinsic.py --seed 42
python connect.py
python summarize_joint.py output/joint_enhanced_direct_multi
```

两个模型依次运行，先完成本征预测并退出进程，再加载深度模型。若已有同名预处理数据和 Intrinsic 数组，可从 connect.py 开始。单帧试跑时在两个推理命令后加 `--only ai_010_004_cam_00_frame0000`，汇总脚本要求完整清单。运行结果保存到 output，重复运行同一输出路径会替换相应结果和 CSV。

### 分开执行与复用

```bash
python connect.py --geometry-only --out output/geometry_enhanced_direct_multi
python connect.py --reuse-geometry output/geometry_enhanced_direct_multi --out output/joint_enhanced_direct_multi
```

第一步只运行 Retinex、深度和法线，可用 `--cloud` 导出点云。第二步查找已有 Intrinsic 预测，核对帧 ID、输入与相机后再合并。更换模型、分辨率或几何算法后须重新生成缓存。

### 在额外 9 帧上运行

```bash
python part_a/scripts/download_samples.py --manifest extra_test.csv
python part_a/scripts/prepare_samples.py --manifest extra_test.csv
python part_a/scripts/run_intrinsic.py --seed 42 --manifest extra_test.csv
python connect.py --manifest extra_test.csv --out output/joint_enhanced_direct_multi_extra
python summarize_joint.py output/joint_enhanced_direct_multi_extra --manifest extra_test.csv
```

## 下游接口

每帧保留清单中的完整 ID。联合结果在 `output/joint_enhanced_direct_multi/<sample_id>/result.npz`，指标在 scores.csv，分场景均值在 summary.csv。逐帧原始预测和真值目录不变。

```python
import numpy as np
from part_a import dip_data

sid = "ai_010_004_cam_00_frame0000"
with np.load(f"output/joint_enhanced_direct_multi/{sid}/result.npz") as p:
    shading = p["intrinsic_shading"]
    depth, normals, mask = p["depth"], p["normal"], p["valid"]
    albedo = p["intrinsic_albedo"]
# 真值只用于评价
reference = dip_data.load_sample(sid)
```

| 字段 | 含义 |
|---|---|
| rgb | 与模型共用的 input.png 按 2.2 次幂解码 |
| intrinsic_albedo / intrinsic_shading | 线性 RGB 反照率与漫反射光照，来自 albedo.npy 与 illumination.npy |
| ssr_albedo / msr_albedo | 共享亮度 Retinex 的反照率 |
| ssr_shading / msr_shading | 单通道明暗分量 |
| extrapolated | 仅增强模式提供，标记经过外推的像素 |
| depth | 轴向深度 Z，单位米。原模型上限 20 米，增强模式对超过 18 米的预测做经验外推，最多 50 米 |
| baseline / plane / normal_geometry | 中心差分、平面拟合和几何约束法线 |
| normal | 正式输出，多尺度 DSINE，OpenCV 相机系 |
| normal_mesh | 仅参考帧拓展实验输出，不作为默认光照输入 |
| valid_mask / valid | 数据集掩码、进一步排除不可靠法线的掩码 |
| K / projection | 整数索引下的近似 fx, fy, cx, cy，以及完整像素到射线的 3×3 变换 |

射线 r = projection × [u,v,1]ᵀ 已含半像素偏移，三维点为 Zr/r_z。对非标准相机拟合 r_z/Z 的局部平面，并通过逆转置恢复法线。每帧点云均与 dip_data.backproject 对照。大厅不应只用近似 K。

## 评价约定

- 深度用全范围有效真值，法线以有向角为主。normal_unsigned_deg 忽略方向，仅用于排查背面，gt_facing_fraction 为参与法线评价的真值朝向相机比例。
- 光度比较只在共同有效且真值反照率非全零的像素上进行。反照率共享一个非负尺度，光照对齐到 gt_illumination_aligned 后统一转线性亮度（0.2126、0.7152、0.0722），再以最小二乘拟合单帧尺度。保留零预测。该口径和原 18 帧的预处理、以及单独按 RGB 正值筛选的统计不同。
- 光照引导使用 intrinsic_shading。后续滤波结果请另存，避免替换原始预测。各场景抽中间帧作图，显示亮度经过缩放，所有指标均由浮点数组计算。
