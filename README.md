# 室内场景逆渲染 | Indoor Inverse Rendering

默认从一张 RGB 图像估计深度和法线。Depth Anything V2 负责深度与点云，DSINE 在原尺寸和 1.25 倍尺寸分别对原图与水平镜像推理。联合流程还输出 Intrinsic v2 和 Retinex 的反照率与光照。无需训练。

## 正式方案 · 多尺度 DSINE

在 Hypersim 测试划分的 41 个场景、143 帧中，142 帧有符合原长度阈值的法线真值。用相同有效像素计算各帧有向角误差，再对帧等权平均。样本用于开发复测，未验证与预训练数据的重叠情况。

| 单图方法 | 平均角误差 |
|---|---:|
| 深度反算法线 | 27.52° |
| DSINE 单次预测 | 18.60° |
| 原尺寸与镜像融合 | 18.43° |
| **多尺度 DSINE（默认）** | **18.25°** |

单图模式中有 6 帧的均值仍超过 90°。最严重的失败样本见下图末行。法线统一朝向相机，可能与原网格的表面方向相反。

[安装与复现](NORMALS.md) · [联合接口](JOINT.md) · [汇总](results/normals143/summary.csv) · [逐帧数据](results/normals143/scores.csv) · [分场景结果](results/normals143/scenes.csv)

![多尺度法线及有向角误差](results/normals143/multiscale.jpg)

## 拓展实验 · 同场景朝向校准

每个场景额外使用 8 张有法线标注的参考帧，共 328 帧，还需要渲染物体编号和相机姿态。辅助有向角误差 **11.84°** 仅适用于这一额外输入条件。默认不启用，结果保存在独立的 `normal_mesh` 字段。详见[实验说明](ORIENTATION.md)、[参考清单](results/normals143/calibration.csv)和[校准对比图](results/normals143/compare.jpg)。

## 历史实验

[实验报告 PDF](results/report.pdf) · [逐帧数据](results/scores.csv) · [分场景结果](results/scenes.csv) · [六场景对比图](assets/overview.jpg)

![客厅和斜顶大厅的原始法线、优化法线与真实法线](assets/normal_results.png)

## 上一版 · 143 帧几何对比

使用 `--enhanced` 可复现上一版双视图逆深度融合。远景外推用于深度和点云，法线仍在外推前的深度上计算。旧版可用 `python run.py --legacy` 或 `python connect.py --legacy` 复现。[算法与复现步骤](GEOMETRY.md) · [联合接口](JOINT.md)

| 指标 | 旧版 | 新版 |
|---|---:|---:|
| 共同有效区域法线有向角误差 | 30.43° | 27.44° |
| 深度 RMSE | 4.482 m | 3.942 m |
| 深度 AbsRel | 0.2755 | 0.2244 |
| 法线有效覆盖率 | 98.42% | 98.18% |

Hypersim 测试划分中的 41 个场景用于开发期复测。法线有 142 帧可计算，132 帧改善，按场景均值统计为 40/41。深度有 92/143 帧改善。超过 18 米的预测会做经验外推，仍有远景误差及法线正反方向问题。

[实验汇总](results/geometry143/summary.csv) · [逐帧结果](results/geometry143/per_frame.csv) · [分场景结果](results/geometry143/scenes.csv) · [样本清单](results/geometry143/manifest.csv)

![深度与法线增强前后对比](results/geometry143/compare.jpg)

## 旧版联合实验

[联合运行说明](JOINT.md) 介绍如何在同一批输入上运行 Intrinsic v2、Retinex 和深度法线估计。默认读取 10 个场景的 50 帧清单，另提供 3 个场景的 9 帧留出清单。下方原实验使用独立的预处理和评价流程，数值应分开解读。

| Hypersim 测试子集 | 法线平均角误差（原始 → 优化） | 改善帧数 | 深度 RMSE | 反照率 SI-MSE（MSR → Intrinsic） | 光照 SI-MSE（MSR → Intrinsic） |
|---|---:|---:|---:|---:|---:|
| [10 场景 50 帧](results/joint50/summary.csv) · [图](results/joint50/preview.jpg) | 37.71° → 28.98° | 48/50 | 3.224 m | 0.10153 → 0.01554 | 0.21741 → 0.11251 |
| [另 3 场景 9 帧](results/extra9/summary.csv) · [图](results/extra9/preview.jpg) | 36.87° → 25.51° | 9/9 | 2.570 m | 0.06908 → 0.00992 | 0.65019 → 0.31533 |

各指标按帧等权平均，越低越好。法线两列比较同一深度上的几何算法，反照率与光照比较两种分解方法。主清单包含开发场景。额外 9 帧只检验同一数据集内的新场景表现。[原 18 帧回归](results/regression18.csv)的深度、法线和 Retinex 数组与存档一致。

- [主测试逐帧数据](results/joint50/scores.csv)中，餐厅 ai_023_005 的 25、50 帧有向角误差分别从 96.58°、93.76° 上升至 102.79°、95.40°。评估区域内仅 46.3%、49.7% 的真值法线朝向相机。忽略方向后为 22.29°、19.69°，此值仅用于诊断。大厅 ai_024_002 的深度 RMSE 达 15.24 m，模型输出上限为 20 m，评估保留了全部有效远景。
- [额外测试逐帧数据](results/extra9/scores.csv)中，美术馆的光照 SI-MSE 均值为 0.887，明显高于厨房和阶梯教室的 0.019 和 0.040。不同场景的光照强度范围会影响该误差。

## 原 18 帧实验结果

Hypersim v1 测试划分中选取 6 个场景，每个场景固定使用 cam_00 的第 0、45、90 帧。18 帧使用相同参数。三种方法共享预测深度与评价掩码，先计算每帧指标，再等权平均。

| 法线估计方法 | 平均角误差 ↓ | 边缘误差 ↓ | 误差低于 11.25° 的像素比例 ↑ |
|---|---:|---:|---:|
| 双边滤波与中心差分 | 34.60° | 51.53° | 29.11% |
| 多尺度平面拟合 | 27.99° | 43.56° | 37.13% |
| 平面拟合与正交软约束 | **25.84°** | **42.35°** | **49.24%** |

最终方法相对中心差分的平均角误差降低 **25.32%**。单独看正交约束，18 帧中 16 帧改善，楼梯间和斜顶大厅各有一帧退化。平均法线覆盖率为 97.48%。同一场景内视角相关，结果仅代表这组样本。

<details><summary>反照率、光照与深度</summary>

![Retinex 对比](assets/retinex_results.png)

MSR 相对 σ=50 的 SSR，反照率与光照 SI-MSE 分别下降 11.31% 和 18.12%。改用 σ=10 时降幅仅为 1.17% 和 0.04%。标量光照用于描述相对明暗。详见[尺度与掩码对照](results/audit_photo.csv)。

![深度估计对比](assets/depth_results.png)

全部有效深度的逐帧 RMSE 均值为 4.47 米，仅统计 20 米内真值时为 1.91 米。4 帧存在超过室内模型量程的区域。详见[深度和差分跨度对照](results/audit18.csv)。

</details>

## 快速开始

建议使用 Python 3.12 和独立环境。先运行无需模型的部分。

```bash
python -m pip install -r requirements.txt
python verify.py
python run.py --baseline
```

默认方案需要 CUDA、Python 3.12 和 [DSINE 源码及权重](NORMALS.md)。请先按该文档安装 DSINE。若只运行深度几何版，使用 `python run.py --enhanced`。完整推理需要安装与本机匹配的 [PyTorch 和 torchvision](https://pytorch.org/get-started/locally/)。实验环境使用 PyTorch 2.11.0 和 torchvision 0.26.0。以下命令在仓库根目录执行，需安装 Git 和 curl（Windows 可使用 curl.exe）。

```bash
git clone https://github.com/DepthAnything/Depth-Anything-V2.git upstream
git -C upstream checkout a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
curl -fL https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth -o indoor.pth
python run.py
```

默认使用 assets/room.png 及同名 JSON 内参。程序在加载权重前检查 SHA-256。处理自有图像可运行 `python run.py path/to/image.jpg --out output`。同名 JSON 的 K 依次为 fx、fy、cx、cy，单位为像素。缺省内参为近似值。要单独复现几何法线，可选 `--normals baseline`、`--normals plane`、`--normals room`。

输出目录含预览图、cloud.ply、meta.json 及 result.npz。depth 表示轴向深度（米），normal 使用右、下、前为正的相机坐标系并朝向相机，valid 是法线有效掩码。数值评价请用浮点数组。

## 复现实验

在完整推理环境运行。下载脚本需要支持 HTTP Range 的网络和 curl，只提取指定帧及真值。请预留数 GB 空间。

```bash
python fetch_transfer.py
python eval_transfer.py
python summary_transfer.py
python evaluate.py
python audit18.py
python audit_photo.py
```

逐帧消融结果写入 transfer/frames.csv，综合评价写入 handoff18/scores.csv。results/ 保留本次实验记录。

## 样本与 Intrinsic v2

数据整理和 Intrinsic v2 在 [part_a/对接文档.md](part_a/对接文档.md)。其中有 10 个测试场景、每场景 5 帧的清单，以及反照率、光照和内参的读取方式。逐帧数组不在仓库里。预览见 `part_a/results/contact_sheet.jpg`。

## 数据与引用

- [Hypersim](https://github.com/apple/ml-hypersim)，Roberts 等，ICCV 2021。示例、元数据子集及衍生图像遵循 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。处理包括图像转码、相机参数提取、预测和伪彩可视化。示例为 ai_010_004 / cam_00 / 0045。
- [Depth Anything V2 Metric](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)，使用室内 Hypersim Small 权重。该权重使用过 Hypersim，未独立核实完整训练样本列表。上游代码和权重另行下载。
- [Jobson 等，Multiscale Retinex](https://doi.org/10.1109/83.597272)。本项目实现共享亮度通道的变体。
