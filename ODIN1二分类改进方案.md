# ODIN1 可通行区域二分类改进方案

使用重新上传的 ODIN1 数据集，按像素预测**可通行**（Traversable）和**非可通行**（Non-traversable）。训练、验证和测试使用同一套黑白真值和类别编码。

## 1. 新数据集目录与标签编码

新上传的 ODIN1 数据默认位于 `odin1_binary/`，也可通过 `--data_root` 指定其他根目录。每个集合使用 `image_data/`、`dense_depth/` 和 `gt_image/`，按样本 ID 配对。划分训练、验证和测试时按采集序列或路段分组。真值图采用与原始 RGB 同尺寸的单通道 8 位灰度 PNG（Pillow 的 `L` 模式），像素值为 `0` 或 `255`。

| 真值图像素值 | 原始标注意义 | 二分类训练 ID |
|---|---|---|
| `0` | 非可通行 | `0` |
| `255` | 可通行 | `1` |

现有 `datasets/odin1.py` 在数据读取阶段先编码真值，再进行裁剪和缩放。磁盘上代表可通行的 `255` 会在这个阶段变成 `1`。此后的 `ignore_index=255` 仍用于忽略填充像素。

## 2. 二分类评估指标

用整个评估集的有效像素累计一个 `2×2` 混淆矩阵。行表示真值，列表示预测。以验证集的二分类 mIoU 选最佳权重，最终在测试集上按同一口径报告结果。

| 指标 | 计算方式 |
|---|---|
| 可通行 IoU | 类别 `1` 的预测与真值交集除以并集 |
| 非可通行 IoU | 类别 `0` 的预测与真值交集除以并集 |
| 二分类 mIoU | 两类 IoU 的均值 |
| 非可通行误判率 | 真值为 `0`、预测为 `1` 的像素数，除以真值为 `0` 的总像素数 |

误判率用混淆矩阵计算为 `M[0, 1] / (M[0, 0] + M[0, 1])`。分母为零时记为 `N/A`。如果整个评估集合缺少某一类真值，应注明类别覆盖情况，以便解释两类 IoU 和 mIoU。

在网络输入尺寸计算指标，默认宽 `640`、高 `544`。真值按现有流程同步裁剪并用最近邻缩放。混淆矩阵只累计真值 ID 为 `0` 或 `1` 的像素。

## 3. 逐文件改动

| 文件 | 二分类约定 |
|---|---|
| `datasets/odin1.py` | 定义两类名称、映射 `{0: 0, 255: 1}`、彩色叠加色及输出灰度表 `(0, 255)`。`encode_target()` 校验真值图像素值，`decode_target()` 只接受两类 ID。 |
| `main.py` | 数据集、构建模型和评估使用同一份类别定义。`--num_classes` 默认且只接受 `2`。示例通过 `--data_root` 指向新数据。 |
| `network/dual_branch.py`、`network/_deeplab.py` | 从 `build_model()` 传入 `num_classes=2`，得到 `[B, 2, H, W]` 的 logits。训练使用交叉熵或 Focal Loss，推理使用 `argmax`。RGB-D 输入指定 `--input_channels 4`。 |
| `metrics/stream_metrics.py` | 由训练入口初始化两类混淆矩阵，复用 IoU 计算。从同一个矩阵计算非可通行误判率，在 `report_score()` 输出分子和分母。 |
| `main.py` 的权重函数 | 保存并校验二分类配置，权重文件名使用 `_2cls` 后缀。新任务训练出的二分类权重可用于评估、续训或同类别迁移。类别不匹配时，加载阶段提示对应字段。 |
| `predict.py`、`utils/seg_visualization.py` | 推理核对 checkpoint 的类别配置，按二分类解码掩码并导出叠加图。`_pred_id.png` 保存索引 `0/1`，以黑白显示。若需像素值 `0/255` 的单通道图，可用 Pillow 转为 `L` 模式。 |
| `README.md`、`tests/` | 套件使用临时合成的黑白真值检查数据读取、训练与推理入口、二分类指标、权重校验和掩码导出。 |

### 命令行用法

在项目根目录运行以下命令。先把 `$odin1BinaryRoot` 换成新上传的数据目录。第一条训练标准 SE-Add 基线，第二条在测试集上报告这四项二分类指标。

```powershell
$odin1BinaryRoot = 'E:\Axiangmu\DeepLabV3Plus-Pytorch-master\odin1_binary'

& "E:\ANACONDA\envs\vmbev\python.exe" main.py `
  --data_root "$odin1BinaryRoot" `
  --model deeplabv3plus_dual_mobilenet --input_channels 4 `
  --num_classes 2 --fusion_type se_add `
  --batch_size 2 --val_batch_size 1

& "E:\ANACONDA\envs\vmbev\python.exe" main.py `
  --data_root "$odin1BinaryRoot" `
  --model deeplabv3plus_dual_mobilenet --input_channels 4 `
  --num_classes 2 --test_only --eval_split testing `
  --ckpt "checkpoints\best_deeplabv3plus_dual_mobilenet_odin1_seadd_high_r16_os16_2cls.pth"
```

训练迭代数和验证频率按实际训练集大小设定。例如 `900` 组、`batch_size=2` 时，每轮是 `450` 次迭代，设置 `--val_interval 450` 可按轮验证。

## 4. 实施顺序与验收

1. **先跑通标签和模型。** 用合成数据检查 `[0, 255]` 编成 `[0, 1]`，并检查意外的灰度值会报出对应样本。新数据上传后，再用其中一批 RGB-D 样本检查尺寸、样本配对、前向计算、损失和输出通道数。
2. **验证指标。** 用已知的二分类真值和预测核对 `2×2` 混淆矩阵、两类 IoU、mIoU 和非可通行误判率，覆盖忽略像素和误判率分母为零的情况。可复用 `test_odin1_pipeline.py` 的裁剪与评估测试结构。
3. **验证权重和导出。** 用二分类模型保存一个小型 checkpoint，通过 `main.py --test_only` 和 `predict.py` 分别读取，核对同一样本的掩码索引、黑白显示和尺寸。用与目标类别数不同的权重验证加载错误。`test_rgbd_pipeline.py` 和 `test_dual_training.py` 提供了入口级测试的结构。

标准 SE、可靠性改进 SE 和 SA-Gate 实验使用同一份新 ODIN1 二分类数据、相同的数据划分和同一个评估口径。
