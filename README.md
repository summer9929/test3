# DeepLabV3+ ODIN1 二分类语义分割

项目识别农田图像中的非可通行与可通行区域。数据和指标约定见 [ODIN1 二分类改进方案](ODIN1二分类改进方案.md)，几何预处理见 [数据集方案](数据集方案.md)，RGB-D 前融合的实现见 [深度四通道改进](深度四通道改进.md)。

## 环境

示例使用 `E:\ANACONDA\envs\vmbev\python.exe`，对应 Python 3.11、PyTorch 2.5.1 和 torchvision 0.20.1。`--enable_vis` 使用 Visdom，`calibseg.py` 使用 PyYAML。在项目根目录执行命令。

## 数据结构与类别

新上传的二分类数据默认放在 `odin1_binary/`，训练和评估也可通过 `--data_root` 指定其他位置。按采集序列或路段划分训练、验证和测试。同一划分内，RGB、深度和标签按文件名配对。

```text
odin1_binary/
├── training/{image_data,gt_image,dense_depth}/
├── validation/{image_data,gt_image,dense_depth}/
└── testing/{image_data,gt_image,dense_depth}/
```

真值图使用与原始 RGB 同尺寸的单通道 8 位灰度 PNG（Pillow 的 `L` 模式）。

| 真值图像素值 | 训练 ID | 类别 | 叠加图 RGB |
| ---: | ---: | --- | --- |
| `0` | `0` | 非可通行（Non-traversable） | `(220, 50, 50)` |
| `255` | `1` | 可通行（Traversable） | `(40, 200, 60)` |

数据集读取器先将原始标签编码为 `0/1`，再进行几何变换。损失计算中的 `ignore_index=255` 仅用于编码后填充的像素。异常标签会报告文件路径和具体像素值。

RGB-D 以 `[R_n,G_n,B_n,D_n]` 顺序输入，要求提供完整的配对深度图。深度使用单通道 uint16 PNG，以 `raw / 256` 解码为以米为单位的光轴 Z。有效深度固定用 `mean=2.161799`、`std=2.206930` 标准化，无回波像素在标准化后置零。RGB 基线使用 `--input_channels 3`，只读取 RGB 与标签。

## 预处理和输出尺寸

`main.py` 统一配置原始图、裁剪、网络输入尺寸及归一化，尺寸变量按高、宽声明。当前流程为 `1600×1296 → 中心裁剪 1280×1088 → 缩放到 640×544`，这里按宽、高表示。裁剪框是 `(160, 104, 1440, 1192)`。RGB 使用双线性缩放，深度和标签使用最近邻缩放。`predict.py` 复用验证预处理。改变网络输入尺寸时修改 `ODIN1_INPUT_SIZE_HW`，可视化保存尺寸取决于 `ODIN1_CROP_SIZE_HW`。

## 训练

以下四种训练方式使用同一套二分类数据。默认模型 `deeplabv3plus_mobilenet` 使用 RGB-D 输入级前融合。RGB 基线用同一模型名和三通道输入。双分支模型可选普通 Add 或标准 SE-Add。

 **训练 122 组、验证 26 组、测试 26 组**为目标，约为 **70% / 15% / 15%**。四种模型共用同一份划分，验证集用于选最佳权重，测试集用于最终比较。

```powershell
$odin1BinaryRoot = 'E:\Axiangmu\DeepLabV3Plus-Pytorch-master\odin1_binary'
$python = 'E:\ANACONDA\envs\vmbev\python.exe'

# RGB 基线
& $python main.py --data_root "$odin1BinaryRoot" --input_channels 3 --batch_size 2 --val_batch_size 1

# RGB-D 输入级前融合
& $python main.py --data_root "$odin1BinaryRoot" --input_channels 4 --batch_size 2 --val_batch_size 1

# RGB-D 双分支 Add 和 SE-Add
& $python main.py --data_root "$odin1BinaryRoot" --model deeplabv3plus_dual_mobilenet `
  --input_channels 4 --fusion_type add --batch_size 2 --val_batch_size 1
  
& $python main.py --data_root "$odin1BinaryRoot" --model deeplabv3plus_dual_mobilenet `
  --input_channels 4 --fusion_type se_add --se_reduction 16 --batch_size 2 --val_batch_size 1
  
  '--data_root', $odin1BinaryRoot,
  '--gpu_id', '0',
  '--batch_size', '2',
  '--val_batch_size', '1',
  '--total_itrs', '4880',
  '--val_interval', '61',
  '--lr', '0.001',
  '--lr_policy', 'poly',
  '--loss_type', 'cross_entropy',
  '--random_seed', '1'
  
### 保存结果：
1、python main.py \
--data_root /root/xxx/segdataodin \
--model deeplabv3plus_mobilenet --input_channels 3 \
--test_only --eval_split validation --save_val_results \
--results_dir /root/xxx/results/rgb \
--ckpt checkpoints/best_deeplabv3plus_mobilenet_odin1_os16_2cls.pth
2、python main.py \
--data_root /root/xxx/segdataodin \
--model deeplabv3plus_mobilenet --input_channels 4 \
--test_only --eval_split validation --save_val_results \
--results_dir /root/xxx/results/rgb-d \
--ckpt checkpoints/best_deeplabv3plus_mobilenet_odin1_rgbd4_os16_2cls.pth
#3和4要修改model、input_channels、checkpoints
3、python main.py \
--data_root /root/xxx/segdataodin \
--model deeplabv3plus_dual_mobilenet --input_channels 4 \
--fusion_type add \
--test_only --eval_split validation --save_val_results \
--results_dir /root/xxx/results/rgbd-dual \
--ckpt checkpoints/best_deeplabv3plus_dual_mobilenet_odin1_add_high_os16_2cls.pth
4、python main.py \
--data_root /root/xxx/segdataodin \
--model deeplabv3plus_dual_mobilenet --input_channels 4 \
--fusion_type se_add --se_reduction 16 \
--test_only --eval_split validation --save_val_results \
--results_dir /root/xxx/results/rgbd-dualse \
--ckpt checkpoints/best_deeplabv3plus_dual_mobilenet_odin1_seadd_high_r16_os16_2cls.pth

##双卡训练（远程电脑上）
cd /root/xxx
#数据集位置：/root/xxx/segdataodin
分开两个终端训：
# 1、RGB 基线
  python main.py \
  --data_root /root/xxx/segdataodin \
  --model deeplabv3plus_mobilenet --input_channels 3 \
  --total_itrs 2400 --batch_size 4 \
  --val_interval 150 --gpu_id 0 --random_seed 1 \
  2>&1 | tee train_rgb.log
#想查看loss走向就要加上  2>&1 | tee train_rgb.log再跑
# 2、RGB-D 四通道前融合
   python main.py \
  --data_root /root/xxx/segdataodin \
  --model deeplabv3plus_mobilenet --input_channels 4 \
  --total_itrs 2400 --batch_size 4 \
  --val_interval 150 --gpu_id 1 --random_seed 1
# 3、 RGB-D 双分支 Add
  python main.py --data_root /root/xxx/segdataodin --model deeplabv3plus_dual_mobilenet --input_channels 4 --fusion_type add --total_itrs 2400 --batch_size 4 --val_interval 150 --gpu_id 0 --random_seed 1
# 4、 RGB-D 双分支 SE-Add
 python main.py --data_root /root/xxx/segdataodin --model deeplabv3plus_dual_mobilenet --input_channels 4 --fusion_type se_add --se_reduction 16 --total_itrs 2400 --batch_size 4 --val_interval 150 --gpu_id 1 --random_seed 1
```

训练使用 SGD、PolyLR 或 StepLR，分割头输出两通道 logits。`--loss_type` 可选 `cross_entropy` 或 `focal_loss`。新训练默认使用 ImageNet 骨干预训练参数。可传 `--no_pretrained_backbone` 做离线随机初始化。ASPP 含 BatchNorm，训练批大小至少为 2，且不能超过训练样本数。

如果需要按轮验证，按实际训练集大小和批大小计算每轮迭代数。例如，900 组数据、批大小 2 时使用 `--val_interval 450`。运行在配置的验证间隔和最后一次迭代执行验证。





### 权重和续训

二分类权重文件名以 `_2cls.pth` 结尾，例如 `checkpoints/best_deeplabv3plus_mobilenet_odin1_rgbd4_os16_2cls.pth`。`best` 按验证集 mIoU 选择，`latest` 保存最近的验证点。权重中还记录类别映射、模型特征、预处理配置、优化器、调度器和训练进度。

如需用本项目训练出的二分类 RGB 权重初始化 RGB-D，可在 RGB-D 新训命令末尾加 `--init_rgb_ckpt "checkpoints/best_deeplabv3plus_mobilenet_odin1_os16_2cls.pth"`。输入级前融合复制 RGB 卷积权重，并将新增深度切片置零。双分支加载 RGB 骨干与共享分割头。使用此参数会新建训练进度和优化器。

用 `--continue_training --ckpt <latest权重路径>` 恢复训练状态，并沿用原训练配置。单用 `--ckpt` 可初始化同结构模型继续微调。加载时校验类别数、类别顺序及像素映射。类别语义不兼容的权重会明确报错。

## 验证、测试与推理

以下示例评估双分支 SE-Add。将权重路径换成你实际训练的二分类权重，并指定与权重匹配的模型、输入通道、输出步长和可分离卷积设置。

```powershell
$checkpoint = 'checkpoints/best_deeplabv3plus_dual_mobilenet_odin1_seadd_high_r16_os16_2cls.pth'
& $python main.py --data_root "$odin1BinaryRoot" --model deeplabv3plus_dual_mobilenet `
  --input_channels 4 --test_only --eval_split testing --ckpt "$checkpoint" --save_val_results
  
& $python predict.py --model deeplabv3plus_dual_mobilenet --input_channels 4 `
  --input "$odin1BinaryRoot/testing/image_data" --ckpt "$checkpoint" --save_val_results_to "results/predict"
```

`--eval_split` 默认 `validation`，仅控制 `--test_only` 的评估数据。正式训练的周期验证使用 `validation`。指标在网络输入分辨率计算，默认宽 640、高 544。关键指标为两类 IoU、二分类 mIoU 和非可通行误判率。误判率是非可通行真值像素中被预测为可通行的比例，按整个评估集累加计算并报告分子、分母。分母为零时显示 `N/A`。

推理输入可为单张 RGB 图、图片目录或含 `image_data` 的单个划分目录。RGB-D 推理默认在 `image_data` 同级的 `dense_depth` 查找深度，也可用 `--depth_input` 指定配对深度文件或目录。批量结果继承相对子目录。

| 结果后缀 | 内容 | 默认宽×高 |
| --- | --- | --- |
| `_image.png` | 保留的中心裁剪原图 | 1280×1088 |
| `_pred_id.png` | 最近邻恢复的二分类预测掩码 | 1280×1088 |
| `_overlay.png` | RGB 叠加图 | 1280×1088 |
| `_target_id.png` | 评估时保存的裁剪真值掩码 | 1280×1088 |
| `_target_color.png` | 评估时保存的裁剪真值类别配色图 | 1280×1088 |
| `_depth.png` | `main.py --save_val_results` 在 RGB-D 模式下保存的中心裁剪深度图，保留 16 位原始深度值 | 1280×1088 |

`_pred_id.png` 和 `_target_id.png` 以带调色板的 PNG（模式 `P`）保存索引 `0/1`，查看器按黑白显示。需要读出 `0/255` 灰度时，使用 Pillow 的 `convert('L')`。叠加图按 `0.6 × 裁剪 RGB + 0.4 × 类别颜色` 逐像素计算，取整后以 uint8 保存。关闭保存选项时仍可评估或推理。

## 派生相机标定

需要相机几何时，传入新数据对应的原始标定文件，生成当前裁剪尺寸和网络输入尺寸的派生标定。

```powershell
& $python calibseg.py --calib "$odin1BinaryRoot/calib.yaml"
```

裁剪使主点减去 left 和 top。按整数像素中心与 Pillow 缩放约定，缩放后的主点为 `(u_crop + 0.5) * sx - 0.5`、`(v_crop + 0.5) * sy - 0.5`。A11、A12 乘 sx，A22 乘 sy。畸变参数和 Tcl_0 保持原值，原标定误差统计作为溯源信息。改变输入尺寸后可重新生成对应的派生标定。

## 验证方法

```powershell
& $python -B -m unittest discover -s tests -v
```

测试使用临时创建的二分类真值和 RGB-D 数据，核对标签编码、几何对齐、掩码导出、模型前向、训练和续训、权重校验及验证与推理的结果一致性。正式精度使用实际训练权重和新数据的独立测试集评估。

### 上传 Git 仓库

```powershell
cd "E:\Axiangmu\DeepLabV3Plus-Pytorch-master"
git pull
git status
git add -A
git diff --cached --stat
git commit -m "简要描述这次修改"
git push
```

提交前用 `git diff --cached --stat` 确认待上传文件。运行 `git pull` 或 `git push` 时，保持本机代理开启。
