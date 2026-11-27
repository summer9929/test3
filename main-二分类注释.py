"""DeepLabV3+ odin1 training/evaluation and the single preprocessing declaration."""

# ============ 导入依赖 ============
import argparse          # 命令行参数解析
import json              # JSON 序列化/反序列化（用于配置与元数据）
import os                # 操作系统接口（如设置环境变量）
from pathlib import Path  # 面向对象的路径处理
import random            # Python 标准随机数（用于设置随机种子）

import numpy as np       # 数值计算库
import torch             # PyTorch 深度学习框架
from torch import nn     # 神经网络模块（nn.Module、损失函数等）
from torch.utils import data   # 数据加载工具（DataLoader 等）
from tqdm import tqdm    # 进度条显示

# ============ 项目内自定义模块 ============
import network           # 网络模型定义包（modeling、backbone 等）
from network.dual_branch import DualBranchDeepLabV3Plus  # 双分支（RGB+深度）DeepLabV3+ 模型类
from network.input_fusion import expand_rgb_input, input_conv  # 输入通道扩展 / 获取首层卷积的工具函数
import utils             # 通用工具（BN 动量设置、学习率策略、FocalLoss 等）
from datasets import Odin1           # Odin1 数据集类（含类别数、类别名、ignore_index 等）
from metrics import StreamSegMetrics   # 分割评估指标（IoU、误差率等）流式统计
from utils import ext_transforms as et  # 扩展的数据变换（缩放、裁剪、归一化等）
from utils.preprocessing import PreprocessConfig, SegmentationPreprocessor  # 预处理配置与预处理流水线
from utils.seg_visualization import make_visuals, save_sample_results   # 结果可视化与保存

# ============ 全局常量与尺寸配置 ============
PROJECT_ROOT = Path(__file__).resolve().parent  # 项目根目录（本文件所在目录）
DUAL_MODEL = 'deeplabv3plus_dual_mobilenet'     # 双分支模型名称（RGB-D 融合模型）
FUSION_KEYS = ('fusion_type', 'fusion_level', 'se_reduction')  # 融合相关参数键名
# All dimensions use (height, width). Change network input size ONLY here.
# 所有尺寸统一用 (高, 宽) 表示，修改网络输入尺寸只需改这里。
ODIN1_SOURCE_SIZE_HW = (1296, 1600)   # 源图像原始尺寸（高, 宽）
ODIN1_CROP_SIZE_HW = (1088, 1280)     # 中心裁剪后的尺寸（高, 宽）
ODIN1_INPUT_SIZE_HW = (544, 640)      # 网络实际输入尺寸（高, 宽）
ODIN1_MEAN = (0.485, 0.456, 0.406)    # RGB 通道的归一化均值（ImageNet 统计值）
ODIN1_STD = (0.229, 0.224, 0.225)     # RGB 通道的归一化标准差（ImageNet 统计值）
ODIN1_DEPTH_MEAN = 2.161799           # 深度通道的均值（用于深度归一化）
ODIN1_DEPTH_STD = 2.206930            # 深度通道的标准差（用于深度归一化）


def get_preprocess_config(input_channels=4):
    # 根据输入通道数构造预处理配置对象
    # input_channels=4 表示 RGB-D（RGB + 深度），=3 表示纯 RGB
    return PreprocessConfig(ODIN1_SOURCE_SIZE_HW, ODIN1_CROP_SIZE_HW,
                            ODIN1_INPUT_SIZE_HW, ODIN1_MEAN, ODIN1_STD,
                            input_channels=input_channels, depth_mean=ODIN1_DEPTH_MEAN,
                            depth_std=ODIN1_DEPTH_STD)


def get_transforms(config=None):
    """Declare both deterministic pipelines here; predict.py uses val_transform."""
    # 在此声明训练与验证两条确定性的预处理流水线；predict.py 使用 val_transform。
    config = config or get_preprocess_config()  # 若未传入配置则使用默认配置
    # 训练预处理流水线：先中心裁剪，再做缩放/转张量/归一化
    train_transform = SegmentationPreprocessor(
        config,
        crop_transform=et.ExtCenterCrop(config.crop_size_hw),   # 中心裁剪到指定尺寸
        input_transform=et.ExtCompose([                        # 组合多个变换
            et.ExtResize(config.input_size_hw),                # 缩放到网络输入尺寸
            et.ExtToTensor(target_type='int64'),               # 转为张量，标签类型为 int64
            et.ExtNormalize(config.mean, config.std),          # 按均值/标准差归一化
        ]),
    )
    # 验证预处理流水线：与训练一致（确定性流程，无随机数据增强）
    val_transform = SegmentationPreprocessor(
        config,
        crop_transform=et.ExtCenterCrop(config.crop_size_hw),
        input_transform=et.ExtCompose([
            et.ExtResize(config.input_size_hw),
            et.ExtToTensor(target_type='int64'),
            et.ExtNormalize(config.mean, config.std),
        ]),
    )
    return train_transform, val_transform


def available_models():
    # Only advertise backbones whose implementation is present in this checkout.
    # 只列出当前代码库中已实现对应 backbone 的模型，避免暴露未实现选项。
    # 模型名后缀 -> (backbone 文件名, 所属模块名) 的映射
    modules = {'mobilenet': 'mobilenetv2', 'resnet50': 'resnet', 'resnet101': 'resnet',
               'hrnetv2_32': 'hrnetv2', 'hrnetv2_48': 'hrnetv2', 'xception': 'xception'}
    # 遍历 network.modeling 中所有以 deeplab 开头且可调用的对象
    # 仅保留其 backbone 实现文件真实存在的模型名
    return sorted(name for name, value in network.modeling.__dict__.items()
                  if name.startswith('deeplab') and callable(value)
                  and any(name.endswith('_' + suffix) and
                          (Path(network.__file__).parent / 'backbone' / (module + '.py')).is_file()
                          for suffix, module in modules.items()))


def add_fusion_arguments(parser):
    # 为双分支融合模型添加命令行参数
    parser.add_argument('--fusion_type', choices=['add', 'se_add'],
                        help='Dual model fusion (default for a new run: se_add)')
    # 融合方式：add（直接相加）或 se_add（SE 注意力后相加），新运行默认 se_add
    parser.add_argument('--fusion_level', choices=['high'], help='Dual model fusion level (default: high)')
    # 融合层级：目前仅支持 high（高层特征融合）
    parser.add_argument('--se_reduction', type=int, help='SE channel reduction (default: 16)')
    # SE 模块通道压缩倍率，默认 16


def fusion_config(opts, checkpoint=None):
    # 解析并校验融合相关参数，返回融合配置字典
    requested = {key: getattr(opts, key, None) for key in FUSION_KEYS}  # 从参数中取出融合相关值
    if opts.model != DUAL_MODEL:
        # 如果不是双分支模型，却指定了融合参数，则报错
        if any(value is not None for value in requested.values()):
            raise ValueError('Fusion options require --model %s' % DUAL_MODEL)
        return {}   # 非双分支模型返回空融合配置
    if opts.input_channels != 4:
        # 双分支模型必须使用 4 通道输入（RGB + 深度）
        raise ValueError('The dual model requires --input_channels 4')

    # 若传入的 checkpoint 属于该双分支模型，则取其保存的融合配置作为回退默认值
    saved = checkpoint if checkpoint and checkpoint.get('model') == opts.model else {}
    # 优先使用命令行指定的值，否则用 checkpoint 保存的值，最后用默认值
    mode = requested['fusion_type'] or saved.get('fusion_type', 'se_add')
    level = requested['fusion_level'] or saved.get('fusion_level', 'high')
    reduction = requested['se_reduction']
    # 双分支模型仅支持 add / se_add 两种融合方式，且融合层级必须为 high
    if mode not in ('add', 'se_add') or level != 'high':
        raise ValueError('The dual model supports add or se_add at fusion_level=high')
    if mode == 'se_add':
        # se_add 模式下需要 se_reduction（SE 通道压缩倍数）
        if reduction is None:
            # 未指定时：若 checkpoint 保存的也是 se_add 则沿用，否则取默认 16
            reduction = saved.get('se_reduction') if saved.get('fusion_type') == 'se_add' else 16
        if type(reduction) is not int or reduction <= 0:
            # se_reduction 必须是正整数
            raise ValueError('se_reduction must be a positive integer for se_add')
    elif reduction is not None:
        # add 模式不需要 se_reduction，若指定则报错
        raise ValueError('--se_reduction requires --fusion_type se_add')
    return {'fusion_type': mode, 'fusion_level': level, 'se_reduction': reduction}


def get_argparser():
    # 构建命令行参数解析器
    parser = argparse.ArgumentParser(description=__doc__)  # 用模块 docstring 作为描述
    parser.add_argument('--data_root', default=str(PROJECT_ROOT / 'odin1_binary'),
                        help='Root directory of the binary ODIN1 dataset')
    # 数据集根目录，默认项目下的 odin1_binary（二分类 ODIN1 数据集）
    parser.add_argument('--dataset', choices=['odin1'], default='odin1')
    # 数据集名称，目前仅支持 odin1
    parser.add_argument('--num_classes', type=int, choices=[Odin1.num_classes], default=Odin1.num_classes)
    # 类别数量（限定为 Odin1 数据集的类别数，即二分类）
    parser.add_argument('--model', default='deeplabv3plus_mobilenet', choices=available_models())
    # 模型选择，可选值由 available_models() 动态给出
    add_fusion_arguments(parser)   # 注册双分支融合相关参数
    parser.add_argument('--separable_conv', action='store_true')
    # 是否将分类器卷积替换为可分离卷积（轻量化）
    parser.add_argument('--output_stride', type=int, default=16, choices=[8, 16])
    # 网络输出步长（下采样倍数），影响分辨率与显存
    parser.add_argument('--test_only', action='store_true')
    # 仅测试/验证模式，不训练
    parser.add_argument('--eval_split', choices=['validation', 'testing'], default='validation',
                        help='Split evaluated with --test_only; training always validates on validation')
    # 配合 --test_only 选择验证集还是测试集；训练时始终在 validation 上验证
    parser.add_argument('--save_val_results', action='store_true')
    # 是否保存验证结果可视化图
    parser.add_argument('--results_dir', default=str(PROJECT_ROOT / 'results'))
    # 结果输出目录
    parser.add_argument('--total_itrs', type=int, default=30000)
    # 总训练迭代次数
    parser.add_argument('--lr', type=float, default=0.01)
    # 基础学习率
    parser.add_argument('--lr_policy', choices=['poly', 'step'], default='poly')
    # 学习率调整策略：poly（多项式衰减）或 step（阶梯衰减）
    parser.add_argument('--step_size', type=int, default=10000)
    # step 策略的衰减步长
    parser.add_argument('--batch_size', type=int, default=16)
    # 训练批次大小
    parser.add_argument('--val_batch_size', type=int, default=4)
    # 验证批次大小
    parser.add_argument('--num_workers', type=int, default=2)
    # DataLoader 的进程数
    parser.add_argument('--ckpt', default=None)
    # 加载的 checkpoint 路径（用于测试或继续训练）
    parser.add_argument('--input_channels', type=int, choices=[3, 4], default=4,
                        help='4: RGB-D baseline; 3: original RGB baseline')
    # 输入通道数：4 表示 RGB-D，3 表示纯 RGB
    parser.add_argument('--init_rgb_ckpt', default=None,
                        help='Initialize RGB-D from a binary ODIN1 RGB checkpoint with a fresh optimizer')
    # 从二分类 ODIN1 的 RGB 三通道 checkpoint 迁移初始化 RGB-D 模型，并从头新建优化器
    parser.add_argument('--continue_training', action='store_true')
    # 是否从 checkpoint 继续训练（恢复优化器/调度器/迭代数）
    parser.add_argument('--no_pretrained_backbone', action='store_true',
                        help='Train from scratch without downloading backbone weights')
    # 是否不使用 ImageNet 预训练 backbone，从头训练
    parser.add_argument('--loss_type', choices=['cross_entropy', 'focal_loss'], default='cross_entropy')
    # 损失函数类型：交叉熵或 Focal Loss
    parser.add_argument('--gpu_id', default='0')
    # 使用的 GPU 编号
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    # 权重衰减（L2 正则化）系数
    parser.add_argument('--random_seed', type=int, default=1)
    # 随机种子，保证可复现性
    parser.add_argument('--print_interval', type=int, default=10)
    # 每多少迭代打印一次损失
    parser.add_argument('--val_interval', type=int, default=100)
    # 每多少迭代做一次验证
    parser.add_argument('--enable_vis', action='store_true')
    # 是否启用可视化（visdom）
    parser.add_argument('--vis_port', default='13570')
    # 可视化服务端口
    parser.add_argument('--vis_env', default='odin1')
    # 可视化环境名
    parser.add_argument('--vis_num_samples', type=int, default=8)
    # 可视化样本数量
    return parser


def get_dataset(opts, config=None):
    # 根据参数创建训练/验证数据集
    config = config or get_preprocess_config(opts.input_channels)  # 使用或生成预处理配置
    train_transform, val_transform = get_transforms(config)        # 获取训练/验证预处理流水线
    keep_metadata = opts.save_val_results or opts.enable_vis        # 是否需要保留原始尺寸元数据（用于可视化）
    eval_split = opts.eval_split if opts.test_only else 'validation'  # 决定验证/测试用哪个 split
    val_dst = Odin1(opts.data_root, eval_split, val_transform, keep_metadata)  # 构建验证（或测试）集
    train_dst = None if opts.test_only else Odin1(opts.data_root, 'training', train_transform)  # 测试模式不建训练集
    return train_dst, val_dst


def build_model(opts, pretrained_backbone=False):
    # 根据参数构建模型
    num_classes = getattr(opts, 'num_classes', Odin1.num_classes)  # 取出类别数（默认 Odin1 的类别数）
    if num_classes != Odin1.num_classes:
        # ODIN1 二分类任务要求输出类别数必须与数据集定义一致
        raise ValueError('ODIN1 requires exactly %d output classes' % Odin1.num_classes)
    fusion = fusion_config(opts)  # 解析融合配置（非双分支模型为空）
    build_args = dict(num_classes=num_classes, output_stride=opts.output_stride,
                      pretrained_backbone=pretrained_backbone)   # 通用构建参数
    if fusion:
        # 双分支模型：额外传入融合参数
        model = network.modeling.deeplabv3plus_dual_mobilenet(
            **build_args, fusion_type=fusion['fusion_type'], se_reduction=fusion['se_reduction'])
        # 对 RGB 和深度两个 backbone 设置 BN 动量（更适合小 batch 训练）
        for backbone in (model.rgb_backbone, model.depth_backbone):
            utils.set_bn_momentum(backbone, momentum=0.01)
    else:
        # 单分支模型：按模型名动态实例化
        model = network.modeling.__dict__[opts.model](**build_args)
        expand_rgb_input(model, opts.input_channels)   # 将输入首层扩展到对应通道数
        utils.set_bn_momentum(model.backbone, momentum=0.01)  # 设置 backbone BN 动量
    if opts.separable_conv and 'plus' in opts.model:
        # 若指定可分离卷积且为 DeepLabV3+ 模型，则把分类器换成可分离卷积
        network.convert_to_separable_conv(model.classifier)
    return model


def checkpoint_class_metadata():
    # 返回类别相关的元数据（用于写入 checkpoint 和加载时校验）
    return {
        'num_classes': Odin1.num_classes,                       # 类别数
        'class_names': list(Odin1.class_names), 'raw_to_train_id': dict(Odin1.raw_to_train_id),  # 类别名与 ID 映射
    }


def validate_checkpoint_classes(checkpoint):
    # 校验 checkpoint 的类别元数据是否与当前 Odin1 二分类定义一致
    for key, expected in checkpoint_class_metadata().items():
        saved = checkpoint.get(key)
        if saved != expected:
            # 类别元数据不一致则报错
            raise ValueError('Checkpoint %s mismatch: saved=%r, expected=%r for binary ODIN1' %
                             (key, saved, expected))
    return Odin1.num_classes   # 校验通过后返回类别数


def checkpoint_metadata(opts, config):
    # 构造要写入 checkpoint 的元数据（用于后续加载时的一致性校验）
    metadata = {
        'dataset': 'odin1', **checkpoint_class_metadata(),  # 数据集名 + 类别元数据（类别数/类别名/映射）
        'model': opts.model, 'output_stride': opts.output_stride, # 模型名与输出步长
        'separable_conv': opts.separable_conv, 'preprocess_config': config.to_dict(),  # 可分离卷积标志与预处理配置
        'input_channels': config.input_channels,                  # 输入通道数
        'channel_order': ['R_n', 'G_n', 'B_n', 'D_n'][:config.input_channels],  # 通道顺序（4 通道时为 RGBD）
        'depth_encoding': ({'raw': 'floor(z_depth_m * 256)', 'axis': 'camera optical Z',
                            'invalid_raw': 0, 'saturated': False, 'numeric_clip': None,
                            'invalid_normalized': 0.0, 'interpolation': 'nearest',
                            'statistics': 'training valid pixels after center crop and resize'}
                           if config.input_channels == 4 else None),
        # 深度编码说明（仅 RGB-D 时记录）：原始值 = floor(z_depth_m * 256) 等
    }
    fusion = fusion_config(opts)   # 再次解析融合配置
    if fusion:
        # 双分支模型额外记录网络类型与融合参数
        metadata.update(network_type='dual_branch', **fusion)
    return metadata


def read_model_checkpoint(path):
    # 从磁盘读取并校验 checkpoint 文件
    path = Path(path).expanduser()   # 展开用户路径（如 ~）
    if not path.is_file():
        raise FileNotFoundError('Checkpoint not found: %s' % path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)  # 仅加载权重（安全模式）
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model_state'), dict):
        # 必须是含 model_state 的项目 checkpoint 字典
        raise ValueError('Expected a project checkpoint with model_state: %s' % path)
    return checkpoint


def load_checkpoint(path, model, opts, config, *, checkpoint=None):
    # 将 checkpoint 权重加载到模型，并做元数据一致性校验
    if checkpoint is None:
        checkpoint = read_model_checkpoint(path)  # 未预读则先读取
    validate_checkpoint_classes(checkpoint)       # 先校验类别元数据一致
    expected = checkpoint_metadata(opts, config)  # 根据当前参数生成期望的元数据
    # 需要逐项比对的架构相关键
    architecture_keys = ('dataset', 'model', 'output_stride', 'separable_conv', 'input_channels',
                         'channel_order', 'depth_encoding')
    if opts.model == DUAL_MODEL:
        # 双分支模型额外比对网络类型与融合参数
        architecture_keys += ('network_type', *FUSION_KEYS)
        missing = [key for key in architecture_keys if key not in checkpoint]
        if missing:
            raise ValueError('Dual checkpoint lacks required metadata: %s' % ', '.join(missing))
    for key in architecture_keys:
        # 逐键校验保存值与期望值是否一致
        if key in checkpoint and checkpoint[key] != expected[key]:
            raise ValueError('Checkpoint %s mismatch: saved=%r, requested=%r' %
                             (key, checkpoint[key], expected[key]))
    saved = checkpoint.get('preprocess_config')   # 取出保存的预处理配置
    if config.input_channels == 4:
        # RGB-D 需要完整输入元数据
        if any(key not in checkpoint for key in ('input_channels', 'channel_order', 'depth_encoding')):
            raise ValueError('RGB-D checkpoint lacks input metadata; use --init_rgb_ckpt for RGB migration')
        if saved != expected['preprocess_config']:
            # 预处理几何与深度统计必须一致
            raise ValueError('RGB-D preprocessing mismatch; use the same geometry and depth statistics')
    if saved is None:
        # checkpoint 无预处理配置，则采用 main.py 声明的配置
        print('Checkpoint lacks preprocessing metadata; using the configuration declared in main.py.')
    elif saved != expected['preprocess_config']:
        # 预处理配置与训练时不同，仅提示（不阻止加载）
        print('Preprocessing differs from training. Saved: %s; current: %s' %
              (json.dumps(saved), json.dumps(expected['preprocess_config'])))
    try:
        # 严格加载模型权重（键名和形状必须完全匹配）
        model.load_state_dict(checkpoint['model_state'], strict=True)
    except RuntimeError as error:
        # 加载失败说明 checkpoint 与所选模型不匹配
        raise ValueError('Checkpoint does not match the selected binary ODIN1 model: %s' % error) from error
    print('Loaded checkpoint: %s' % path)
    return checkpoint


def initialize_from_rgb(path, model, opts):
    """Migrate only weights; RGB optimizer/scheduler and best score are never resumed."""
    # 仅迁移权重；RGB 的优化器/调度器和最佳分数不会被恢复。
    checkpoint = read_model_checkpoint(path)   # 读取 RGB checkpoint
    validate_checkpoint_classes(checkpoint)    # 校验类别元数据一致
    dual = opts.model == DUAL_MODEL   # 是否为双分支模型
    # 期望的源模型名：双分支迁移时源模型固定为单分支 mobilenet
    source_model = 'deeplabv3plus_mobilenet' if dual else opts.model
    # 校验 RGB checkpoint 的各项关键元数据是否匹配（源必须是 3 通道 RGB）
    for key, expected in (('dataset', 'odin1'), ('model', source_model),
                          ('output_stride', opts.output_stride),
                          ('separable_conv', opts.separable_conv), ('input_channels', 3)):
        if checkpoint.get(key) != expected:
            raise ValueError('RGB checkpoint %s mismatch or missing: %r' % (key, checkpoint.get(key)))
    state = dict(checkpoint['model_state'])  # 取出模型权重状态字典
    if dual:
        # 双分支迁移：分离出 backbone 与 classifier 的权重，并去掉前缀
        rgb_state = {key.removeprefix('backbone.'): value for key, value in state.items()
                     if key.startswith('backbone.')}
        head_state = {key.removeprefix('classifier.'): value for key, value in state.items()
                      if key.startswith('classifier.')}
        try:
            # 将 RGB 权重加载到双分支模型的 RGB backbone 与共享分类头
            model.rgb_backbone.load_state_dict(rgb_state, strict=True)
            model.classifier.load_state_dict(head_state, strict=True)
        except RuntimeError as error:
            raise ValueError('RGB checkpoint does not match the dual model RGB backbone and head: %s' % error) from error
        print('Initialized dual RGB backbone and shared head from RGB checkpoint: %s' % path)
    else:
        # 单分支 RGB-D 迁移：通过输入首层融合权重方式初始化
        _initialize_front_fusion_weights(model, state, path)
    # 打印源 checkpoint 的预处理配置信息
    print('RGB source preprocessing: %s' % checkpoint.get('preprocess_config'))


def _initialize_front_fusion_weights(model, state, path):
    # 单分支 RGB->RGB-D 的权重迁移：把 RGB 三通道首层权重复制到四通道首层前 3 个通道
    name, conv = input_conv(model)   # 获取输入首层卷积的名称与模块对象
    key = name + '.weight'           # 首层权重对应的 state_dict 键名
    expected_shape = (conv.out_channels, 3, *conv.kernel_size)  # 期望的 RGB 权重形状（输出通道, 3, 高, 宽）
    # 校验源权重形状匹配、且目标模型输入为 4 通道
    if key not in state or tuple(state[key].shape) != expected_shape or conv.in_channels != 4:
        raise ValueError('RGB migration requires a matching three-channel stem and a four-channel model')
    expanded = torch.zeros_like(conv.weight, device='cpu')  # 新建全零的四通道权重张量
    expanded[:, :3].copy_(state[key])                        # 将 RGB 权重复制到前 3 个通道
    state[key] = expanded                                     # 深度通道保持为 0
    model.load_state_dict(state, strict=True)                 # 严格加载迁移后的权重
    print('Initialized from RGB checkpoint (fresh optimizer, Depth weights zero): %s' % path)


def dual_resume_config(opts, batches_per_epoch):
    # 收集双分支模型续训时用于一致性校验的运行配置
    config = {key: getattr(opts, key) for key in
              ('lr', 'lr_policy', 'total_itrs', 'weight_decay', 'loss_type', 'batch_size')}
    if opts.lr_policy == 'step':
        config['step_size'] = opts.step_size   # step 策略额外记录步长
    config['batches_per_epoch'] = batches_per_epoch   # 记录每个 epoch 的批次数
    return config


def checkpoint_filename(kind, opts, config):
    # 根据模型/融合方式/通道数等生成 checkpoint 文件名
    fusion = fusion_config(opts)
    if fusion:
        # 双分支模型：按融合方式生成后缀
        mode = fusion['fusion_type']
        suffix = '_add_high' if mode == 'add' else '_seadd_high_r%d' % fusion['se_reduction']
    else:
        # 单分支模型：4 通道加 _rgbd4 后缀，3 通道不加
        suffix = '_rgbd4' if config.input_channels == 4 else ''
    return '%s_%s_odin1%s_os%d_%dcls.pth' % (kind, opts.model, suffix, opts.output_stride, Odin1.num_classes)
    # 返回形如 best_模型名_odin1_后缀_os输出步长_类别数cls.pth 的文件名


def optimizer_groups(model, lr):
    # 构建不同学习率的分组参数，用于精细控制各部分的训练速度
    raw = model.module if isinstance(model, nn.DataParallel) else model  # 剥掉 DataParallel 包装
    if isinstance(raw, DualBranchDeepLabV3Plus):
        # 双分支模型：深度 backbone 的首层（stem）用全学习率，其余部分用 0.1 倍学习率
        depth_stem = list(raw.depth_backbone.low_level_features[0][0].parameters())  # 提取深度 stem 参数
        stem_ids = {id(param) for param in depth_stem}   # 记录 stem 参数的 id 用于去重
        groups = [
            {'name': 'rgb_backbone', 'params': list(raw.rgb_backbone.parameters()), 'lr': lr * 0.1},   # RGB backbone 0.1x
            {'name': 'depth_backbone', 'params': [param for param in raw.depth_backbone.parameters()
                                                  if id(param) not in stem_ids], 'lr': lr * 0.1},      # 深度 backbone（除 stem）0.1x
            {'name': 'depth_stem', 'params': depth_stem, 'lr': lr},                                    # 深度 stem 1x
            {'name': 'classifier', 'params': list(raw.classifier.parameters()), 'lr': lr},             # 分类头 1x
        ]
        if raw.high_fusion is not None:
            # 若存在高层融合模块，也加入 1x 学习率分组
            groups.append({'name': 'high_fusion', 'params': list(raw.high_fusion.parameters()), 'lr': lr})
        return groups

    _, stem = input_conv(raw)   # 获取单分支模型的输入首层卷积
    if stem.in_channels == 3:
        # 三通道 RGB：backbone 0.1x、分类头 1x
        return [{'params': list(raw.backbone.parameters()), 'lr': lr * 0.1},
                {'params': list(raw.classifier.parameters()), 'lr': lr}]
    # 四通道 RGB-D：stem 1x，backbone（除 stem）0.1x，分类头 1x
    stem_ids = {id(p) for p in stem.parameters()}
    return [
        {'params': [p for p in raw.backbone.parameters() if id(p) not in stem_ids], 'lr': lr * 0.1},
        {'params': list(stem.parameters()), 'lr': lr},
        {'params': list(raw.classifier.parameters()), 'lr': lr},
    ]


def validate(opts, model, loader, device, metrics, ret_samples_ids=None):
    """Metrics use network resolution; result PNGs use the retained crop resolution."""
    # 指标在网络分辨率上计算；结果 PNG 使用保留的裁剪分辨率。
    metrics.reset()          # 重置指标统计
    ret_samples = []         # 用于返回的可视化样本列表
    model.eval()             # 切换到评估模式（关闭 BN/Dropout 的随机性）
    with torch.no_grad():    # 不计算梯度，节省显存与时间
        for batch_index, batch in enumerate(tqdm(loader, desc=loader.dataset.split)):
            images, labels = batch[:2]   # 取出图像与标签
            outputs = model(images.to(device, dtype=torch.float32))  # 前向推理
            # 校验输出形状与二分类标签形状完全一致
            if outputs.shape != (labels.shape[0], Odin1.num_classes, *labels.shape[1:]):
                raise ValueError('Model output and binary ODIN1 label shape mismatch')
            preds = outputs.argmax(1).cpu().numpy()   # 取每个像素概率最大的类别作为预测
            metrics.update(labels.numpy(), preds)     # 更新指标（混淆矩阵/IoU/误差率等）
            selected = ret_samples_ids is not None and batch_index in ret_samples_ids  # 是否为需采样的 batch
            if opts.save_val_results or selected:
                # 可视化需要完整的裁剪尺寸元数据
                if len(batch) != 3:
                    raise ValueError('Full-size metadata is required for visualization')
                metadata = batch[2]
                for j, pred in enumerate(preds):
                    # 为每个样本生成可视化图（原图/预测/叠加等）
                    visuals = make_visuals(metadata['cropped_rgb'][j].numpy(), pred,
                                           loader.dataset.decode_target,
                                           metadata['cropped_target'][j].numpy())
                    sid = metadata['sample_id'][j]   # 样本 ID
                    if opts.save_val_results:
                        # 保存验证结果图到结果目录
                        save_sample_results(Path(opts.results_dir) / loader.dataset.split, sid, visuals,
                                            loader.dataset.mask_gray_values)
                    if selected and j == 0:
                        # 采样 batch 中仅保留第一个样本用于 visdom 展示
                        ret_samples.append((sid, visuals))
    return metrics.get_results(), ret_samples   # 返回指标结果与可视化样本


def report_score(score, config):
    # 打印评估分数（针对二分类 ODIN1 定制输出）
    h, w = config.input_size_hw
    print('Metric resolution WH: %dx%d' % (w, h))   # 打印指标计算分辨率
    mean_iou = score['Mean IoU']
    print('Mean IoU: %s' % (f'{mean_iou:.6f}' if np.isfinite(mean_iou) else 'N/A'))  # 平均 IoU（无效时显示 N/A）
    class_pixels = (score['Non-traversable Pixels'], score['Traversable Pixels'])    # 两类的真实像素数
    for class_id, (name, pixels) in enumerate(zip(Odin1.class_names, class_pixels)):
        # 逐类别打印 IoU 与真实像素数（不可通行 / 可通行）
        iou = score['Class IoU'][class_id]
        print('Class %d (%s) IoU: %s (%d ground-truth pixels)' % (
            class_id, name, f'{iou:.6f}' if np.isfinite(iou) else 'N/A', pixels))
    rate = score['Non-traversable Error Rate']
    # 打印不可通行区域的误差率（误判像素数 / 像素总数）
    print('Non-traversable Error Rate: %s (%d/%d pixels)' % (
        f'{rate:.6f}' if np.isfinite(rate) else 'N/A',
        score['Non-traversable Errors'], score['Non-traversable Pixels']))


def main():
    # ===== 参数解析与基础校验 =====
    parser = get_argparser()
    opts = parser.parse_args()
    dual = opts.model == DUAL_MODEL   # 是否为双分支模型
    # 校验必须为正整数的参数
    for key in ('batch_size', 'val_batch_size', 'total_itrs', 'step_size', 'print_interval', 'val_interval'):
        if getattr(opts, key) <= 0:
            parser.error('%s must be positive' % key)
    # 校验必须为非负的参数
    if opts.num_workers < 0 or opts.vis_num_samples < 0:
        parser.error('num_workers and vis_num_samples must be non-negative')
    # test_only 与 continue_training 必须提供 checkpoint
    if (opts.test_only or opts.continue_training) and not opts.ckpt:
        parser.error('--test_only and --continue_training require --ckpt')
    # init_rgb_ckpt 与 ckpt/test_only/continue_training 互斥，且必须为 4 通道
    if opts.init_rgb_ckpt and (opts.ckpt or opts.test_only or opts.continue_training or opts.input_channels != 4):
        parser.error('--init_rgb_ckpt requires a fresh four-channel training run without --ckpt')
    # 校验 RGB checkpoint 文件是否存在
    if opts.init_rgb_ckpt and not Path(opts.init_rgb_ckpt).is_file():
        parser.error('RGB checkpoint not found: %s' % opts.init_rgb_ckpt)
    # 校验主 checkpoint 文件是否存在
    if opts.ckpt and not Path(opts.ckpt).is_file():
        parser.error('Checkpoint not found: %s' % opts.ckpt)
    # 双分支 RGB 迁移时，深度 backbone 仍需 ImageNet 初始化
    if dual and opts.init_rgb_ckpt and opts.no_pretrained_backbone:
        parser.error('Dual --init_rgb_ckpt uses ImageNet initialization for the Depth backbone')
    # 训练时 batch_size 至少为 2（ASPP 的 BatchNorm 需要）
    if not opts.test_only and opts.batch_size < 2:
        parser.error('Training batch_size must be at least 2 for the existing ASPP BatchNorm')
    try:
        # 若提供了 ckpt 则先读取并校验类别元数据，同时解析融合配置
        checkpoint = read_model_checkpoint(opts.ckpt) if opts.ckpt else None
        if checkpoint is not None:
            validate_checkpoint_classes(checkpoint)
        # 将融合配置写入 opts 命名空间（vars(opts) 更新）
        vars(opts).update(fusion_config(opts, checkpoint))
    except ValueError as error:
        parser.error(str(error))

    # ===== 环境与随机种子设置 =====
    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id   # 指定可见 GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 选择设备
    torch.manual_seed(opts.random_seed)   # 设置 PyTorch 随机种子
    np.random.seed(opts.random_seed)      # 设置 NumPy 随机种子
    random.seed(opts.random_seed)         # 设置 Python 随机种子
    config = get_preprocess_config(opts.input_channels)   # 生成预处理配置
    print('Device: %s; preprocessing: %s' % (device, json.dumps(config.to_dict())))

    # ===== 可视化初始化 =====
    vis = None
    if opts.enable_vis:
        from utils.visualizer import Visualizer   # 延迟导入可视化模块
        vis = Visualizer(port=opts.vis_port, env=opts.vis_env)
        vis.vis_table('Options', vars(opts))   # 展示配置表

    # ===== 数据准备 =====
    train_dst, val_dst = get_dataset(opts, config)   # 构建训练/验证数据集
    val_loader = data.DataLoader(val_dst, batch_size=opts.val_batch_size, shuffle=False,
                                 num_workers=opts.num_workers)   # 验证集 DataLoader（不打乱）
    print('odin1 %s: %d samples' % (val_dst.split, len(val_dst)))

    # ===== 模型构建与加载 =====
    model = build_model(opts, pretrained_backbone=(
        not opts.test_only and not opts.ckpt and not opts.no_pretrained_backbone
        and (dual or not opts.init_rgb_ckpt)))
    # 是否使用预训练 backbone：训练模式、无 ckpt、未禁用预训练，且（双分支 或 非 RGB 迁移）时
    if opts.init_rgb_ckpt:
        initialize_from_rgb(opts.init_rgb_ckpt, model, opts)   # 从 RGB checkpoint 迁移初始化
    if checkpoint is not None:
        load_checkpoint(opts.ckpt, model, opts, config, checkpoint=checkpoint)   # 加载主 checkpoint
    model.to(device)   # 模型迁移到设备
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)   # 多卡时用 DataParallel 并行

    metrics = StreamSegMetrics(Odin1.num_classes)   # 实例化分割指标统计器
    sample_ids = set(range(min(opts.vis_num_samples, len(val_loader)))) if vis else None   # 采样 batch 索引

    def evaluate():
        # 执行一次验证并返回分数
        score, samples = validate(opts, model, val_loader, device, metrics, sample_ids)
        report_score(score, config)   # 打印分数
        if vis:
            # 将可视化样本上传到 visdom
            for sid, visuals in samples:
                for name in ('image', 'target_color', 'overlay'):
                    vis.vis_image('%s %s' % (sid, name), visuals[name].transpose(2, 0, 1))
        return score

    # ===== 仅测试模式 =====
    if opts.test_only:
        evaluate()   # 评估一次后直接返回
        return

    # ===== 训练数据加载器 =====
    train_loader = data.DataLoader(train_dst, batch_size=opts.batch_size, shuffle=True,
                                   num_workers=opts.num_workers, drop_last=True)   # 训练集（打乱并丢弃最后不足一个 batch 的样本）
    if len(train_loader) == 0:
        parser.error('batch_size exceeds training sample count; reduce --batch_size')   # batch 太大导致无数据
    run_config = dual_resume_config(opts, len(train_loader)) if dual else None   # 双分支续训配置

    # ===== 优化器、学习率调度器、损失函数 =====
    optimizer = torch.optim.SGD(optimizer_groups(model, opts.lr),
                                lr=opts.lr, momentum=0.9, weight_decay=opts.weight_decay)
    # SGD 优化器，使用分组学习率
    scheduler = (utils.PolyLR(optimizer, opts.total_itrs, power=0.9) if opts.lr_policy == 'poly'
                 else torch.optim.lr_scheduler.StepLR(optimizer, opts.step_size, gamma=0.1))
    # 学习率调度：poly 多项式衰减 或 step 阶梯衰减
    criterion = (utils.FocalLoss(ignore_index=Odin1.ignore_index, size_average=True)
                 if opts.loss_type == 'focal_loss' else nn.CrossEntropyLoss(ignore_index=Odin1.ignore_index))
    # 损失函数：Focal Loss 或交叉熵，忽略标签 Odin1.ignore_index（通常表示无效/忽略区域）

    cur_itrs, cur_epochs, best_score = 0, 0, float('-inf')
    # 当前迭代数、当前 epoch、最佳分数（用 -inf 初始化，使首次验证即可刷新 best）
    rgb_initialization = str(Path(opts.init_rgb_ckpt).resolve()) if opts.init_rgb_ckpt else None
    # 记录 RGB 迁移源文件绝对路径（用于 checkpoint 元数据）

    # ===== 继续训练：恢复状态 =====
    if opts.continue_training:
        # 校验 checkpoint 是否包含续训所需状态
        for key in ('optimizer_state', 'scheduler_state', 'cur_itrs', 'best_score'):
            if key not in checkpoint:
                raise ValueError('Checkpoint cannot resume training: missing %s' % key)
        # 双分支模型还需校验运行配置一致
        if dual and checkpoint.get('resume_config') != run_config:
            raise ValueError('Dual checkpoint resume_config mismatch: saved=%r, requested=%r' %
                             (checkpoint.get('resume_config'), run_config))
        optimizer.load_state_dict(checkpoint['optimizer_state'])   # 恢复优化器状态
        scheduler.load_state_dict(checkpoint['scheduler_state'])   # 恢复调度器状态
        cur_itrs, best_score = int(checkpoint['cur_itrs']), float(checkpoint['best_score'])  # 恢复迭代数与最佳分数
        cur_epochs = int(checkpoint.get('cur_epochs', 0))          # 恢复 epoch 数
        rgb_initialization = checkpoint.get('rgb_initialization')  # 恢复 RGB 初始化记录
        if cur_itrs >= opts.total_itrs:
            # 已训练到目标迭代数则直接结束
            print('Checkpoint already reached the configured %d iterations.' % opts.total_itrs)
            return
    del checkpoint   # 释放 checkpoint 变量引用（之后不再需要）
    checkpoint_dir = PROJECT_ROOT / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)   # 确保 checkpoint 目录存在

    def save_ckpt(kind):
        # 保存 checkpoint 的内部函数（kind 为 best 或 latest）
        raw_model = model.module if isinstance(model, nn.DataParallel) else model  # 剥掉 DataParallel
        payload = checkpoint_metadata(opts, config)   # 基础元数据
        # 附加训练状态与模型/优化器/调度器权重
        payload.update(cur_itrs=int(cur_itrs), cur_epochs=int(cur_epochs), best_score=float(best_score),
                       model_state=raw_model.state_dict(), optimizer_state=optimizer.state_dict(),
                       scheduler_state=scheduler.state_dict())
        if rgb_initialization:
            payload['rgb_initialization'] = rgb_initialization   # 记录 RGB 迁移来源
        if dual:
            payload['resume_config'] = run_config   # 双分支记录续训配置
        path = checkpoint_dir / checkpoint_filename(kind, opts, config)   # 生成文件名
        torch.save(payload, path)   # 保存
        print('Model saved: %s' % path)

    # ===== 训练主循环 =====
    interval_loss, interval_count = 0.0, 0   # 用于统计打印间隔内的平均损失
    while cur_itrs < opts.total_itrs:
        model.train()   # 切换到训练模式
        cur_epochs += 1 # 每个 while 迭代对应一个新 epoch
        for images, labels in train_loader:
            optimizer.zero_grad()   # 梯度清零
            # 前向计算损失
            loss = criterion(model(images.to(device, dtype=torch.float32)),
                             labels.to(device, dtype=torch.long))
            loss.backward()   # 反向传播
            optimizer.step()  # 更新参数
            scheduler.step()  # 更新学习率
            cur_itrs += 1     # 迭代计数 +1
            interval_loss += loss.item()   # 累计损失
            interval_count += 1            # 累计样本批次数
            if vis:
                vis.vis_scalar('Loss', cur_itrs, loss.item())   # 可视化损失曲线
            if cur_itrs % opts.print_interval == 0:
                # 每隔 print_interval 打印一次平均损失
                print('Epoch %d, iteration %d/%d, loss %.6f' %
                      (cur_epochs, cur_itrs, opts.total_itrs, interval_loss / interval_count))
                interval_loss, interval_count = 0.0, 0   # 重置统计
            if cur_itrs % opts.val_interval == 0 or cur_itrs == opts.total_itrs:
                # 每隔 val_interval 验证一次，并在达到目标迭代数时强制再验证一次
                score = evaluate()
                if score['Mean IoU'] > best_score:
                    # 若平均 IoU 提升则更新最佳分数并保存 best checkpoint
                    best_score = float(score['Mean IoU'])
                    save_ckpt('best')
                save_ckpt('latest')   # 每次验证后都保存 latest checkpoint
                if vis:
                    # 可视化验证指标
                    vis.vis_scalar('[Val] Mean IoU', cur_itrs, score['Mean IoU'])
                    vis.vis_table('[Val] Class IoU', score['Class IoU'])
                model.train()   # 验证后切回训练模式
            if cur_itrs >= opts.total_itrs:
                break   # 达到目标迭代数则退出


if __name__ == '__&#8203;main__':
    main()   # 作为脚本直接运行时执行 main 入口
