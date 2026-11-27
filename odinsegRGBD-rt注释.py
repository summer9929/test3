"""
实时 ODIN1 ROS2 图像预览和 RGB-D 分割。
用你的深度话题，正确的运行命令是

python3 1121odin2-2.py --enable_inference \
  --ckpt checkpoints/best_deeplabv3plus_mobilenet_odin1_rgbd4_os16_2cls.pth \
  --depth_topic /odin1/depth_img_competetion \
  --depth_encoding meters （ --sync_slop_ms 33 时间戳在33ms内）

用下面命令查看该话题实际发布的类型和样例值： 
ros2 topic info /odin1/depth_img_competetion --verbose   # 看消息类型（sensor_msgs/Image 的 encoding 字段）
ros2 topic echo /odin1/depth_img_competetion --once      # 看 encoding 和实际数据
  meters（float32），消息编码就是 32FC1，值已是米（depth_image_ros_node.hpp:78、pointcloud_depth_converter.cpp:154；README:262 明确"no need for further convert"）                
  """

# ============ 导入依赖 ============
import argparse               # 命令行参数解析
from collections import deque  # 双端队列（用于保存最近 N 帧的耗时）
import math                   # 数学函数（校验参数是否有限值）
import threading              # 多线程（ROS 接收 / 推理 / 显示并发协调）
import time                   # 时间测量（FPS、延迟统计）

import cv2                    # OpenCV：图像处理与显示
import numpy as np            # 数值计算


RGB_TOPIC = '/odin1/image/undistorted'   # 默认订阅的 RGB 图像话题（去畸变）
PREVIEW_WH = (640, 480)                  # 预览显示尺寸（宽, 高）
TRAVERSABLE_BGR = (60, 200, 40)          # 可通行区域的 BGR 颜色（绿色）


def overlay(bgr, mask, alpha=0.45):
    # 将分割结果半透明叠加到原图上（只叠加可通行区域，即类别 1）
    valid = mask == 1                     # 找出类别 1（可通行）的像素
    tint = np.zeros_like(bgr)             # 初始化全黑的着色图层
    tint[valid] = TRAVERSABLE_BGR         # 用绿色填充可通行区域
    blended = cv2.addWeighted(bgr, 1 - alpha, tint, alpha, 0)  # 原图与着色层按 alpha 混合
    out = bgr.copy()                      # 复制原图作为底图
    out[valid] = blended[valid]           # 仅把混合结果覆盖到可通行区域
    return out


class SharedData:
    # 线程间共享数据容器：用条件变量协调 ROS 回调、推理线程、显示线程
    def __init__(self):
        self.cond = threading.Condition()  # 条件变量（线程同步）
        self.latest_rgb = None   # 最新收到的 RGB 原始消息（sensor_msgs/Image）
        self.rgb_count = 0       # 累计收到的 RGB 消息数
        self.depth_count = 0     # 累计收到的 Depth 消息数
        self.pending = None      # 待推理任务：(任务序号, rgb消息, depth消息, 入队时间)
        self.result = None       # 最新推理结果：(任务序号, 渲染图, 入队时间)
        self.job_count = 0       # 累计入队（创建）的任务总数
        self.infer_count = 0     # 累计成功完成的推理次数
        self.dropped_jobs = 0    # 累计丢弃的任务数（被覆盖/超时）
        self.invalid_stamps = 0  # 累计时间戳无效的帧对数
        self.error_count = 0     # 累计处理错误次数
        self.last_error = None   # 最近一次错误信息
        self.timings_ms = deque(maxlen=256)   # 最近 256 次耗时记录（用于统计 P95）
        self.stop = False        # 全局退出标志

    def _offer(self, rgb, depth):
        # 把一帧（RGB 或 RGB+深度）放进待推理槽；若槽里已有任务则旧任务被丢弃
        if self.pending is not None:
            self.dropped_jobs += 1        # 槽位被占用，说明推理跟不上，丢弃旧任务
        self.job_count += 1               # 任务序号 +1
        self.pending = (self.job_count, rgb, depth, time.monotonic())  # 存入新任务
        self.cond.notify()                # 唤醒推理线程

    def receive_rgb(self, msg, infer_rgb=False):
        # RGB 消息回调：保存最新帧；若需要推理（RGB-only 模式）则入队一个无深度任务
        with self.cond:
            self.latest_rgb = msg        # 更新最新 RGB 消息
            self.rgb_count += 1          # RGB 计数 +1
            if infer_rgb:
                self._offer(msg, None)   # RGB-only 推理：入队 (rgb, None)

    def receive_depth(self, msg):
        # Depth 消息回调：仅计数（实际配对由同步器完成）
        with self.cond:
            self.depth_count += 1        # Depth 计数 +1

    def receive_pair(self, rgb, depth):
        # RGB+Depth 同步对的回调：校验时间戳后入队一个完整任务
        with self.cond:
            stamps = (rgb.header.stamp, depth.header.stamp)   # 两帧的时间戳
            if any(stamp.sec == stamp.nanosec == 0 for stamp in stamps):
                self.invalid_stamps += 1    # 任一时间戳为 0 视为无效，丢弃
                return
            self._offer(rgb, depth)         # 入队 (rgb, depth) 任务


class OdinSubscriber:
    # ROS2 订阅器：根据是否需要深度，选择单话题订阅或 RGB+Depth 同步订阅
    def __init__(self, node, shared, args, segmentor):
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Image

        def qos(reliability):
            # 根据字符串生成 QoS 配置（reliable=可靠，否则尽力而为 best_effort）
            policy = (ReliabilityPolicy.RELIABLE if reliability == 'reliable'
                      else ReliabilityPolicy.BEST_EFFORT)
            return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=args.sync_queue,
                              reliability=policy)

        if segmentor is None or not segmentor.requires_depth:
            # 不需要深度（未开启推理 或 3 通道 RGB 模型）：只订阅 RGB 话题
            self.rgb = node.create_subscription(
                Image, args.rgb_topic,
                lambda msg: shared.receive_rgb(msg, infer_rgb=segmentor is not None),
                qos(args.rgb_qos))
            return

        from message_filters import ApproximateTimeSynchronizer, Subscriber, TimeSynchronizer

        # 需要深度（4 通道/双分支模型）：分别订阅 RGB 和 Depth，再做时间同步
        self.rgb = Subscriber(node, Image, args.rgb_topic, qos_profile=qos(args.rgb_qos))
        self.depth = Subscriber(node, Image, args.depth_topic, qos_profile=qos(args.depth_qos))
        self.rgb.registerCallback(shared.receive_rgb)     # RGB 回调：更新最新帧
        self.depth.registerCallback(shared.receive_depth) # Depth 回调：仅计数
        streams = (self.rgb, self.depth)
        if args.sync_slop_ms == 0:
            # 容差为 0：使用精确时间同步器（时间戳完全一致才配对）
            self.sync = TimeSynchronizer(streams, args.sync_queue)
        else:
            # 容差 > 0：使用近似时间同步器（时间戳差在容差内即配对）
            self.sync = ApproximateTimeSynchronizer(streams, args.sync_queue, args.sync_slop_ms / 1000.0)
        self.sync.registerCallback(shared.receive_pair)   # 同步对回调：入队任务


def inference_worker(shared, segmentor, bridge, args):
    # 独立推理线程：取任务 → 转图 → 推理 → 叠加 → 写回结果，并统计耗时
    max_age_s = args.max_frame_age_ms / 1000.0   # 帧最长可显示时长（秒）
    while True:
        with shared.cond:
            shared.cond.wait_for(lambda: shared.stop or shared.pending is not None)  # 等待任务或退出
            if shared.stop:
                return   # 退出
            seq, rgb_msg, depth_msg, queued_at = shared.pending   # 取出任务
            shared.pending = None   # 清空待推理槽

        started = time.monotonic()   # 推理开始时间
        if started - queued_at > max_age_s:
            # 任务在队列里等太久已过期，直接丢弃
            with shared.cond:
                shared.dropped_jobs += 1
            continue
        try:
            bgr = bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')   # ROS 消息 -> BGR 图
            depth = (bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
                     if depth_msg is not None else None)                   # 有深度消息则转换
            mask = segmentor.predict(bgr, depth, depth_encoding=args.depth_encoding)  # 模型推理
            rendered = overlay(segmentor.display_frame(bgr), mask, args.alpha)        # 叠加可视化
        except Exception as error:
            with shared.cond:
                shared.error_count += 1     # 错误计数 +1
                shared.last_error = str(error)   # 记录错误信息
            continue

        finished = time.monotonic()   # 推理结束时间
        with shared.cond:
            shared.infer_count += 1    # 成功推理计数 +1
            shared.timings_ms.append(((finished - started) * 1000, (finished - queued_at) * 1000))  # 记录耗时
            if finished - queued_at <= max_age_s:
                shared.result = (seq, rendered, queued_at)   # 未过期则作为最新结果
            else:
                shared.dropped_jobs += 1    # 过期丢弃


def get_parser():
    # 构建命令行参数解析器(运行命令中可以输入以下内容)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable_inference', action='store_true', help='不开启时只预览 RGB')
    # 是否开启语义分割；不开启则只显示 RGB 预览
    parser.add_argument('--ckpt', help='当前 ODIN1 二分类 checkpoint，自动选择模型及融合方式')
    # 模型权重路径，程序会根据 checkpoint 自动识别模型类型和融合方式
    parser.add_argument('--rgb_topic', default=RGB_TOPIC)
    # RGB 图像话题
    parser.add_argument('--depth_topic', help='与 RGB 像素对齐的 sensor_msgs/Image 深度话题')
    # 深度图像话题（仅 4 通道模型需要）
    parser.add_argument('--depth_encoding', choices=('odin1_z256', 'millimeters', 'meters'),
                        help='依次为 uint16 米×256、uint16 毫米、float32 米制 Z 深度')
    # 深度编码方式：odin1_z256（uint16 米×256）/ millimeters（uint16 毫米）/ meters（float32 米）
    parser.add_argument('--rgb_qos', choices=('reliable', 'best_effort'), default='reliable')
    # RGB 话题 QoS：reliable 可靠 / best_effort 尽力而为
    parser.add_argument('--depth_qos', choices=('reliable', 'best_effort'), default='best_effort')
    # 深度话题 QoS
    parser.add_argument('--sync_slop_ms', type=float, default=0.0, help='时间戳容差，0 为精确同步')
    # 时间同步容差（毫秒），0 表示要求时间戳完全一致
    parser.add_argument('--sync_queue', type=int, default=4, help='每路同步缓存上限')
    # 同步队列缓存上限
    parser.add_argument('--max_frame_age_ms', type=float, default=500.0,
                        help='帧对进入推理槽后可用于显示的最长时间')
    # 帧对从入队到显示的最长有效时间（毫秒），超过则丢弃
    parser.add_argument('--threads', type=int, default=2, help='PyTorch CPU 线程数')
    # PyTorch 推理线程数
    parser.add_argument('--alpha', type=float, default=0.45)
    # 分割结果叠加透明度
    return parser


def run_display(shared, segmentor, bridge, args, ros_ok):
    # 主显示线程：显示最新分割结果（或回退显示 RGB），并周期性输出 FPS/延迟统计
    max_age_s = args.max_frame_age_ms / 1000.0   # 帧最长有效时长（秒）
    last_rgb_seq = last_result_seq = 0   # 上次显示的 RGB 序号 / 结果序号
    shown_overlay = False                # 当前是否正在显示叠加结果
    last_report = time.monotonic()       # 上次统计时间
    previous_counts = np.zeros(5, dtype=np.int64)   # 上次统计的各类计数
    shown_count = 0                      # 本周期显示帧数
    window = 'Odin1 Segmentation' if segmentor else 'Odin1 RGB Live'   # 窗口标题

    while ros_ok():
        with shared.cond:
            if shared.stop:
                break   # 退出
            rgb_msg, rgb_seq, result = shared.latest_rgb, shared.rgb_count, shared.result   # 取最新状态
        now = time.monotonic()
        fresh = result is not None and now - result[2] <= max_age_s   # 结果是否仍"新鲜"（未过期）
        if fresh and result[0] != last_result_seq:
            cv2.imshow(window, result[1])       # 显示最新的分割叠加结果
            last_result_seq = result[0]         # 更新已显示结果序号
            shown_overlay = True
            shown_count += 1
        elif not fresh and rgb_msg is not None and (rgb_seq != last_rgb_seq or shown_overlay):
            # 没有新鲜结果时，回退显示原始 RGB 画面（带"等待"提示）
            try:
                bgr = bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
                if segmentor:
                    view = segmentor.display_frame(bgr)   # 与分割结果同视野的画面
                    cv2.putText(view, 'Waiting for a fresh segmentation', (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)   # 叠加等待提示文字
                else:
                    view = cv2.resize(bgr, PREVIEW_WH)    # 未开推理则直接缩放到预览尺寸
                cv2.imshow(window, view)
                shown_count += 1
            except Exception as error:
                with shared.cond:
                    shared.error_count += 1
                    shared.last_error = str(error)
            last_rgb_seq = rgb_seq       # 更新已显示 RGB 序号
            shown_overlay = False

        elapsed = now - last_report   # 距上次统计的时间
        if elapsed >= 5.0:
            # 每 5 秒打印一次性能统计
            with shared.cond:
                counts = np.array((shared.rgb_count, shared.depth_count, shared.job_count,
                                   shared.infer_count, shared.dropped_jobs))
                times = list(shared.timings_ms)   # 取出本周期耗时
                shared.timings_ms.clear()         # 清空耗时缓存
                invalid_stamps, errors, last_error = shared.invalid_stamps, shared.error_count, shared.last_error
            rgb_fps, depth_fps, job_fps, infer_fps, _ = (counts - previous_counts) / elapsed   # 各类 FPS
            print(f'RGB={rgb_fps:.2f} FPS | Depth={depth_fps:.2f} FPS | 入队={job_fps:.2f} FPS | '
                  f'推理={infer_fps:.2f} FPS | 画面={shown_count / elapsed:.2f} FPS | '
                  f'丢弃任务={counts[4] - previous_counts[4]} | 无效时间戳累计={invalid_stamps} | '
                  f'处理错误累计={errors}', flush=True)
            if times:
                p95_worker, p95_pair = np.percentile(times, 95, axis=0)   # 计算 95 分位耗时
                print(f'P95 转换+推理+叠加={p95_worker:.1f} ms | 入队至结果={p95_pair:.1f} ms', flush=True)
            if last_error:
                print(f'最近处理错误: {last_error}', flush=True)
            previous_counts, last_report, shown_count = counts, now, 0   # 重置统计周期

        if (cv2.waitKey(1) & 0xff) in (ord('q'), 27):
            break   # 按 q 或 Esc 退出
        time.sleep(0.002)   # 轻微休眠，降低主循环 CPU 占用


def main():
    # ===== 参数解析与校验 =====
    parser = get_parser()
    args = parser.parse_args()
    if args.enable_inference and not args.ckpt:
        parser.error('开启推理必须提供 --ckpt')   # 开推理但没给权重则报错
    if args.sync_queue < 1 or args.threads < 1:
        parser.error('--sync_queue 和 --threads 必须为正整数')
    if not math.isfinite(args.sync_slop_ms) or args.sync_slop_ms < 0:
        parser.error('--sync_slop_ms 必须为有限非负值')
    if not math.isfinite(args.max_frame_age_ms) or args.max_frame_age_ms <= 0:
        parser.error('--max_frame_age_ms 必须为有限正值')
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha 必须在 [0,1] 内')

    cv2.setNumThreads(1)   # OpenCV 线程数设为 1，避免与其他线程争抢 CPU

    # ===== 初始化分割器（可选）=====
    segmentor = None
    if args.enable_inference:
        import torch
        from utils.realtime_segmentation import SimpleSegmentor   # 深度感知的实时分割器

        torch.set_num_threads(args.threads)   # 设置 PyTorch CPU 线程数
        try:
            segmentor = SimpleSegmentor(args.ckpt)   # 加载模型（自动识别模型/融合方式/通道数）
            if segmentor.requires_depth and not (args.depth_topic and args.depth_encoding):
                parser.error('四通道 checkpoint 需要显式提供 --depth_topic 和 --depth_encoding')
                # 4 通道模型必须提供深度话题和深度编码
            segmentor.warmup()   # GPU 预热（若在 CUDA 上则先跑一次空推理）
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        width, height = segmentor.output_wh   # 模型输入/输出尺寸（宽, 高）
        print(f'模型={segmentor.model_name} | 融合={segmentor.fusion_type} | '
              f'设备={segmentor.device} | 输入/输出={width}×{height}', flush=True)

    # ===== ROS2 初始化 =====
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node

    shared = SharedData()      # 创建共享数据容器
    rclpy.init()               # 初始化 ROS2
    node = Node('odin_realtime_seg')   # 创建节点
    ros_thread = infer_thread = None

    def spin_ros():
        # ROS2 接收线程执行体
        try:
            rclpy.spin(node)   # 阻塞式处理 ROS2 回调
        except Exception as error:
            if rclpy.ok():
                print(f'ROS2 接收失败: {error}', flush=True)
        finally:
            with shared.cond:
                shared.stop = True          # 异常退出时置停止标志
                shared.cond.notify_all()    # 唤醒所有等待线程

    try:
        subscriber = OdinSubscriber(node, shared, args, segmentor)   # 创建订阅器（RGB 或 RGB+Depth）
        print(f'RGB 话题: {args.rgb_topic}', flush=True)
        if segmentor and segmentor.requires_depth:
            print(f'Depth 话题: {args.depth_topic} | 编码={args.depth_encoding} | '
                  f'同步容差={args.sync_slop_ms:g} ms', flush=True)

        ros_thread = threading.Thread(target=spin_ros, daemon=True)   # 创建并启动 ROS 接收线程
        ros_thread.start()
        if segmentor:
            infer_thread = threading.Thread(target=inference_worker,
                                            args=(shared, segmentor, CvBridge(), args), daemon=True)  # 创建并启动推理线程
            infer_thread.start()
        run_display(shared, segmentor, CvBridge(), args, rclpy.ok)   # 主线程进入显示循环
    finally:
        # ===== 退出清理 =====
        with shared.cond:
            shared.stop = True          # 置退出标志
            shared.cond.notify_all()    # 唤醒所有等待线程
        if rclpy.ok():
            rclpy.shutdown()            # 关闭 ROS2
        for thread in (ros_thread, infer_thread):
            if thread is not None:
                thread.join(timeout=2.0)   # 等待线程退出（最多 2 秒）
        node.destroy_node()         # 销毁 ROS 节点
        cv2.destroyAllWindows()     # 关闭所有 OpenCV 窗口


if __name__ == '__&#8203;main__':
    main()
