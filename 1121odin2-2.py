"""实时 ODIN1 ROS2 图像预览和 RGB-D 分割。"""

import argparse
from collections import deque
import math
import threading
import time

import cv2
import numpy as np


RGB_TOPIC = '/odin1/image/undistorted'
PREVIEW_WH = (640, 480)
TRAVERSABLE_BGR = (60, 200, 40)


def overlay(bgr, mask, alpha=0.45):
    valid = mask == 1
    tint = np.zeros_like(bgr)
    tint[valid] = TRAVERSABLE_BGR
    blended = cv2.addWeighted(bgr, 1 - alpha, tint, alpha, 0)
    out = bgr.copy()
    out[valid] = blended[valid]
    return out


class SharedData:
    def __init__(self):
        self.cond = threading.Condition()
        self.latest_rgb = None
        self.rgb_count = 0
        self.depth_count = 0
        self.pending = None
        self.result = None
        self.job_count = 0
        self.infer_count = 0
        self.dropped_jobs = 0
        self.invalid_stamps = 0
        self.error_count = 0
        self.last_error = None
        self.timings_ms = deque(maxlen=256)
        self.stop = False

    def _offer(self, rgb, depth):
        if self.pending is not None:
            self.dropped_jobs += 1
        self.job_count += 1
        self.pending = (self.job_count, rgb, depth, time.monotonic())
        self.cond.notify()

    def receive_rgb(self, msg, infer_rgb=False):
        with self.cond:
            self.latest_rgb = msg
            self.rgb_count += 1
            if infer_rgb:
                self._offer(msg, None)

    def receive_depth(self, msg):
        with self.cond:
            self.depth_count += 1

    def receive_pair(self, rgb, depth):
        with self.cond:
            stamps = (rgb.header.stamp, depth.header.stamp)
            if any(stamp.sec == stamp.nanosec == 0 for stamp in stamps):
                self.invalid_stamps += 1
                return
            self._offer(rgb, depth)


class OdinSubscriber:
    def __init__(self, node, shared, args, segmentor):
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Image

        def qos(reliability):
            policy = (ReliabilityPolicy.RELIABLE if reliability == 'reliable'
                      else ReliabilityPolicy.BEST_EFFORT)
            return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=args.sync_queue,
                              reliability=policy)

        if segmentor is None or not segmentor.requires_depth:
            self.rgb = node.create_subscription(
                Image, args.rgb_topic,
                lambda msg: shared.receive_rgb(msg, infer_rgb=segmentor is not None),
                qos(args.rgb_qos))
            return

        from message_filters import ApproximateTimeSynchronizer, Subscriber, TimeSynchronizer

        self.rgb = Subscriber(node, Image, args.rgb_topic, qos_profile=qos(args.rgb_qos))
        self.depth = Subscriber(node, Image, args.depth_topic, qos_profile=qos(args.depth_qos))
        self.rgb.registerCallback(shared.receive_rgb)
        self.depth.registerCallback(shared.receive_depth)
        streams = (self.rgb, self.depth)
        if args.sync_slop_ms == 0:
            self.sync = TimeSynchronizer(streams, args.sync_queue)
        else:
            self.sync = ApproximateTimeSynchronizer(streams, args.sync_queue, args.sync_slop_ms / 1000.0)
        self.sync.registerCallback(shared.receive_pair)


def inference_worker(shared, segmentor, bridge, args):
    max_age_s = args.max_frame_age_ms / 1000.0
    while True:
        with shared.cond:
            shared.cond.wait_for(lambda: shared.stop or shared.pending is not None)
            if shared.stop:
                return
            seq, rgb_msg, depth_msg, queued_at = shared.pending
            shared.pending = None

        started = time.monotonic()
        if started - queued_at > max_age_s:
            with shared.cond:
                shared.dropped_jobs += 1
            continue
        try:
            bgr = bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            depth = (bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
                     if depth_msg is not None else None)
            mask = segmentor.predict(bgr, depth, depth_encoding=args.depth_encoding)
            rendered = overlay(segmentor.display_frame(bgr), mask, args.alpha)
        except Exception as error:
            with shared.cond:
                shared.error_count += 1
                shared.last_error = str(error)
            continue

        finished = time.monotonic()
        with shared.cond:
            shared.infer_count += 1
            shared.timings_ms.append(((finished - started) * 1000, (finished - queued_at) * 1000))
            if finished - queued_at <= max_age_s:
                shared.result = (seq, rendered, queued_at)
            else:
                shared.dropped_jobs += 1


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable_inference', action='store_true', help='不开启时只预览 RGB')
    parser.add_argument('--ckpt', help='当前 ODIN1 二分类 checkpoint，自动选择模型及融合方式')
    parser.add_argument('--rgb_topic', default=RGB_TOPIC)
    parser.add_argument('--depth_topic', help='与 RGB 像素对齐的 sensor_msgs/Image 深度话题')
    parser.add_argument('--depth_encoding', choices=('odin1_z256', 'millimeters', 'meters'),
                        help='依次为 uint16 米×256、uint16 毫米、float32 米制 Z 深度')
    parser.add_argument('--rgb_qos', choices=('reliable', 'best_effort'), default='reliable')
    parser.add_argument('--depth_qos', choices=('reliable', 'best_effort'), default='best_effort')
    parser.add_argument('--sync_slop_ms', type=float, default=0.0, help='时间戳容差，0 为精确同步')
    parser.add_argument('--sync_queue', type=int, default=4, help='每路同步缓存上限')
    parser.add_argument('--max_frame_age_ms', type=float, default=500.0,
                        help='帧对进入推理槽后可用于显示的最长时间')
    parser.add_argument('--threads', type=int, default=2, help='PyTorch CPU 线程数')
    parser.add_argument('--alpha', type=float, default=0.45)
    return parser


def run_display(shared, segmentor, bridge, args, ros_ok):
    max_age_s = args.max_frame_age_ms / 1000.0
    last_rgb_seq = last_result_seq = 0
    shown_overlay = False
    last_report = time.monotonic()
    previous_counts = np.zeros(5, dtype=np.int64)
    shown_count = 0
    window = 'Odin1 Segmentation' if segmentor else 'Odin1 RGB Live'

    while ros_ok():
        with shared.cond:
            if shared.stop:
                break
            rgb_msg, rgb_seq, result = shared.latest_rgb, shared.rgb_count, shared.result
        now = time.monotonic()
        fresh = result is not None and now - result[2] <= max_age_s
        if fresh and result[0] != last_result_seq:
            cv2.imshow(window, result[1])
            last_result_seq = result[0]
            shown_overlay = True
            shown_count += 1
        elif not fresh and rgb_msg is not None and (rgb_seq != last_rgb_seq or shown_overlay):
            try:
                bgr = bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
                if segmentor:
                    view = segmentor.display_frame(bgr)
                    cv2.putText(view, 'Waiting for a fresh segmentation', (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                else:
                    view = cv2.resize(bgr, PREVIEW_WH)
                cv2.imshow(window, view)
                shown_count += 1
            except Exception as error:
                with shared.cond:
                    shared.error_count += 1
                    shared.last_error = str(error)
            last_rgb_seq = rgb_seq
            shown_overlay = False

        elapsed = now - last_report
        if elapsed >= 5.0:
            with shared.cond:
                counts = np.array((shared.rgb_count, shared.depth_count, shared.job_count,
                                   shared.infer_count, shared.dropped_jobs))
                times = list(shared.timings_ms)
                shared.timings_ms.clear()
                invalid_stamps, errors, last_error = shared.invalid_stamps, shared.error_count, shared.last_error
            rgb_fps, depth_fps, job_fps, infer_fps, _ = (counts - previous_counts) / elapsed
            print(f'RGB={rgb_fps:.2f} FPS | Depth={depth_fps:.2f} FPS | 入队={job_fps:.2f} FPS | '
                  f'推理={infer_fps:.2f} FPS | 画面={shown_count / elapsed:.2f} FPS | '
                  f'丢弃任务={counts[4] - previous_counts[4]} | 无效时间戳累计={invalid_stamps} | '
                  f'处理错误累计={errors}', flush=True)
            if times:
                p95_worker, p95_pair = np.percentile(times, 95, axis=0)
                print(f'P95 转换+推理+叠加={p95_worker:.1f} ms | 入队至结果={p95_pair:.1f} ms', flush=True)
            if last_error:
                print(f'最近处理错误: {last_error}', flush=True)
            previous_counts, last_report, shown_count = counts, now, 0

        if (cv2.waitKey(1) & 0xff) in (ord('q'), 27):
            break
        time.sleep(0.002)


def main():
    parser = get_parser()
    args = parser.parse_args()
    if args.enable_inference and not args.ckpt:
        parser.error('开启推理必须提供 --ckpt')
    if args.sync_queue < 1 or args.threads < 1:
        parser.error('--sync_queue 和 --threads 必须为正整数')
    if not math.isfinite(args.sync_slop_ms) or args.sync_slop_ms < 0:
        parser.error('--sync_slop_ms 必须为有限非负值')
    if not math.isfinite(args.max_frame_age_ms) or args.max_frame_age_ms <= 0:
        parser.error('--max_frame_age_ms 必须为有限正值')
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha 必须在 [0,1] 内')

    cv2.setNumThreads(1)
    segmentor = None
    if args.enable_inference:
        import torch
        from utils.realtime_segmentation import SimpleSegmentor

        torch.set_num_threads(args.threads)
        try:
            segmentor = SimpleSegmentor(args.ckpt)
            if segmentor.requires_depth and not (args.depth_topic and args.depth_encoding):
                parser.error('四通道 checkpoint 需要显式提供 --depth_topic 和 --depth_encoding')
            segmentor.warmup()
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        width, height = segmentor.output_wh
        print(f'模型={segmentor.model_name} | 融合={segmentor.fusion_type} | '
              f'设备={segmentor.device} | 输入/输出={width}×{height}', flush=True)

    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node

    shared = SharedData()
    rclpy.init()
    node = Node('odin_realtime_seg')
    ros_thread = infer_thread = None

    def spin_ros():
        try:
            rclpy.spin(node)
        except Exception as error:
            if rclpy.ok():
                print(f'ROS2 接收失败: {error}', flush=True)
        finally:
            with shared.cond:
                shared.stop = True
                shared.cond.notify_all()

    try:
        subscriber = OdinSubscriber(node, shared, args, segmentor)
        print(f'RGB 话题: {args.rgb_topic}', flush=True)
        if segmentor and segmentor.requires_depth:
            print(f'Depth 话题: {args.depth_topic} | 编码={args.depth_encoding} | '
                  f'同步容差={args.sync_slop_ms:g} ms', flush=True)

        ros_thread = threading.Thread(target=spin_ros, daemon=True)
        ros_thread.start()
        if segmentor:
            infer_thread = threading.Thread(target=inference_worker,
                                            args=(shared, segmentor, CvBridge(), args), daemon=True)
            infer_thread.start()
        run_display(shared, segmentor, CvBridge(), args, rclpy.ok)
    finally:
        with shared.cond:
            shared.stop = True
            shared.cond.notify_all()
        if rclpy.ok():
            rclpy.shutdown()
        for thread in (ros_thread, infer_thread):
            if thread is not None:
                thread.join(timeout=2.0)
        node.destroy_node()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
