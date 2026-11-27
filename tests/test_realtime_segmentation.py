"""Verify the live adapter and frame handoff independently of ROS2 drivers."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from PIL import Image
import torch

import main
from utils.realtime_segmentation import SimpleSegmentor, encode_depth_for_model


def import_realtime_script():
    path = Path(__file__).resolve().parents[1] / '1121odin2-2.py'
    spec = importlib.util.spec_from_file_location('odin_realtime_script', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RealtimeSegmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_live_units_preserve_training_encoding_and_reject_wrong_dtype(self):
        mm = np.array([[0, 1000, 1250]], dtype=np.uint16)
        meters = np.array([[np.nan, 1, 1.25, np.inf, -1]], dtype=np.float32)
        expected = np.array([[0, 256, 320]], dtype=np.uint16)
        self.assertIs(encode_depth_for_model(expected, 'odin1_z256', 256), expected)
        np.testing.assert_array_equal(encode_depth_for_model(mm, 'millimeters', 256), expected)
        np.testing.assert_array_equal(encode_depth_for_model(meters, 'meters', 256),
                                      [[0, 256, 320, 0, 0]])
        with self.assertRaisesRegex(ValueError, 'uint16'):
            encode_depth_for_model(meters, 'odin1_z256', 256)
        with self.assertRaisesRegex(ValueError, 'range'):
            encode_depth_for_model(np.array([[256.0]], dtype=np.float32), 'meters', 256)

    def test_checkpoint_drives_fusion_and_live_preprocessing_matches_offline(self):
        opts = main.get_argparser().parse_args(['--model', main.DUAL_MODEL, '--fusion_type', 'se_add'])
        config = main.get_preprocess_config(4)
        model = main.build_model(opts, pretrained_backbone=False).eval()
        payload = main.checkpoint_metadata(opts, config)
        payload['model_state'] = model.state_dict()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.pth'
            torch.save(payload, path)
            segmentor = SimpleSegmentor(path, device='cpu')

        self.assertEqual(segmentor.fusion_type, 'se_add')
        self.assertEqual(segmentor.output_wh, (640, 544))
        height, width = config.source_size_hw
        rows, cols = np.indices((height, width), dtype=np.uint16)
        rgb = np.stack((cols % 251, rows % 239, (cols + rows) % 229), axis=-1).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        depth = (rows + cols) % 1024
        _, transform = main.get_transforms(config)
        expected, _ = transform(Image.fromarray(rgb), depth=depth)
        torch.testing.assert_close(segmentor.prepare_input(bgr, depth, depth_encoding='odin1_z256'),
                                   expected, rtol=0, atol=0)
        with torch.inference_mode():
            expected_mask = model(expected.unsqueeze(0)).argmax(1)[0].to(torch.uint8).numpy()
        mask = segmentor.predict(bgr, depth, depth_encoding='odin1_z256')
        np.testing.assert_array_equal(mask, expected_mask)
        self.assertEqual(mask.shape, (544, 640))
        self.assertEqual(segmentor.display_frame(bgr).shape, (544, 640, 3))

    def test_worker_uses_latest_complete_pair_and_preserves_depth_values(self):
        realtime = import_realtime_script()
        shared = realtime.SharedData()
        args = realtime.get_parser().parse_args(['--depth_encoding', 'odin1_z256'])

        def message(capture_id, array):
            stamp = SimpleNamespace(sec=capture_id, nanosec=0)
            return SimpleNamespace(header=SimpleNamespace(stamp=stamp), array=array)

        bgr = np.full((2, 3, 3), 50, dtype=np.uint8)
        depth = np.full((2, 3), 1024, dtype=np.uint16)
        shared.receive_pair(message(0, bgr), message(0, depth))
        shared.receive_pair(message(1, np.zeros_like(bgr)), message(1, np.zeros_like(depth)))
        shared.receive_pair(message(2, bgr), message(2, depth))
        # The RGB-only preview can advance independently of the paired job.
        shared.receive_rgb(message(3, np.zeros_like(bgr)))
        encodings = []
        inputs = []

        def convert(msg, desired_encoding):
            encodings.append(desired_encoding)
            return msg.array

        def predict(frame, depth_frame, *, depth_encoding):
            inputs.append((frame, depth_frame, depth_encoding))
            with shared.cond:
                shared.stop = True
            return np.ones(bgr.shape[:2], dtype=np.uint8)

        bridge = SimpleNamespace(imgmsg_to_cv2=convert)
        segmentor = SimpleNamespace(predict=predict, display_frame=lambda frame: frame)
        realtime.inference_worker(shared, segmentor, bridge, args)
        self.assertEqual(encodings, ['bgr8', 'passthrough'])
        self.assertEqual(len(inputs), 1)
        self.assertIs(inputs[0][0], bgr)
        self.assertIs(inputs[0][1], depth)
        self.assertEqual(inputs[0][2], 'odin1_z256')
        self.assertEqual((shared.invalid_stamps, shared.dropped_jobs, shared.infer_count), (1, 1, 1))
        self.assertEqual(shared.result[0], 2)
        self.assertEqual(shared.result[1].shape, bgr.shape)


if __name__ == '__main__':
    unittest.main()
