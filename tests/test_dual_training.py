"""Integration checks for the dual-branch CLI and checkpoint lifecycle."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import main
import predict
from network.backbone import mobilenetv2
from tests.odin1_fixtures import write_odin1


DUAL_MODEL = 'deeplabv3plus_dual_mobilenet'


class DualTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.data_root = write_odin1(temp.name, main.get_preprocess_config().source_size_hw)

    def test_optimizer_covers_both_encoders_head_and_se_with_branch_rates(self):
        base_lr = 1e-3
        for fusion_type in ('add', 'se_add'):
            with self.subTest(fusion_type=fusion_type):
                opts = main.get_argparser().parse_args([
                    '--model', DUAL_MODEL, '--input_channels', '4', '--fusion_type', fusion_type,
                ])
                model = main.build_model(opts)
                groups = main.optimizer_groups(model, base_lr)
                grouped_params = [param for group in groups for param in group['params']]
                rates = {id(param): group['lr'] for group in groups for param in group['params']}
                depth_stem = model.depth_backbone.low_level_features[0][0]
                lower_rate_ids = {id(param) for encoder in (model.rgb_backbone, model.depth_backbone)
                                  for param in encoder.parameters()}
                lower_rate_ids -= {id(param) for param in depth_stem.parameters()}
                self.assertEqual(len(rates), len(grouped_params))
                self.assertEqual(set(rates), {id(param) for param in model.parameters()})
                self.assertEqual(rates, {
                    id(param): base_lr * 0.1 if id(param) in lower_rate_ids else base_lr
                    for param in model.parameters()
                })

    def test_dual_rgb_migration_preserves_independently_initialized_depth_and_se(self):
        rgb_opts = main.get_argparser().parse_args(['--input_channels', '3'])
        dual_opts = main.get_argparser().parse_args([
            '--model', DUAL_MODEL, '--input_channels', '4', '--fusion_type', 'se_add',
        ])
        rgb = main.build_model(rgb_opts)
        with torch.no_grad():
            rgb.backbone.low_level_features[0][0].weight.fill_(-0.75)
            rgb.classifier.classifier[-1].bias.fill_(0.25)
        fake_imagenet = mobilenetv2.mobilenet_v2(pretrained=False, output_stride=16)
        with torch.no_grad():
            fake_imagenet.features[0][0].weight.fill_(0.5)
        with patch.object(mobilenetv2, 'load_state_dict_from_url',
                          return_value=fake_imagenet.state_dict()) as imagenet_loader:
            dual = main.build_model(dual_opts, pretrained_backbone=True)
        imagenet_loader.assert_called_once()
        depth_before = deepcopy(dual.depth_backbone.state_dict())
        se_before = deepcopy(dual.high_fusion.state_dict())
        metadata = main.checkpoint_metadata(rgb_opts, main.get_preprocess_config(3))
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'rgb.pth'
            with redirect_stdout(io.StringIO()):
                torch.save({**metadata, 'model_state': rgb.state_dict()}, source)
                main.initialize_from_rgb(source, dual, dual_opts)
            torch.testing.assert_close(dual.rgb_backbone.state_dict(), rgb.backbone.state_dict())
            torch.testing.assert_close(dual.classifier.state_dict(), rgb.classifier.state_dict())
            torch.testing.assert_close(dual.depth_backbone.state_dict(), depth_before)
            torch.testing.assert_close(dual.high_fusion.state_dict(), se_before)
            mislabeled_rgbd = {**metadata, 'input_channels': 4, 'model_state': rgb.state_dict()}
            torch.save(mislabeled_rgbd, source)
            with self.assertRaisesRegex(ValueError, 'input_channels|three-channel|RGB'):
                main.initialize_from_rgb(source, dual, dual_opts)
            wrong_classes = {**metadata, 'num_classes': 3, 'model_state': rgb.state_dict()}
            torch.save(wrong_classes, source)
            with self.assertRaisesRegex(ValueError, 'num_classes'):
                main.initialize_from_rgb(source, dual, dual_opts)

    def test_cli_lifecycle_for_add_and_se_add_with_binary_odin1(self):
        real_save = torch.save
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            partial = root / 'mid_run_se_add.pth'
            ckpt_dir = root / 'checkpoints'
            add_path = ckpt_dir / 'latest_deeplabv3plus_dual_mobilenet_odin1_add_high_os16_2cls.pth'
            se_path = ckpt_dir / 'latest_deeplabv3plus_dual_mobilenet_odin1_seadd_high_r16_os16_2cls.pth'
            cli = ['--data_root', str(self.data_root), '--model', DUAL_MODEL, '--input_channels', '4',
                   '--num_classes', '2',
                   '--batch_size', '2', '--val_batch_size', '1', '--num_workers', '0',
                   '--lr', '0.001', '--val_interval', '1', '--print_interval', '1']
            se_flags = ['--fusion_type', 'se_add', '--fusion_level', 'high', '--se_reduction', '16']

            def save_and_capture_partial(payload, path, *args, **kwargs):
                real_save(payload, path, *args, **kwargs)
                if Path(path) == se_path and payload['cur_itrs'] == 1:
                    real_save(payload, partial)

            with patch.object(main, 'PROJECT_ROOT', root), patch.object(main, 'ODIN1_INPUT_SIZE_HW', (64, 80)), \
                    patch.object(torch.cuda, 'is_available', return_value=False), patch.dict(os.environ), \
                    redirect_stdout(io.StringIO()):
                with patch('sys.argv', ['main.py', *cli, '--fusion_type', 'add', '--total_itrs', '1',
                                        '--no_pretrained_backbone']):
                    main.main()
                with patch.object(torch, 'save', side_effect=save_and_capture_partial), \
                        patch('sys.argv', ['main.py', *cli, *se_flags, '--total_itrs', '2',
                                          '--no_pretrained_backbone']):
                    main.main()

                add = torch.load(add_path, weights_only=True)
                first = torch.load(partial, weights_only=True)
                self.assertEqual((add['fusion_type'], add['fusion_level'], add['se_reduction']),
                                 ('add', 'high', None))
                self.assertEqual((first['network_type'], first['fusion_type'], first['fusion_level'],
                                  first['se_reduction']), ('dual_branch', 'se_add', 'high', 16))
                self.assertEqual(first['num_classes'], 2)
                self.assertEqual(first['class_names'], ['非可通行', '可通行'])
                self.assertEqual(first['raw_to_train_id'], {0: 0, 255: 1})
                self.assertEqual(first['cur_itrs'], 1)
                self.assertEqual(first['scheduler_state']['last_epoch'], 1)
                self.assertTrue(first['optimizer_state']['state'])

                # Resume from step one of the same two-step PolyLR plan.
                resume = ['main.py', *cli, '--continue_training', '--ckpt', str(partial)]
                with patch('sys.argv', [*resume, '--total_itrs', '2']):
                    main.main()
                resumed = torch.load(se_path, weights_only=True)
                self.assertEqual(resumed['cur_itrs'], 2)
                self.assertEqual(resumed['scheduler_state']['last_epoch'], 2)
                for prefix in ('rgb_backbone.', 'depth_backbone.', 'classifier.',
                               'high_fusion.se_rgb.', 'high_fusion.se_depth.'):
                    self.assertTrue(any(not torch.equal(value, resumed['model_state'][name])
                                        for name, value in first['model_state'].items()
                                        if name.startswith(prefix) and name.endswith('.weight')), prefix)
                with patch('sys.argv', [*resume, '--total_itrs', '3']):
                    with self.assertRaisesRegex(ValueError, 'total_itrs|resume'):
                        main.main()

                common = ['--model', DUAL_MODEL, '--ckpt', str(se_path)]
                with patch('sys.argv', ['main.py', *common, '--data_root', str(self.data_root),
                                        '--test_only', '--eval_split', 'testing', '--num_workers', '0',
                                        '--save_val_results', '--results_dir', str(root / 'eval')]):
                    main.main()
                with patch('sys.argv', ['predict.py', *common, '--input', str(self.data_root / 'testing'),
                                        '--save_val_results_to', str(root / 'infer')]):
                    predict.main()
                inferred = sorted((root / 'infer').glob('*.png'))
                self.assertEqual(len(inferred), 3)
                for path in inferred:
                    self.assertEqual(path.read_bytes(), (root / 'eval' / 'testing' / path.name).read_bytes())

                opts = main.get_argparser().parse_args(['--model', DUAL_MODEL, *se_flags])
                config = main.get_preprocess_config(4)
                model = main.build_model(opts)
                with self.assertRaisesRegex(ValueError, 'fusion_type|fusion configuration'):
                    main.load_checkpoint(add_path, model, opts, config)
                missing = {key: value for key, value in resumed.items() if key != 'fusion_level'}
                missing_path = root / 'missing_fusion.pth'
                torch.save(missing, missing_path)
                with self.assertRaisesRegex(ValueError, 'fusion_level|fusion configuration'):
                    main.load_checkpoint(missing_path, model, opts, config)


if __name__ == '__main__':
    unittest.main(verbosity=2)
