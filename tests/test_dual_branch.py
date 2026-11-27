"""Steps 3-5 model checks for the dual encoders, Add and SE-Add."""

from copy import deepcopy
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from datasets import Odin1
import main
from network import modeling
from network.backbone import mobilenetv2
from network.dual_branch import (
    DualBranchDeepLabV3Plus, convert_to_depth_stem, deeplabv3plus_dual_mobilenet,
)
from network.fusion import SEFusion
from tests.odin1_fixtures import write_odin1


class DualBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.config = main.get_preprocess_config(4)
        cls.data_root = write_odin1(temp.name, cls.config.source_size_hw, (('testing', 1),))

    def test_step3_stem_geometry_initialization_and_independent_storage(self):
        original = modeling.deeplabv3plus_mobilenet(
            num_classes=2, output_stride=16, pretrained_backbone=False)
        rgb_state = deepcopy(original.backbone.state_dict())
        model = DualBranchDeepLabV3Plus(original.backbone, original.classifier)
        rgb = model.rgb_backbone.low_level_features[0][0]
        depth = model.depth_backbone.low_level_features[0][0]
        self.assertEqual(tuple(rgb.weight.shape), (32, 3, 3, 3))
        self.assertEqual(tuple(depth.weight.shape), (32, 1, 3, 3))
        self.assertEqual(rgb.padding, (0, 0))
        for attr in ('kernel_size', 'stride', 'padding', 'dilation', 'groups',
                     'out_channels', 'padding_mode'):
            self.assertEqual(getattr(rgb, attr), getattr(depth, attr))
        self.assertIsNone(depth.bias)
        self.assertEqual((rgb.weight.dtype, rgb.weight.device),
                         (depth.weight.dtype, depth.weight.device))
        self.assertTrue(torch.equal(depth.weight, rgb.weight.mean(1, keepdim=True)))
        rgb_params = dict(model.rgb_backbone.named_parameters())
        depth_params = dict(model.depth_backbone.named_parameters())
        self.assertEqual(rgb_params.keys(), depth_params.keys())
        self.assertTrue({id(p) for p in rgb_params.values()}.isdisjoint(
                        {id(p) for p in depth_params.values()}))
        for name, tensor in model.depth_backbone.state_dict().items():
            expected = rgb_state[name]
            if name == 'low_level_features.0.0.weight':
                expected = expected.mean(1, keepdim=True)
            self.assertTrue(torch.equal(tensor, expected), name)
        for name, tensor in model.rgb_backbone.state_dict().items():
            self.assertTrue(torch.equal(tensor, rgb_state[name]), name)
        rgb_buffers = dict(model.rgb_backbone.named_buffers())
        depth_buffers = dict(model.depth_backbone.named_buffers())
        for name in rgb_buffers:
            self.assertNotEqual(rgb_buffers[name].data_ptr(), depth_buffers[name].data_ptr(), name)
        with torch.no_grad():
            depth.weight.add_(1)
            model.depth_backbone.low_level_features[0][1].running_mean.add_(2)
        self.assertTrue(torch.equal(rgb.weight, rgb_state['low_level_features.0.0.weight']))
        self.assertTrue(torch.equal(model.rgb_backbone.low_level_features[0][1].running_mean,
                                    rgb_state['low_level_features.0.1.running_mean']))
        self.assertIs(model.classifier, original.classifier)

    def test_step3_depth_conversion_preserves_dtype_and_rejects_readaptation(self):
        rgb = modeling.deeplabv3plus_mobilenet(
            num_classes=2, output_stride=16, pretrained_backbone=False).double().eval()
        converted = convert_to_depth_stem(deepcopy(rgb.backbone))
        self.assertEqual(converted.low_level_features[0][0].weight.dtype, torch.float64)
        self.assertFalse(converted.low_level_features[0][0].training)
        with self.assertRaisesRegex(ValueError, 'three-channel'):
            convert_to_depth_stem(converted)
        self.assertEqual(rgb.backbone.low_level_features[0][0].in_channels, 3)

    def test_step3_pretrained_source_is_loaded_before_copy_without_download(self):
        # Synthetic ImageNet-shaped weights test loader wiring without network access.
        source = mobilenetv2.mobilenet_v2(pretrained=False, output_stride=16)
        with torch.no_grad():
            source.features[0][0].weight.fill_(0.25)
        source_state = source.state_dict()
        with patch.object(mobilenetv2, 'load_state_dict_from_url', return_value=source_state) as loader:
            model = deeplabv3plus_dual_mobilenet(pretrained_backbone=True)
        loader.assert_called_once()
        rgb = model.rgb_backbone.low_level_features[0][0]
        depth = model.depth_backbone.low_level_features[0][0]
        torch.testing.assert_close(rgb.weight, source.features[0][0].weight)
        torch.testing.assert_close(depth.weight, rgb.weight.mean(1, keepdim=True))

    def test_step4_full_resolution_add_rgb_skip_and_shared_head(self):
        model = deeplabv3plus_dual_mobilenet(pretrained_backbone=False).eval()
        seen = {}

        def remember_branch(label):
            def capture(module, args, output):
                seen[label + '_input'] = args[0]
                seen[label] = output
            return capture

        def remember_head(module, args):
            seen['head'] = args[0]

        handles = [model.rgb_backbone.register_forward_hook(remember_branch('rgb')),
                   model.depth_backbone.register_forward_hook(remember_branch('depth')),
                   model.classifier.register_forward_pre_hook(remember_head)]
        x = torch.randn(1, 4, 544, 640)
        try:
            with torch.no_grad():
                y = model(x)
        finally:
            for handle in handles:
                handle.remove()
        self.assertTrue(torch.equal(seen['rgb_input'], x[:, :3]))
        self.assertTrue(torch.equal(seen['depth_input'], x[:, 3:4]))
        for label in ('rgb', 'depth'):
            self.assertEqual(tuple(seen[label]['low_level'].shape), (1, 24, 136, 160))
            self.assertEqual(tuple(seen[label]['out'].shape), (1, 320, 34, 40))
        self.assertTrue(torch.equal(seen['head']['out'], seen['rgb']['out'] + seen['depth']['out']))
        self.assertIs(seen['head']['low_level'], seen['rgb']['low_level'])
        with torch.no_grad():
            expected = F.interpolate(model.classifier(seen['head']), size=x.shape[-2:],
                                     mode='bilinear', align_corners=False)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        self.assertEqual(tuple(y.shape), (1, 2, 544, 640))
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual((model.fusion_type, model.fusion_level), ('add', 'high'))
        self.assertIsNone(model.high_fusion)
        self.assertFalse(any(key.startswith('high_fusion.') for key in model.state_dict()))

    def test_step4_invalid_input_and_feature_mismatch_fail_explicitly(self):
        model = deeplabv3plus_dual_mobilenet(pretrained_backbone=False).eval()
        for x in (torch.zeros(1, 3, 64, 80), torch.zeros(4, 64, 80), torch.zeros(1, 5, 64, 80)):
            with self.assertRaisesRegex(ValueError, 'B,4,H,W'):
                model(x)

        class MismatchedDepth(nn.Module):
            def forward(self, x):
                return {'low_level': torch.zeros(x.shape[0], 24, 16, 20),
                        'out': torch.zeros(x.shape[0], 320, 3, 5)}

        model.depth_backbone = MismatchedDepth()
        with self.assertRaisesRegex(ValueError, 'feature shapes differ'):
            model(torch.zeros(1, 4, 64, 80))

    def test_step4_both_encoders_and_head_receive_finite_nonzero_gradients(self):
        model = deeplabv3plus_dual_mobilenet(pretrained_backbone=False).train()
        # Small synthetic batch keeps this a bounded functional check, not a training run.
        x = torch.randn(2, 4, 64, 80)
        labels = torch.randint(0, 2, (2, 64, 80))
        y = model(x)
        loss = F.cross_entropy(y, labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for prefix, module in [('rgb', model.rgb_backbone), ('depth', model.depth_backbone),
                               ('head', model.classifier)]:
            for name, param in module.named_parameters():
                self.assertIsNotNone(param.grad, prefix + '.' + name)
                self.assertTrue(torch.isfinite(param.grad).all(), prefix + '.' + name)
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0)
        rgb_stem = model.rgb_backbone.low_level_features[0][0].weight
        depth_stem = model.depth_backbone.low_level_features[0][0].weight
        self.assertGreater(rgb_stem.grad.abs().sum().item(), 0)
        self.assertGreater(depth_stem.grad.abs().sum().item(), 0)

    def test_step4_preprocessed_sample_and_loss(self):
        dataset = Odin1(self.data_root, 'testing', main.get_transforms(self.config)[1])
        image, target = dataset[0]
        model = deeplabv3plus_dual_mobilenet(pretrained_backbone=False).eval()
        with torch.no_grad():
            logits = model(image.unsqueeze(0))
            loss = F.cross_entropy(logits, target.unsqueeze(0))
        self.assertEqual(tuple(logits.shape), (1, 2, 544, 640))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(loss))

    def test_step5_independent_channel_weights_and_exact_se_add(self):
        fusion = SEFusion(channels=2, reduction=2)
        # Nonuniform maps give known means. Each gate uses a different channel.
        rgb = torch.tensor([[[[0., 2.]], [[1., 3.]]]])
        depth = torch.tensor([[[[4., 0.]], [[1., 5.]]]])
        with torch.no_grad():
            fusion.se_rgb.fc[0].weight.copy_(torch.tensor([[1., 0.]]))
            fusion.se_rgb.fc[2].weight.copy_(torch.tensor([[1.], [-1.]]))
            fusion.se_depth.fc[0].weight.copy_(torch.tensor([[0., 1.]]))
            fusion.se_depth.fc[2].weight.copy_(torch.tensor([[-1.], [1.]]))
        rgb_weights = torch.tensor([1., -1.]).sigmoid().view(1, 2, 1, 1)
        depth_weights = torch.tensor([-3., 3.]).sigmoid().view(1, 2, 1, 1)
        torch.testing.assert_close(fusion.se_rgb.get_weights(rgb), rgb_weights)
        torch.testing.assert_close(fusion.se_depth.get_weights(depth), depth_weights)
        torch.testing.assert_close(fusion(rgb, depth), rgb * rgb_weights + depth * depth_weights)
        self.assertNotEqual(fusion.se_rgb.fc[0].weight.data_ptr(),
                            fusion.se_depth.fc[0].weight.data_ptr())
        with self.assertRaisesRegex(ValueError, 'identical'):
            fusion(rgb, depth[..., :1])

    def test_step5_preprocessed_sample_routes_only_deep_features_through_se_add(self):
        dataset = Odin1(self.data_root, 'testing', main.get_transforms(self.config)[1])
        image, target = dataset[0]
        model = deeplabv3plus_dual_mobilenet(pretrained_backbone=False, fusion_type='se_add').eval()
        fusion = model.high_fusion
        self.assertEqual((model.fusion_type, model.fusion_level), ('se_add', 'high'))
        for se in (fusion.se_rgb, fusion.se_depth):
            self.assertEqual(tuple(se.fc[0].weight.shape), (20, 320))
            self.assertEqual(tuple(se.fc[2].weight.shape), (320, 20))
        seen = {}

        def capture_rgb(module, args, output):
            seen['rgb'] = output

        def capture_fusion(module, args, output):
            seen['fusion_inputs'] = args
            seen['fused'] = output

        def capture_head(module, args):
            seen['head'] = args[0]

        hooks = [model.rgb_backbone.register_forward_hook(capture_rgb),
                 fusion.register_forward_hook(capture_fusion),
                 model.classifier.register_forward_pre_hook(capture_head)]
        try:
            with torch.no_grad():
                logits = model(image.unsqueeze(0))
        finally:
            for hook in hooks:
                hook.remove()

        self.assertIs(seen['fusion_inputs'][0], seen['rgb']['out'])
        for feat in seen['fusion_inputs']:
            self.assertEqual(tuple(feat.shape), (1, 320, 34, 40))
        self.assertIs(seen['head']['out'], seen['fused'])
        self.assertIs(seen['head']['low_level'], seen['rgb']['low_level'])
        self.assertEqual(tuple(logits.shape), (1, 2, 544, 640))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(F.cross_entropy(logits, target.unsqueeze(0))))

    def test_step5_both_se_blocks_receive_gradients_and_update(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            model = deeplabv3plus_dual_mobilenet(pretrained_backbone=False, fusion_type='se_add')
            images = torch.randn(2, 4, 64, 80)
            labels = torch.randint(0, 2, (2, 64, 80))
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
        params = list(model.high_fusion.parameters())
        before = [param.detach().clone() for param in params]
        self.assertEqual(len(params), 4)
        loss = F.cross_entropy(model(images), labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for param in params:
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)
        optimizer.step()
        for param, original in zip(params, before):
            self.assertFalse(torch.equal(param, original))


if __name__ == '__main__':
    unittest.main(verbosity=2)
