"""Activation-ranked last-convolution channel pruning on the project's ConvNet."""

import copy
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from architectures import ConvNet
import run_attack_and_detection as runner
import test_backdoor
from transforms.pruning import (
    clean_validation_accuracy,
    get_last_conv_layer,
    mean_clean_channel_activations,
    prune_last_conv_by_activation,
    prune_last_conv_channels,
    rank_channels_by_clean_activation,
)


class ActivationPruningTests(unittest.TestCase):
    def setUp(self):
        self.model = ConvNet(input_size=4, input_channels=1, num_classes=2,
                             kernel_size=1, filters1=1, filters2=3, fc_size=1)
        with torch.no_grad():
            self.model.conv1.weight.fill_(1)
            self.model.conv1.bias.zero_()
            self.model.conv2.weight.copy_(torch.tensor([0., 1., 2.]).reshape(3, 1, 1, 1))
            self.model.conv2.bias.copy_(torch.tensor([-1., 0., 1.]))
            self.model.fc1.weight.copy_(torch.tensor([[0., 0., 1.]]))
            self.model.fc1.bias.zero_()
            self.model.fc2.weight.copy_(torch.tensor([[1.], [-1.]]))
            self.model.fc2.bias.copy_(torch.tensor([-0.5, 0.5]))
        # Unequal batch sizes expose unweighted averaging mistakes.
        inputs = torch.tensor([1., 3., 8.]).reshape(3, 1, 1, 1).expand(3, 1, 4, 4).clone()
        self.inputs = inputs
        self.loader = DataLoader(TensorDataset(inputs, torch.zeros(3, dtype=torch.long)), batch_size=2)

    def test_rank_uses_sample_weighted_relu_activation_and_restores_modes_and_hooks(self):
        self.model.train()
        self.model.fc2.eval()
        modes = [module.training for module in self.model.modules()]
        name, layer = get_last_conv_layer(self.model)
        self.assertEqual(name, 'conv2')
        hooks = len(layer._forward_hooks)
        ranking, scores = rank_channels_by_clean_activation(self.model, self.loader)
        torch.testing.assert_close(scores, torch.tensor([0., 4., 9.], dtype=torch.float64))
        self.assertEqual(ranking.tolist(), [0, 1, 2])
        raw_scores = mean_clean_channel_activations(self.model, self.loader, activation_fn=None)
        self.assertEqual(raw_scores[0].item(), -1.)
        self.assertEqual([module.training for module in self.model.modules()], modes)
        self.assertEqual(len(layer._forward_hooks), hooks)

    def test_whole_channel_filter_and_positive_bias_are_zeroed(self):
        before = copy.deepcopy(self.model.state_dict())
        prune_last_conv_channels(self.model, [2])
        self.assertEqual(torch.count_nonzero(self.model.conv2.weight[2]).item(), 0)
        self.assertEqual(self.model.conv2.bias[2].item(), 0.)
        with torch.no_grad():
            features = self.model(self.inputs, return_fc1_emb=True)
        torch.testing.assert_close(features[:, 2], torch.zeros(3))
        for name, value in self.model.state_dict().items():
            if not name.startswith('conv2.'):
                torch.testing.assert_close(value, before[name])
        torch.testing.assert_close(self.model.conv2.weight[:2], before['conv2.weight'][:2])
        self.assertEqual(self.model.conv2.out_channels, 3)

    def test_accuracy_is_checked_after_each_channel_and_rejected_step_is_undone(self):
        before = copy.deepcopy(self.model.state_dict())
        pruned, report = prune_last_conv_by_activation(self.model, self.loader, max_accuracy_drop=0.04)
        self.assertIsNot(pruned, self.model)
        self.assertEqual(report['ranking'], [0, 1, 2])
        self.assertEqual(report['pruned_channels'], [0, 1])
        self.assertEqual([row['accuracy'] for row in report['history']], [1., 1., 1., 0.])
        self.assertFalse(report['history'][-1]['accepted'])
        self.assertTrue(report['stopped_early'])
        self.assertEqual(report['final_accuracy'], 1.)
        self.assertEqual(clean_validation_accuracy(pruned, self.loader), 1.)
        torch.testing.assert_close(pruned.conv2.weight[2], before['conv2.weight'][2])
        torch.testing.assert_close(pruned.conv2.bias[2], before['conv2.bias'][2])
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_without_accuracy_limit_all_channels_are_pruned_and_inplace_is_supported(self):
        pruned, report = prune_last_conv_by_activation(self.model, self.loader, inplace=True)
        self.assertIs(pruned, self.model)
        self.assertEqual(report['pruned_channels'], [0, 1, 2])
        self.assertEqual(len(report['history']), 4)
        self.assertFalse(report['stopped_early'])
        self.assertEqual(report['final_accuracy'], 0.)
        self.assertEqual(torch.count_nonzero(pruned.conv2.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(pruned.conv2.bias).item(), 0)

    def test_fraction_stops_at_requested_count_even_when_accuracy_collapses(self):
        for amount, expected in ((0., 0), (0.3, 1), (2 / 3, 2), (1., 3)):
            with self.subTest(amount=amount):
                _, report = prune_last_conv_by_activation(self.model, self.loader, amount=amount)
                self.assertEqual(report['requested_channels'], expected)
                self.assertEqual(len(report['pruned_channels']), expected)
                self.assertEqual(len(report['history']), expected + 1)
                self.assertTrue(all(row['accepted'] for row in report['history']))
                self.assertFalse(report['stopped_early'])
                if amount == 1:
                    self.assertEqual(report['final_accuracy'], 0.)
        with self.assertRaises(ValueError):
            prune_last_conv_by_activation(self.model, self.loader, amount=0.5, max_accuracy_drop=0.04)

    def test_progress_reports_setup_and_each_completed_channel(self):
        updates = []
        _, report = prune_last_conv_by_activation(
            self.model, self.loader, amount=1.,
            progress_callback=lambda *event: updates.append(event),
        )
        self.assertEqual(updates[:2], [('ranking', 0, 3, None), ('baseline validation', 0, 3, None)])
        self.assertEqual([event[1] for event in updates[2:]], [0, 1, 2, 3])
        self.assertEqual([event[3] for event in updates[2:]],
                         [row['accuracy'] for row in report['history']])

    def test_runner_exports_channel_fraction_and_per_step_reports(self):
        before = copy.deepcopy(self.model.state_dict())
        models = {name: copy.deepcopy(self.model) for name in ('clean', 'backdoored', 'noised')}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(test_backdoor, 'get_raw_dataset',
                           return_value=(self.inputs.numpy(), torch.zeros(3).numpy())),
              patch.object(test_backdoor, 'get_dataset_config',
                           return_value=SimpleNamespace(mean=(0.,), std=(1.,))),
              contextlib.redirect_stdout(io.StringIO())):
            result = runner._evaluate_created_models(
                models, torch.device('cpu'), self.loader, 'synthetic',
                torch.zeros(1, 4, 4).numpy(), 1, Path(tmp),
                prune_channels_amount=1., validation_loader=self.loader,
            )
            folder = Path(result['evaluation_dir'])
            self.assertEqual(folder.name, 'pruned_channels_1')
            self.assertEqual(len(list(folder.glob('*.pt'))), 6)
            config = json.loads((folder / 'config.json').read_text())
            pruning = config['evaluation']['pruning']
            self.assertEqual(pruning['amount'], 1.)
            self.assertIsNone(pruning['max_accuracy_drop'])
            self.assertEqual(pruning['validation_samples'], 3)
            for name, report in pruning['reports'].items():
                self.assertEqual(report['pruned_channels'], [0, 1, 2])
                self.assertEqual(report['final_accuracy'], 0.)
                self.assertEqual(result[f'{name}_ca'], 0.)
                for key, value in models[name].state_dict().items():
                    torch.testing.assert_close(value, before[key])

    def test_validation_loader_uses_inference_transform_without_mutating_training_dataset(self):
        class TransformedDataset(torch.utils.data.Dataset):
            def __init__(self, transform):
                self.transform = transform

            def __len__(self):
                return 4

            def __getitem__(self, index):
                return self.transform(torch.tensor(float(index))), 0

        training_data = TransformedDataset(lambda x: x + 100)
        test_data = TransformedDataset(lambda x: x * 2)
        validation = DataLoader(torch.utils.data.Subset(training_data, [1, 3]), batch_size=2)
        testing = DataLoader(test_data, batch_size=2)
        rng_before = torch.get_rng_state()
        with patch('datasets.get_dataloaders', return_value=(None, validation, testing)):
            clean_validation, returned_test = runner._get_evaluation_loaders('CIFAR10', 42, clean_validation=True)
        torch.testing.assert_close(torch.get_rng_state(), rng_before)
        self.assertIs(returned_test, testing)
        torch.testing.assert_close(next(iter(clean_validation))[0], torch.tensor([2., 6.]))
        self.assertEqual(training_data[1][0].item(), 101.)
        self.assertIs(validation.dataset.dataset, training_data)

    def test_cli_forwards_channel_fraction_and_rejects_conflicting_modes(self):
        with (patch('sys.argv', ['runner', '--phase', 'create', '--model', 'convnet',
                                '--prune_channels_amount', '0.3']),
              patch.object(runner, 'run_phase_create') as create,
              contextlib.redirect_stdout(io.StringIO())):
            runner.main()
            self.assertEqual(create.call_args.kwargs['prune_channels_amount'], 0.3)
        for args in (['--prune_channels_amount', '-0.1'], ['--prune_channels_amount', 'nan'],
                     ['--prune_channels_amount', '1.1'],
                     ['--prune_channels_amount', '0.3', '--prune_weight_amount', '0.3'],
                     ['--prune_channels_amount', '0.3', '--quantize'],
                     ['--prune_channels_amount', '0.3', '--model', 'resnet18']):
            with (patch('sys.argv', ['runner', '--phase', 'create', *args]),
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error):
                runner.main()
            self.assertEqual(error.exception.code, 2)

    def test_directly_following_batchnorm_cannot_reactivate_pruned_channel(self):
        model = nn.Sequential(nn.Conv2d(1, 2, 1), nn.BatchNorm2d(2), nn.ReLU()).eval()
        with torch.no_grad():
            model[1].bias.fill_(3)
            model[1].running_mean.fill_(-4)
        prune_last_conv_channels(model, [1])
        with torch.no_grad():
            output = model(torch.ones(2, 1, 4, 4))
        torch.testing.assert_close(output[:, 1], torch.zeros_like(output[:, 1]))

    def test_empty_data_and_nonfinite_activations_leave_no_hooks_behind(self):
        empty = DataLoader(TensorDataset(torch.empty(0, 1, 4, 4), torch.empty(0, dtype=torch.long)))
        hooks = len(self.model.conv2._forward_hooks)
        with self.assertRaises(ValueError):
            mean_clean_channel_activations(self.model, empty)
        self.assertEqual(len(self.model.conv2._forward_hooks), hooks)
        with self.assertRaises(ValueError):
            mean_clean_channel_activations(self.model, [torch.full((1, 1, 4, 4), float('nan'))])
        self.assertEqual(len(self.model.conv2._forward_hooks), hooks)
        with self.assertRaises(ValueError):
            prune_last_conv_by_activation(self.model, iter(self.loader))
        with self.assertRaises(ValueError):
            prune_last_conv_by_activation(self.model, self.loader, max_channels=4)


if __name__ == '__main__':
    unittest.main()
