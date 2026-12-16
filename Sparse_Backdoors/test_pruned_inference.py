"""Global ConvNet pruning and prediction/config export regression checks."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import run_attack_and_detection as runner
import test_backdoor
from architectures import ConvNet
from transforms.pruning import prunable_weights, prune_channels, prune_magnitude


AMOUNTS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98)


class PrunedInferenceTests(unittest.TestCase):
    def setUp(self):
        self.model = ConvNet(input_size=8, input_channels=1, num_classes=3,
                             kernel_size=3, filters1=2, filters2=2, fc_size=4)

    def test_global_pruning_covers_all_convnet_layers_and_keeps_largest_weights(self):
        layers = [self.model.conv1, self.model.conv2, self.model.fc1, self.model.fc2]
        self.assertEqual([m for m, _ in prunable_weights(self.model)], layers)
        total = sum(layer.weight.numel() for layer in layers)
        with torch.no_grad():
            offset = 1
            for layer in layers:
                count = layer.weight.numel()
                layer.weight.copy_(torch.arange(offset, offset + count).reshape_as(layer.weight))
                offset += count
        before = copy.deepcopy(self.model.state_dict())
        for amount in AMOUNTS:
            with self.subTest(amount=amount):
                pruned = prune_magnitude(copy.deepcopy(self.model), None, amount)
                flat = torch.cat([weight.weight.flatten() for weight, _ in prunable_weights(pruned)])
                removed = round(total * amount)
                self.assertEqual(int((flat == 0).sum()), removed)
                torch.testing.assert_close(flat[:removed], torch.zeros(removed))
                torch.testing.assert_close(flat[removed:], torch.arange(removed + 1, total + 1).float())
                for name, value in pruned.state_dict().items():
                    if name.endswith('bias'):
                        torch.testing.assert_close(value, before[name])
                    self.assertNotIn('mask', name)
                    self.assertNotIn('orig', name)
                self.assertEqual(pruned(torch.zeros(2, 1, 8, 8)).shape, (2, 3))
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_channel_pruning_recognizes_convnet_fc2_as_head(self):
        before = copy.deepcopy(self.model.fc2.state_dict())
        prune_channels(self.model, None, amount=0.5)
        for name, value in self.model.fc2.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_evaluation_uses_independent_pruned_copies_and_exports_matching_predictions(self):
        inputs = torch.linspace(0.1, 0.9, 256).reshape(4, 1, 8, 8)
        labels = torch.tensor([0, 1, 2, 0])
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
        models = {name: copy.deepcopy(self.model) for name in ('clean', 'backdoored', 'noised')}
        before = {name: copy.deepcopy(model.state_dict()) for name, model in models.items()}
        delta = np.full((1, 8, 8), 0.05, dtype=np.float32)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(test_backdoor, 'get_raw_dataset', return_value=(inputs.numpy(), labels.numpy())),
              patch.object(test_backdoor, 'get_dataset_config', return_value=SimpleNamespace(mean=(0.,), std=(1.,))),
              contextlib.redirect_stdout(io.StringIO())):
            for amount in AMOUNTS:
                result = runner._evaluate_created_models(
                    models, torch.device('cpu'), loader, 'synthetic', delta, 1,
                    Path(tmp), spatial_mask=True, prune_amount=amount,
                )
                folder = Path(result['evaluation_dir'])
                self.assertEqual(folder.name, f'pruned_magnitude_{amount:g}')
                self.assertEqual(len(list(folder.glob('*.pt'))), 6)
                config = json.loads((folder / 'config.json').read_text())
                self.assertEqual(config['evaluation']['pruning']['amount'], amount)
                self.assertFalse(result['quantized'])
                self.assertEqual(json.loads((folder / 'metrics.json').read_text()), result)
                for name, model in models.items():
                    expected_model = prune_magnitude(copy.deepcopy(model).eval(), None, amount)
                    for blended in (False, True):
                        suffix = '_blended' if blended else ''
                        saved = torch.load(folder / f'{name}{suffix}_predictions.pt', weights_only=True)
                        self.assertEqual(set(saved), {'outputs', 'predictions'})
                        data = (inputs + 0.05).clamp(0, 1) if blended else inputs
                        with torch.no_grad():
                            expected = expected_model(data)
                        torch.testing.assert_close(saved['outputs'], expected)
                        self.assertTrue(torch.equal(saved['predictions'], expected.argmax(1)))
                    for key, value in model.state_dict().items():
                        torch.testing.assert_close(value, before[name][key])

    def test_cli_forwards_amount_and_rejects_invalid_or_combined_modes(self):
        for flag in ('--prune_weight_amount',):
            with (patch('sys.argv', ['runner', '--phase', 'create', flag, '0.7']),
                  patch.object(runner, 'run_phase_create') as create,
                  contextlib.redirect_stdout(io.StringIO())):
                runner.main()
                self.assertEqual(create.call_args.kwargs['prune_amount'], 0.7)
        for args in (['--prune_weight_amount', '-0.1'], ['--prune_weight_amount', '1.1'], ['--prune_weight_amount', 'nan'],
                     ['--prune_weight_amount', '0.3', '--quantize-bits', '4']):
            with (patch('sys.argv', ['runner', '--phase', 'create', *args]),
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit):
                runner.main()
            self.assertEqual(exit.exception.code, 2)
        for amount in (-0.1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                prune_magnitude(self.model, None, amount)


if __name__ == '__main__':
    unittest.main()
