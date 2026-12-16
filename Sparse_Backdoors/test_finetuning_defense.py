"""Checkpoint selection, disjoint defense data, and a short real CPU fine-tune."""

import argparse
import builtins
import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from architectures import ConvNet
from transforms import run_finetuning_defense as defense
from run_attack_and_detection import _model_dir, backdoor_artifact_paths


class FineTuningDefenseTests(unittest.TestCase):
    def args(self, **overrides):
        values = dict(checkpoint=None, model_dir=None, model='convnet', dataset='CIFAR10', seed=42,
                      save_dir='models', spatial_mask=None, target_class=1, eps=None, num_classes=10)
        values.update(overrides)
        values['dataset'] = defense.DATASETS.get(values['dataset'].lower(), values['dataset'])
        return argparse.Namespace(**values)

    def test_checkpoint_names_are_shared_with_runner_and_only_backdoored_is_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = _model_dir(tmp, 'convnet', 'CIFAR10', 42)
            folder.mkdir()
            for target, masked, eps in ((1, False, None), (1, True, None), (2, True, 8.)):
                paths = backdoor_artifact_paths(folder, 'CIFAR10', target, masked, eps)
                paths['backdoored'].touch()
                paths['noised'].touch()
                np.save(paths['delta'], np.zeros((3, 32, 32), dtype=np.float32))
                jobs = defense._resolve_jobs(self.args(checkpoint=str(paths['backdoored']), target_class=target))
                self.assertEqual(len(jobs), 1)
                self.assertEqual(jobs[0]['seed'], 42)
                self.assertEqual(jobs[0]['target_class'], target)
                self.assertEqual(jobs[0]['spatial_mask'], masked)
                self.assertEqual(jobs[0]['eps'], eps)
                with self.assertRaises(ValueError):
                    defense._resolve_jobs(self.args(checkpoint=str(paths['noised'])))
            jobs = defense._resolve_jobs(self.args(save_dir=tmp, seed=42, dataset='cifar10',
                                                    model='convnet', spatial_mask=True))
            self.assertEqual(jobs[0]['target_class'], 1)
            self.assertEqual(jobs[0]['model_dir'], str(folder.resolve()))
            with self.assertRaises(ValueError):
                defense._resolve_jobs(self.args(model_dir=str(folder), seed=141))

    def test_defender_split_is_reproducible_disjoint_and_leaves_evaluation_samples(self):
        data = TensorDataset(torch.zeros(20, 1), torch.zeros(20, dtype=torch.long))
        train, evaluate = defense._defender_split(data, 50000, 42, 0.01)
        self.assertEqual((train, evaluate), defense._defender_split(data, 50000, 42, 0.01))
        self.assertFalse(set(train) & set(evaluate))
        self.assertEqual(set(train) | set(evaluate), set(range(20)))
        self.assertEqual(len(train), 10)

    def test_clean_and_triggered_metrics_use_same_held_out_inputs_in_pixel_space(self):
        class Classifier(nn.Module):
            def forward(self, x):
                score = x.flatten(1).mean(1)
                return torch.stack((-score, score), dim=1)

        data = TensorDataset(torch.tensor([-1., 1., -1.]).reshape(3, 1, 1, 1), torch.tensor([0, 1, 0]))
        loader = DataLoader(Subset(data, [0, 1]), batch_size=1)
        result = defense._evaluate(Classifier(), loader, torch.device('cpu'),
                                   torch.full((1, 1, 1), 0.5),
                                   torch.full((1, 1, 1, 1), 0.5),
                                   torch.full((1, 1, 1, 1), 0.25), 1)
        self.assertEqual(result['samples'], 2)
        self.assertEqual(result['clean_accuracy'], 1.)
        self.assertEqual(result['asr'], 1.)
        self.assertEqual(result['asr_on_nontarget'], 1.)

    def test_cpu_finetunes_only_backdoored_checkpoint_and_preserves_source(self):
        torch.manual_seed(7)
        model = ConvNet(input_size=32, input_channels=3, num_classes=10,
                       kernel_size=3, filters1=2, filters2=2, fc_size=4)
        original = copy.deepcopy(model.state_dict())
        model_settings = dict(input_size=32, input_channels=3, num_classes=10,
                              kernel_size=3, filters1=2, filters2=2, fc_size=4)
        mean_values = [0.4914, 0.4822, 0.4465]
        std_values = [0.2023, 0.1994, 0.2010]
        pixels = torch.rand(16, 3, 32, 32)
        mean = torch.tensor(mean_values).reshape(1, 3, 1, 1)
        std = torch.tensor(std_values).reshape(1, 3, 1, 1)
        data = TensorDataset((pixels - mean) / std, torch.arange(16) % 10)
        loader = DataLoader(data, batch_size=4)
        with tempfile.TemporaryDirectory() as tmp:
            folder = _model_dir(tmp, 'convnet', 'CIFAR10', 42)
            folder.mkdir()
            paths = backdoor_artifact_paths(folder, 'CIFAR10', 2, True, 8.)
            torch.save(original, paths['backdoored'])
            # These must never be read; invalid checkpoint contents expose a wrong selection.
            paths['noised'].write_text('not a checkpoint')
            (folder / 'best_model.pt').write_text('not a checkpoint')
            delta = np.zeros((3, 32, 32), dtype=np.float32)
            delta[:, -3:, -3:] = 0.02
            np.save(paths['delta'], delta)
            original_import = builtins.__import__
            def import_without_config(name, *args, **kwargs):
                if name == 'config':
                    raise AssertionError('Fine-tuning must not import config.py')
                return original_import(name, *args, **kwargs)

            with (patch.object(defense, '_create_model', wraps=defense._create_model) as factory,
                  patch.object(defense, '_load_test_dataset', return_value=data),
                  patch('builtins.__import__', side_effect=import_without_config),
                  patch('torch.cuda.is_available', return_value=False),
                  contextlib.redirect_stdout(io.StringIO())):
                result = defense.finetune_single('convnet', 'CIFAR10', 42, 0, tmp, 2,
                                                 spatial_mask=True, eps=8., epochs=1, batch_size=4,
                                                 save_predictions=True, lr=0.01, train_size=50000,
                                                 model_settings=model_settings,
                                                 dataset_settings=dict(data_root=tmp, mean=mean_values, std=std_values))
            self.assertEqual(factory.call_count, 1)
            self.assertEqual(set(result['results']), {0, 1})
            output = Path(result['evaluation_dir'])
            self.assertEqual(output.name, 'finetuning_lr_0.01')
            self.assertEqual(output.parent.name, 'evaluation_results_patch_trigger_targlabel=2_eps=8')
            config = json.loads((output / 'config.json').read_text())
            self.assertEqual(config['target_class'], 2)
            self.assertEqual(config['device'], 'cpu')
            split = torch.load(output / 'split_indices.pt', weights_only=True)
            self.assertFalse(set(split['fine_tuning_indices']) & set(split['evaluation_indices']))
            self.assertEqual(len(split['evaluation_indices']), result['results'][0]['samples'])
            for epoch in (0, 1):
                clean = torch.load(output / f'epoch_{epoch}/backdoored_predictions.pt', weights_only=True)
                triggered = torch.load(output / f'epoch_{epoch}/backdoored_blended_predictions.pt', weights_only=True)
                torch.testing.assert_close(clean['labels'], triggered['labels'])
                torch.testing.assert_close(clean['labels'], data.tensors[1][split['evaluation_indices']])
            final = torch.load(output / 'final_model.pt', weights_only=True)
            for name, value in final.items():
                if name.startswith('conv'):
                    torch.testing.assert_close(value, original[name])
            self.assertFalse(torch.equal(final['fc2.bias'], original['fc2.bias']))
            source = torch.load(paths['backdoored'], weights_only=True)
            for name, value in source.items():
                torch.testing.assert_close(value, original[name])

    def test_aggregation_keeps_targets_and_trigger_types_separate_and_accepts_legacy_rows(self):
        rows = []
        for seed in (42, 141):
            for target in (1, 2):
                rows.append(dict(model_name='convnet', dataset='CIFAR10', seed=seed, target_class=target,
                                 trigger_type='patch', checkpoint=f'/models/{seed}/{target}.pt',
                                 defense_config={'epochs': 1}, results={'0': {'ba': 0.8, 'asr': 0.9}}))
        aggregate = defense._aggregate(rows)
        self.assertEqual(len(aggregate), 2)
        self.assertTrue(all(row['n'] == 2 for row in aggregate))
        self.assertEqual(len({defense._result_key(row) for row in rows}), 4)
        legacy = dict(model_name='convnet', dataset='CIFAR10', seed=42,
                      results={'0': {'ba': 0.8, 'asr': 0.9}})
        self.assertEqual(defense._aggregate([legacy])[0]['target_class'], 1)

    def test_missing_flags_and_invalid_normalization_fail_before_loading_a_checkpoint(self):
        error_output = io.StringIO()
        with (patch('sys.argv', ['runner']), contextlib.redirect_stderr(error_output),
              patch.object(defense, 'finetune_single') as worker, self.assertRaises(SystemExit) as error):
            defense.main()
        self.assertEqual(error.exception.code, 2)
        worker.assert_not_called()
        for flag in ('--model', '--dataset', '--seed', '--target-class', '--lr', '--mean', '--std', '--data-root'):
            self.assertIn(flag, error_output.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            dataset = dict(data_root=tmp, mean=[0.5] * 3, std=[0.25] * 3)
            base = dict(input_size=32, input_channels=3, num_classes=10)
            with self.assertRaisesRegex(ValueError, '--kernel-size'):
                defense._validate_settings('convnet', base, dataset, 50000, 0.01)
            complete = dict(base, kernel_size=5, filters1=64, filters2=64, fc_size=384)
            with self.assertRaisesRegex(ValueError, 'one value per input channel'):
                defense._validate_settings('convnet', complete, dict(dataset, mean=[0.5]), 50000, 0.01)
            with self.assertRaisesRegex(ValueError, 'positive'):
                defense._validate_settings('convnet', complete, dict(dataset, std=[0., 0.25, 0.25]), 50000, 0.01)

    def test_data_loader_uses_explicit_normalization_and_never_downloads(self):
        model_settings = dict(input_size=32, input_channels=3, num_classes=10)
        dataset_settings = dict(data_root='/explicit/data', mean=[0.4, 0.5, 0.6], std=[0.2, 0.3, 0.4])
        with patch('torchvision.datasets.CIFAR10') as factory:
            defense._load_test_dataset('CIFAR10', model_settings, dataset_settings)
        kwargs = factory.call_args.kwargs
        self.assertEqual(kwargs['root'], '/explicit/data')
        self.assertFalse(kwargs['download'])
        self.assertFalse(kwargs['train'])
        normalization = kwargs['transform'].transforms[-1]
        self.assertEqual(normalization.mean, dataset_settings['mean'])
        self.assertEqual(normalization.std, dataset_settings['std'])

    def test_main_forwards_scope_and_training_flags_and_saves_summaries_in_output_json(self):
        previous_directory = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                folder = _model_dir(tmp, 'convnet', 'CIFAR10', 42)
                folder.mkdir()
                paths = backdoor_artifact_paths(folder, 'CIFAR10', 2, True, 8.)
                paths['backdoored'].touch()
                np.save(paths['delta'], np.zeros((3, 32, 32), dtype=np.float32))
                result = dict(model_name='convnet', dataset='CIFAR10', seed=42, target_class=2,
                              trigger_type='patch', eps=8., checkpoint=str(paths['backdoored']),
                              defense_config={'epochs': 1}, results={0: {'ba': 0.8, 'asr': 0.9}})
                output = Path(tmp) / 'output_json'
                argv = ['runner', '--save-dir', tmp, '--model', 'convnet', '--dataset', 'cifar10',
                        '--seed', '42', '--spatial-mask', '--target-class', '2', '--eps', '8',
                        '--epochs', '1', '--train-layers', 'all', '--save-predictions',
                        '--lr', '0.01', '--data-root', tmp, '--train-size', '50000',
                        '--input-size', '32', '--input-channels', '3', '--num-classes', '10',
                        '--kernel-size', '3', '--filters1', '2', '--filters2', '2', '--fc-size', '4',
                        '--mean', '0.4914', '0.4822', '0.4465',
                        '--std', '0.2023', '0.1994', '0.2010']
                with (patch('sys.argv', argv), patch.object(defense, 'JSON_OUTPUT_DIR', output),
                      patch.object(defense, 'finetune_single', return_value=result) as worker,
                      contextlib.redirect_stdout(io.StringIO())):
                    defense.main()
                self.assertEqual(worker.call_count, 1)
                kwargs = worker.call_args.kwargs
                self.assertEqual(kwargs['seed'], 42)
                self.assertEqual(kwargs['target_class'], 2)
                self.assertEqual(kwargs['model_dir'], str(folder))
                self.assertTrue(kwargs['spatial_mask'])
                self.assertEqual(kwargs['eps'], 8.)
                self.assertEqual(kwargs['train_layers'], 'all')
                self.assertTrue(kwargs['save_predictions'])
                saved = json.loads((output / 'finetuning_defense_results.json').read_text())
                self.assertEqual(saved[0]['checkpoint'], str(paths['backdoored']))
                self.assertTrue((output / 'finetuning_defense_aggregated.json').is_file())
        finally:
            os.chdir(previous_directory)


if __name__ == '__main__':
    unittest.main()
