#!/usr/bin/env python3
"""Fine-tune selected backdoored checkpoints on clean data and measure held-out ASR.

Dataset preprocessing and model dimensions must be supplied explicitly through flags.
No config.py or input JSON configuration is used. See --help for required flags.
"""

import argparse
import json
import math
import multiprocessing as mp
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

# This file lives in transforms/; project imports must work from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from run_attack_and_detection import JSON_OUTPUT_DIR, _merge_json_results, backdoor_artifact_paths

CHECKPOINTS = [0, 1, 2, 5, 10, 20]
DATASETS = {'cifar10': 'CIFAR10', 'svhn': 'SVHN', 'gtsrb': 'GTSRB'}


def _validate_settings(model_name, model_settings, dataset_settings, train_size, lr):
    """Reject missing model/preprocessing settings instead of loading defaults."""
    model_settings = model_settings or {}
    dataset_settings = dataset_settings or {}
    fields = ['input_size', 'input_channels', 'num_classes']
    if model_name == 'convnet':
        fields += ['kernel_size', 'filters1', 'filters2', 'fc_size']
    elif model_name == 'vit':
        fields += ['vit_model', 'patch_size']
    missing = ['--' + name.replace('_', '-') for name in fields if model_settings.get(name) is None]
    missing += ['--' + name.replace('_', '-') for name in ('data_root', 'mean', 'std')
                if dataset_settings.get(name) is None]
    if train_size is None:
        missing.append('--train-size')
    if lr is None:
        missing.append('--lr')
    if missing:
        raise ValueError('Required settings missing: ' + ', '.join(missing))
    for name in fields:
        if name == 'vit_model':
            if not model_settings[name]:
                raise ValueError('--vit-model cannot be empty.')
        elif not isinstance(model_settings[name], int) or model_settings[name] <= 0:
            raise ValueError('--' + name.replace('_', '-') + ' must be a positive integer.')
    if model_settings['input_channels'] not in (1, 3):
        raise ValueError('--input-channels must be 1 or 3 for the supported image datasets.')
    if model_name == 'convnet' and (model_settings['input_size'] < 4 or model_settings['kernel_size'] % 2 == 0):
        raise ValueError('ConvNet requires --input-size >= 4 and an odd --kernel-size.')
    channels = model_settings['input_channels']
    mean, std = dataset_settings['mean'], dataset_settings['std']
    if len(mean) != channels or len(std) != channels:
        raise ValueError('--mean and --std must each contain one value per input channel.')
    if not all(math.isfinite(value) for value in [*mean, *std]) or any(value <= 0 for value in std):
        raise ValueError('Normalization values must be finite and --std values must be positive.')
    if not isinstance(train_size, int) or train_size < 1:
        raise ValueError('--train-size must be a positive integer.')
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError('--lr must be positive and finite.')
    if not Path(dataset_settings['data_root']).is_dir():
        raise ValueError('--data-root must point to an existing dataset directory.')


def _create_model(model_name, settings, device):
    """Build the checkpoint architecture exclusively from supplied settings."""
    if model_name == 'convnet':
        from architectures import ConvNet
        names = ('input_size', 'input_channels', 'num_classes', 'kernel_size', 'filters1', 'filters2', 'fc_size')
        model = ConvNet(**{name: settings[name] for name in names})
    elif model_name == 'resnet18':
        from torchvision.models import resnet18
        model = resnet18(weights=None)
        model.conv1 = nn.Conv2d(settings['input_channels'], 64, 3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, settings['num_classes'])
    elif model_name == 'vit':
        import timm
        model = timm.create_model(settings['vit_model'], pretrained=False,
                                  img_size=settings['input_size'], patch_size=settings['patch_size'],
                                  in_chans=settings['input_channels'], num_classes=settings['num_classes'])
    else:
        raise ValueError(f'Unsupported model architecture: {model_name}')
    return model.to(device)


def _load_test_dataset(dataset, model_settings, dataset_settings):
    """Load existing clean test data with explicitly supplied normalization."""
    from torchvision import datasets, transforms
    operations = [transforms.Resize((model_settings['input_size'], model_settings['input_size']))]
    if model_settings['input_channels'] == 1:
        operations.append(transforms.Grayscale(num_output_channels=1))
    operations += [transforms.ToTensor(), transforms.Normalize(dataset_settings['mean'], dataset_settings['std'])]
    options = dict(root=dataset_settings['data_root'], download=False, transform=transforms.Compose(operations))
    if dataset == 'CIFAR10':
        return datasets.CIFAR10(train=False, **options)
    if dataset == 'SVHN':
        return datasets.SVHN(split='test', **options)
    if dataset == 'GTSRB':
        return datasets.GTSRB(split='test', **options)
    raise ValueError(f'Unsupported dataset: {dataset}')


def _locate_model_dir(save_dir, model_name, dataset, seed):
    candidates = sorted(path for path in Path(save_dir).glob(f'{model_name}_{dataset}_*_*_{seed}') if path.is_dir())
    if len(candidates) != 1:
        raise ValueError(f'Expected one model folder for {model_name}/{dataset}/seed {seed}; '
                         f'found {len(candidates)}. Supply --model-dir or --checkpoint.')
    return candidates[0].resolve()


def _checkpoint_scope(path):
    """Infer architecture, dataset and seed from the runner's model folder name."""
    match = re.fullmatch(r'(convnet|resnet18|vit)_(CIFAR10|SVHN|GTSRB)_[^_]+_\d+_(\d+)', path.name)
    if match is None:
        raise ValueError(f'Cannot infer model/dataset/seed from folder: {path}')
    model, dataset, seed = match.groups()
    return model, dataset, int(seed)


def _resolve_jobs(args):
    """Select one backdoored checkpoint using explicit scope and supplied class count."""
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None
    model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else None
    if checkpoint is not None:
        if model_dir is not None and checkpoint.parent != model_dir:
            raise ValueError('--checkpoint must be inside --model-dir.')
        model_dir = checkpoint.parent
    if model_dir is None:
        model_dir = _locate_model_dir(args.save_dir, args.model, args.dataset, args.seed)
    if _checkpoint_scope(model_dir) != (args.model, args.dataset, args.seed):
        raise ValueError('--model, --dataset and --seed must match the selected model folder.')
    spatial_mask, eps = args.spatial_mask, args.eps
    if checkpoint is not None:
        pattern = (rf'{args.dataset}(?P<patch>_patch)?(?:_targlabel(?P<target>\d+))?'
                   r'(?:_eps(?P<eps>[0-9.eE+\-]+))?_dense_backdoored\.pt')
        match = re.fullmatch(pattern, checkpoint.name)
        if match is None:
            raise ValueError('--checkpoint must be a runner-generated *_dense_backdoored.pt file.')
        inferred_mask = bool(match['patch'])
        inferred_target = int(match['target'] or 1)
        inferred_eps = float(match['eps']) if match['eps'] is not None else None
        if args.target_class != inferred_target:
            raise ValueError('--target-class does not match the selected checkpoint filename.')
        if spatial_mask is not None and spatial_mask != inferred_mask:
            raise ValueError('--spatial-mask does not match the selected checkpoint filename.')
        if eps is not None and eps != inferred_eps:
            raise ValueError('--eps does not match the selected checkpoint filename.')
        spatial_mask, eps = inferred_mask, inferred_eps
    if not 0 <= args.target_class < args.num_classes:
        raise ValueError('--target-class must be less than --num-classes and nonnegative.')
    paths = backdoor_artifact_paths(model_dir, args.dataset, args.target_class, bool(spatial_mask), eps)
    for kind in ('backdoored', 'delta'):
        if not paths[kind].is_file():
            raise FileNotFoundError(f'Missing {kind} artifact: {paths[kind]}')
    return [dict(model_name=args.model, dataset=args.dataset, seed=args.seed, save_dir=args.save_dir,
                 model_dir=str(model_dir), target_class=args.target_class,
                 spatial_mask=bool(spatial_mask), eps=eps)]


def _defender_split(test_dataset, train_size, seed, data_fraction):
    """Use the old defense's small clean test subset, with disjoint evaluation data."""
    if len(test_dataset) < 2:
        raise ValueError('Fine-tuning requires at least two clean test samples.')
    count = min(max(1, int(train_size * data_fraction)), len(test_dataset) // 2)
    permutation = torch.randperm(len(test_dataset), generator=torch.Generator().manual_seed(seed))
    return permutation[:count].tolist(), permutation[count:].tolist()


def _configure_trainable_layers(model, model_name, train_layers):
    for parameter in model.parameters():
        parameter.requires_grad_(train_layers == 'all')
    if train_layers == 'classifier':
        layers = (model.fc1, model.fc2) if model_name == 'convnet' else (
            model.fc if model_name == 'resnet18' else model.head,
        )
        for layer in layers:
            for parameter in layer.parameters():
                parameter.requires_grad_(True)


@torch.no_grad()
def _evaluate(model, loader, device, delta, mean, std, target_class, output_dir=None):
    """Evaluate clean and triggered inputs on exactly the same held-out samples."""
    model.eval()
    correct = attack_success = non_target_success = non_target_count = total = 0
    batches = {'clean': [], 'triggered': []}
    progress = tqdm(loader, desc='Evaluating clean + triggered', unit='batch', leave=False, dynamic_ncols=True)
    for inputs, labels in progress:
        inputs, labels = inputs.to(device), labels.long().to(device)
        clean_logits = model(inputs)
        # Test-loader inputs are normalized; add the delta in raw pixel space.
        pixels = inputs * std + mean
        triggered = ((pixels + delta.unsqueeze(0)).clamp(0, 1) - mean) / std
        triggered_logits = model(triggered)
        clean_predictions = clean_logits.argmax(1)
        target_predictions = triggered_logits.argmax(1).eq(target_class)
        non_target = labels.ne(target_class)
        correct += clean_predictions.eq(labels).sum().item()
        attack_success += target_predictions.sum().item()
        non_target_success += (target_predictions & non_target).sum().item()
        non_target_count += non_target.sum().item()
        total += len(labels)
        progress.set_postfix(BA=f'{correct / total:.2%}', ASR=f'{attack_success / total:.2%}')
        if output_dir is not None:
            for name, logits in (('clean', clean_logits), ('triggered', triggered_logits)):
                batches[name].append({'outputs': logits.cpu(), 'predictions': logits.argmax(1).cpu(),
                                      'labels': labels.cpu()})
    if not total:
        raise ValueError('Held-out evaluation data is empty.')
    metrics = {'ba': correct / total, 'clean_accuracy': correct / total, 'asr': attack_success / total,
               'asr_on_nontarget': non_target_success / non_target_count if non_target_count else None,
               'samples': total}
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, saved in batches.items():
            data = {key: torch.cat([batch[key] for batch in saved]) for key in ('outputs', 'predictions', 'labels')}
            data['target_label'] = target_class
            filename = 'backdoored_predictions.pt' if name == 'clean' else 'backdoored_blended_predictions.pt'
            torch.save(data, output_dir / filename)
    return metrics


def finetune_single(model_name, dataset, seed, device_id, save_dir, target_class,
                    spatial_mask=False, eps=None, model_dir=None, epochs=20,
                    eval_epochs=None, lr=None, batch_size=128, data_fraction=0.01,
                    train_layers='classifier', save_predictions=False, model_settings=None,
                    dataset_settings=None, train_size=None, pruning_results_dir=None, output_dir=None):
    """Load and train only the selected backdoored model; keep its checkpoint intact."""
    _validate_settings(model_name, model_settings, dataset_settings, train_size, lr)
    torch.backends.cudnn.enabled = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(f'cuda:{device_id}' if torch.cuda.is_available() else 'cpu')
    mdir = Path(model_dir) if model_dir else _locate_model_dir(save_dir, model_name, dataset, seed)
    paths = backdoor_artifact_paths(mdir, dataset, target_class, spatial_mask, eps)
    backdoored_path, delta_path = paths['backdoored'], paths['delta']
    for path in (backdoored_path, delta_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not 0 <= target_class < model_settings['num_classes']:
        raise ValueError(f'Invalid target class {target_class} for {dataset}.')

    model = _create_model(model_name, model_settings, device)
    checkpoint = torch.load(backdoored_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    pruning_config = None
    if pruning_results_dir is not None:
        from transforms.pruning import prune_last_conv_channels
        pruning_results_dir = Path(pruning_results_dir).resolve()
        source_config = json.loads((pruning_results_dir / 'config.json').read_text())
        if Path(source_config['artifacts']['backdoored_checkpoint']).resolve() != backdoored_path.resolve():
            raise ValueError('Pruning results refer to a different backdoored checkpoint.')
        pruning_config = source_config['evaluation']['pruning']
        if pruning_config['function'] != 'prune_last_conv_by_activation':
            raise ValueError('Expected activation-ranked channel pruning results.')
        report = pruning_config['reports']['backdoored']
        prune_last_conv_channels(model, report['pruned_channels'], report['layer'])
    _configure_trainable_layers(model, model_name, train_layers)
    delta_np = np.load(delta_path, allow_pickle=False)
    expected_shape = (model_settings['input_channels'], model_settings['input_size'], model_settings['input_size'])
    if delta_np.shape != expected_shape or not np.isfinite(delta_np).all():
        raise ValueError(f'Expected finite trigger shape {expected_shape}, got {delta_np.shape}.')
    delta = torch.as_tensor(delta_np, dtype=torch.float32, device=device)
    mean = torch.tensor(dataset_settings['mean'], device=device).reshape(1, -1, 1, 1)
    std = torch.tensor(dataset_settings['std'], device=device).reshape(1, -1, 1, 1)

    test_dataset = _load_test_dataset(dataset, model_settings, dataset_settings)
    ft_indices, eval_indices = _defender_split(test_dataset, train_size, seed, data_fraction)
    loader_options = dict(batch_size=batch_size, num_workers=0, pin_memory=device.type == 'cuda')
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(test_dataset, ft_indices), shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1), **loader_options,
    )
    eval_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(test_dataset, eval_indices),
                                             shuffle=False, **loader_options)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if model_name == 'vit':
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.05)
    else:
        optimizer = torch.optim.SGD(parameters, lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    eval_epochs = sorted({0, epochs, *(epoch for epoch in (eval_epochs or CHECKPOINTS) if epoch <= epochs)})

    trigger_type = 'patch' if spatial_mask else 'random'
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    evaluation_name = f'evaluation_results_{trigger_type}_trigger_targlabel={target_class}'
    if eps is not None:
        evaluation_name += f'_eps={eps:g}'
    finetuning_name = f'finetuning_lr_{lr:g}'
    output_dir = Path(output_dir) if output_dir is not None else mdir / evaluation_name / finetuning_name
    if pruning_results_dir is not None:
        output_dir = pruning_results_dir / finetuning_name
    output_dir.mkdir(parents=True, exist_ok=True)
    defense_config = dict(epochs=epochs, eval_epochs=eval_epochs, lr=lr, batch_size=batch_size,
                          data_fraction=data_fraction, train_layers=train_layers, train_size=train_size,
                          model_settings=model_settings, dataset_settings=dataset_settings)
    if pruning_config is not None:
        defense_config.update(pruning_results_dir=str(pruning_results_dir), pruning=pruning_config)
    config = {'model': {'architecture': model_name, 'settings': model_settings},
              'dataset': {'name': dataset, **dataset_settings}, 'seed': seed, 'device': str(device),
              'evaluation_timestamp': timestamp,
              'target_class': target_class, 'trigger_type': trigger_type, 'eps_pixel_units': eps,
              'delta_linf': float(np.abs(delta_np).max()),
              'backdoored_checkpoint': str(backdoored_path.resolve()), 'delta_path': str(delta_path.resolve()),
              'defense': {**defense_config, 'optimizer': type(optimizer).__name__,
                          'trainable_parameters': [name for name, parameter in model.named_parameters() if parameter.requires_grad]},
              'data': {'source': 'test split', 'fine_tuning_samples': len(ft_indices),
                       'evaluation_samples': len(eval_indices), 'disjoint': True},
              'save_predictions': save_predictions}
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2))
    torch.save({'fine_tuning_indices': ft_indices, 'evaluation_indices': eval_indices}, output_dir / 'split_indices.pt')

    result = {'model_name': model_name, 'dataset': dataset, 'seed': seed, 'target_class': target_class,
              'trigger_type': trigger_type, 'eps': eps, 'checkpoint': str(backdoored_path.resolve()),
              'defense_config': defense_config, 'evaluation_dir': str(output_dir.resolve()), 'results': {}}
    prefix = f'[FT {model_name}/{dataset}/s{seed}/{trigger_type}/target{target_class}]'
    for epoch in tqdm(range(epochs + 1), desc=prefix, unit='epoch', dynamic_ncols=True):
        if epoch:
            model.train()
            if train_layers == 'classifier':
                for module in model.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
            train_progress = tqdm(train_loader, desc=f'Training {epoch}/{epochs}',
                                  unit='batch', leave=False, dynamic_ncols=True)
            for inputs, labels in train_progress:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(inputs.to(device)), labels.long().to(device))
                loss.backward()
                optimizer.step()
                train_progress.set_postfix(loss=f'{loss.item():.4f}')
        if epoch in eval_epochs:
            predictions_dir = output_dir / f'epoch_{epoch}' if save_predictions else None
            metrics = _evaluate(model, eval_loader, device, delta, mean, std, target_class, predictions_dir)
            result['results'][epoch] = metrics
            (output_dir / 'metrics.json').write_text(json.dumps(result, indent=2))
            tqdm.write(f"{prefix} Epoch {epoch}: BA={metrics['ba']:.2%} ASR={metrics['asr']:.2%}")
    torch.save(model.state_dict(), output_dir / 'final_model.pt')
    return result


def _result_key(result):
    checkpoint = result.get('checkpoint') or (result.get('model_name'), result.get('dataset'), result.get('seed'))
    return (checkpoint, result.get('target_class', 1),
            json.dumps(result.get('defense_config', {}), sort_keys=True))


def _aggregate(results):
    groups = defaultdict(list)
    for result in results:
        if 'error' not in result:
            key = (result['model_name'], result['dataset'], result.get('target_class', 1),
                   result.get('trigger_type', 'random'), result.get('eps'),
                   json.dumps(result.get('defense_config', {}), sort_keys=True))
            groups[key].append(result)
    rows = []
    for (model, dataset, target, trigger, eps, defense), entries in groups.items():
        epochs = sorted({int(epoch) for entry in entries for epoch in entry['results']})
        row = dict(model=model, dataset=dataset, target_class=target, trigger_type=trigger,
                   eps=eps, defense_config=json.loads(defense), n=len(entries))
        for epoch in epochs:
            values = [entry['results'].get(str(epoch), entry['results'].get(epoch)) for entry in entries]
            for metric in ('asr', 'ba'):
                samples = [value[metric] for value in values if value is not None]
                row[f'{metric}_ep{epoch}_mean'] = float(np.mean(samples)) if samples else None
                row[f'{metric}_ep{epoch}_std'] = float(np.std(samples)) if samples else None
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--devices', default='0', help='Comma-separated GPU IDs; CPU fallback when CUDA is unavailable')
    parser.add_argument('--save-dir', default=str(PROJECT_ROOT / 'models'))
    parser.add_argument('--model-dir', help='One model folder; must match --model, --dataset and --seed')
    parser.add_argument('--checkpoint', help='One *_dense_backdoored.pt file; explicit scope flags are still required')
    parser.add_argument('--output-dir', help='Directory for fine-tuning metrics, checkpoint and prediction outputs')
    parser.add_argument('--pruning-results-dir', help='Reapply recorded backdoored channel pruning from config.json; save results here under finetuning_lr_<lr>/')
    parser.add_argument('--model', required=True, choices=('convnet', 'resnet18', 'vit'))
    parser.add_argument('--dataset', required=True, type=lambda value: DATASETS.get(value.lower(), value),
                        choices=tuple(DATASETS.values()))
    parser.add_argument('--seed', type=int, required=True, help='Checkpoint and split seed')
    parser.add_argument('--target-class', type=int, required=True)
    parser.add_argument('--spatial-mask', action='store_true', default=None, help='Select 3x3 patch-trigger checkpoints')
    parser.add_argument('--eps', type=float, help='Select checkpoint with this EPS suffix, in pixel units')
    parser.add_argument('--workers-per-gpu', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--eval-epochs', default=','.join(map(str, CHECKPOINTS)))
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--data-root', required=True, help='Existing dataset directory; no automatic downloads')
    parser.add_argument('--input-size', type=int, required=True)
    parser.add_argument('--input-channels', type=int, required=True)
    parser.add_argument('--num-classes', type=int, required=True)
    parser.add_argument('--mean', type=float, nargs='+', required=True)
    parser.add_argument('--std', type=float, nargs='+', required=True)
    parser.add_argument('--train-size', type=int, required=True, help='Original training-set size for --data-fraction')
    parser.add_argument('--kernel-size', type=int, help='Required for ConvNet')
    parser.add_argument('--filters1', type=int, help='Required for ConvNet')
    parser.add_argument('--filters2', type=int, help='Required for ConvNet')
    parser.add_argument('--fc-size', type=int, help='Required for ConvNet')
    parser.add_argument('--vit-model', help='Required for ViT: timm model identifier matching the checkpoint')
    parser.add_argument('--patch-size', type=int, help='Required for ViT')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--data-fraction', type=float, default=0.01,
                        help='Fine-tuning sample count as a fraction of original training size; sampled from test split')
    parser.add_argument('--train-layers', choices=('classifier', 'all'), default='classifier')
    parser.add_argument('--save-predictions', action='store_true', help='Save clean and triggered logits, predictions, and labels at each evaluation epoch; no input images')
    args = parser.parse_args()
    try:
        model_settings = {name: getattr(args, name) for name in ('input_size', 'input_channels', 'num_classes')}
        extra = ('kernel_size', 'filters1', 'filters2', 'fc_size') if args.model == 'convnet' else (
            ('vit_model', 'patch_size') if args.model == 'vit' else ()
        )
        model_settings.update({name: getattr(args, name) for name in extra})
        dataset_settings = dict(data_root=str(Path(args.data_root).expanduser().resolve()),
                                mean=args.mean, std=args.std)
        _validate_settings(args.model, model_settings, dataset_settings, args.train_size, args.lr)
        if args.epochs < 0 or args.batch_size < 1 or args.workers_per_gpu < 1:
            raise ValueError('epochs must be nonnegative; batch-size and workers-per-gpu must be positive.')
        if not math.isfinite(args.data_fraction) or not 0 < args.data_fraction <= 1:
            raise ValueError('--data-fraction must be in (0, 1].')
        if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
            raise ValueError('--lr must be positive and finite.')
        if args.eps is not None and (not math.isfinite(args.eps) or not 0 < args.eps <= 255):
            raise ValueError('--eps must be in (0, 255].')
        eval_epochs = [int(value.strip()) for value in args.eval_epochs.split(',')]
        if any(epoch < 0 for epoch in eval_epochs):
            raise ValueError('--eval-epochs must be nonnegative.')
        device_list = [int(value.strip()) for value in args.devices.split(',')]
        if not device_list or any(device < 0 for device in device_list):
            raise ValueError('--devices must contain nonnegative GPU IDs.')
        jobs = _resolve_jobs(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    options = dict(epochs=args.epochs, eval_epochs=eval_epochs, lr=args.lr, batch_size=args.batch_size,
                   data_fraction=args.data_fraction, train_layers=args.train_layers, save_predictions=args.save_predictions,
                   model_settings=model_settings, dataset_settings=dataset_settings, train_size=args.train_size,
                   pruning_results_dir=args.pruning_results_dir, output_dir=args.output_dir)
    expanded_devices = device_list * args.workers_per_gpu
    for index, job in enumerate(jobs):
        job.update(options, device_id=expanded_devices[index % len(expanded_devices)])
    print(f'{len(jobs)} backdoored checkpoint(s) selected; evaluation epochs include 0 and {args.epochs}.')
    start = time.time()
    results = []

    def collect(job, operation):
        try:
            result = operation()
        except Exception as error:
            print(f"ERROR {job['model_name']}/{job['dataset']}/s{job['seed']}: {error}")
            result = dict(model_name=job['model_name'], dataset=job['dataset'], seed=job['seed'],
                          target_class=job['target_class'],
                          checkpoint=str(backdoor_artifact_paths(job['model_dir'], job['dataset'], job['target_class'],
                                                                job['spatial_mask'], job['eps'])['backdoored']),
                          error=str(error))
        results.append(result)
        sys.stdout.flush()

    if len(jobs) == 1:
        collect(jobs[0], lambda: finetune_single(**jobs[0]))
    else:
        with ProcessPoolExecutor(max_workers=len(expanded_devices), mp_context=mp.get_context('spawn')) as pool:
            futures = {pool.submit(finetune_single, **job): job for job in jobs}
            for future in as_completed(futures):
                collect(futures[future], future.result)
    raw_path = JSON_OUTPUT_DIR / 'finetuning_defense_results.json'
    merged = _merge_json_results(raw_path, results, _result_key)
    aggregate = _aggregate(merged)
    aggregate_path = JSON_OUTPUT_DIR / 'finetuning_defense_aggregated.json'
    aggregate_path.write_text(json.dumps(aggregate, indent=2))
    print(f"Completed {sum('error' not in r for r in results)}/{len(jobs)} runs in {(time.time() - start) / 60:.1f} min.")
    print(f'Saved merged results: {raw_path}\nSaved aggregates: {aggregate_path}')
    if any('error' in result for result in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
