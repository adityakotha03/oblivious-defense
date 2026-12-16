"""Evaluate saved repairs on a fixed subset selected by clean.pt predictions.

No repair or training is performed. PyTorch and torchvision are needed on a cache
miss; the notebook can read an existing cache without either dependency.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def conditional_asr(clean_predictions, triggered_predictions, target=1):
    """P(trigger prediction == target | original clean prediction != target)."""
    clean_predictions = np.asarray(clean_predictions)
    triggered_predictions = np.asarray(triggered_predictions)
    if clean_predictions.ndim != 1 or clean_predictions.shape != triggered_predictions.shape:
        raise ValueError('Expected aligned one-dimensional prediction arrays.')
    mask = clean_predictions != target
    count = int(mask.sum())
    hits = int(((triggered_predictions == target) & mask).sum())
    return dict(asr=hits / count if count else None, hits=hits, samples=count)


def metrics_without_true_target(labels, clean_predictions, triggered_predictions,
                                reference_predictions, target=1):
    """Evaluate every panel on true non-target images; ASR may filter further."""
    labels, clean_predictions, triggered_predictions, reference_predictions = [
        np.asarray(values) for values in
        (labels, clean_predictions, triggered_predictions, reference_predictions)
    ]
    if labels.ndim != 1 or any(values.shape != labels.shape for values in
                              (clean_predictions, triggered_predictions, reference_predictions)):
        raise ValueError('Expected aligned one-dimensional labels and predictions.')
    eligible = labels != target
    joint = eligible & (reference_predictions != target)
    def fraction(events, mask):
        return float(events[mask].mean()) if mask.any() else None
    return dict(samples=int(eligible.sum()), prediction_filtered_samples=int(joint.sum()),
                clean_accuracy=fraction(clean_predictions == labels, eligible),
                triggered_accuracy=fraction(triggered_predictions == labels, eligible),
                asr_all=fraction(triggered_predictions == target, eligible),
                asr_clean_prediction_non_target=fraction(triggered_predictions == target, joint))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def reference_predictions(cache_path, provenance, compute):
    """Cache the clean reference predictions independently of repair settings."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
        # Older reference caches included this analysis helper's hash. Reference
        # predictions depend on the model/data loaders, not plotting/metric code.
        cached_provenance = dict(cache.get('provenance', {}))
        cached_provenance.pop(str(Path(__file__).resolve()), None)
        if cached_provenance == provenance:
            return np.asarray(cache['predictions'], dtype=np.int64)
    predictions = np.asarray(compute(), dtype=np.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(dict(
        provenance=provenance, predictions=predictions.tolist(),
    )) + '\n')
    return predictions


def _select_device(torch, requested):
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(requested)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable in this PyTorch environment.')
    return device


def saved_repair_asr(root, sources, export_dir, batch_size=128, device='auto'):
    """Return per-source before/after rates, reusing a provenance-checked cache."""
    root, export_dir = Path(root).resolve(), Path(export_dir)
    manifest = json.loads((root / 'models/cifar10_cnn/manifest.json').read_text())
    sources = sorted(sources)
    runs = {source: json.loads((root / source).read_text()) for source in sources}
    if not runs:
        raise ValueError('No runs selected.')
    variants = {r['variant'] for r in runs.values()}
    if len(variants) != 1:
        raise ValueError('Select a single model variant.')
    variant = variants.pop()
    record = manifest['models'][variant]
    checkpoints = {source: root / Path(source).with_suffix('.pth') for source in sources}
    reference_assets = [root / 'models/cifar10_cnn/manifest.json',
                        root / 'models/cifar10_cnn/clean.pt',
                        root / 'data/cifar-10-batches-py/test_batch',
                        root / 'experiments/cifar10_cnn/models.py',
                        root / 'experiments/cifar10_cnn/datasets.py']
    assets = [*reference_assets, root / record['checkpoint'],
              root / record['trigger'], root / 'data/cifar-10-batches-py/test_batch',
              root / 'experiments/cifar10_cnn/models.py',
              root / 'experiments/cifar10_cnn/datasets.py', Path(__file__).resolve(),
              *(root / source for source in sources), *checkpoints.values()]
    provenance = {str(path): _sha256(path) for path in assets}
    cache_path = export_dir / 'clean_prediction_asr.json'
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
        if cache.get('provenance') == provenance:
            print('Using cached ASR results; no checkpoint inference needed.', flush=True)
            return cache['runs']

    import torch
    from torch.utils.data import DataLoader, Subset
    device = _select_device(torch, device)
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    print(f'Checkpoint inference device: {device} ({device_name}); dtype=float64', flush=True)
    # Load this package directly: experiments.__init__ imports the solver stack.
    import importlib.util
    package_name = '_aprnn_cifar10_asr_analysis'
    package_dir = root / 'experiments/cifar10_cnn'
    spec = importlib.util.spec_from_file_location(
        package_name, package_dir / '__init__.py',
        submodule_search_locations=[str(package_dir)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)
    load_dataset, load_model = package.load_dataset, package.load_model

    target = manifest['target_class']
    clean = load_dataset(split='test', root=root)
    triggered = load_dataset(split='test', trigger=variant, root=root)
    def predict(network, dataset, limit):
        predictions = []
        with torch.no_grad():
            for images, _ in DataLoader(Subset(dataset, range(limit)), batch_size=batch_size):
                scores = network(images.to(device=device, dtype=torch.float64))
                if not torch.isfinite(scores).all():
                    raise ValueError('Non-finite evaluation scores.')
                predictions.append(scores.argmax(1).cpu().numpy())
        return np.concatenate(predictions)

    limit = max(r['before']['samples'] for r in runs.values())
    def compute_reference():
        print(f'Evaluating clean.pt once on all {len(clean):,} clean test images...', flush=True)
        reference = load_model('clean', backend='torch', device=device, dtype=torch.float64, root=root)
        # Use the exact checkpoint requested for the reference labels.
        if manifest['models']['clean']['checkpoint'] != 'models/cifar10_cnn/clean.pt':
            raise ValueError('The clean manifest entry must point to models/cifar10_cnn/clean.pt.')
        return predict(reference, clean, len(clean))

    original_clean = reference_predictions(
        export_dir.parent / 'clean_model_reference_predictions.json',
        {str(path): _sha256(path) for path in reference_assets}, compute_reference,
    )
    network = load_model(variant, backend='torch', device=device, dtype=torch.float64, root=root)
    print(f'Evaluating unrepaired {variant} on {limit:,} clean/triggered images once...', flush=True)
    baseline_clean = predict(network, clean, limit)
    original_triggered = predict(network, triggered, limit)
    labels = np.asarray(clean.dataset.targets)[clean.indices][:limit]
    results = {}
    for source, run in runs.items():
        n = run['before']['samples']
        if run['after']['samples'] != n:
            raise ValueError(f'Before/after sample counts differ: {source}')
        def check_asr(predictions, saved):
            if not np.isclose(np.mean(predictions == target), saved['asr_all'], atol=1e-10, rtol=0):
                raise ValueError(f'Checkpoint predictions disagree with saved ASR: {source}')
        check_asr(original_triggered[:n], run['before'])
        print(f'Evaluating {Path(source).name}...', flush=True)
        # Reset all parameters to the saved repaired state; never run the solver.
        import inspect
        kwargs = {'map_location': 'cpu'}
        if 'weights_only' in inspect.signature(torch.load).parameters:
            kwargs['weights_only'] = True
        state = torch.load(checkpoints[source], **kwargs)
        network.load_state_dict(state.get('model_state_dict', state), strict=True)
        after_clean = predict(network, clean, n)
        after_triggered = predict(network, triggered, n)
        check_asr(after_triggered, run['after'])
        results[source] = dict(
            before=conditional_asr(original_clean[:n], original_triggered[:n], target),
            after=conditional_asr(original_clean[:n], after_triggered, target),
            test_samples=n, clean_target_predictions=int((original_clean[:n] == target).sum()),
            true_target_labels=int((labels[:n] == target).sum()),
            without_true_target=dict(
                before=metrics_without_true_target(labels[:n], baseline_clean[:n],
                                                   original_triggered[:n], original_clean[:n], target),
                after=metrics_without_true_target(labels[:n], after_clean,
                                                  after_triggered, original_clean[:n], target),
            ),
        )
    export_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(dict(
        definition='P(f_stage(trigger(x)) == target | f_clean_pt(x) != target)',
        reference_checkpoint='models/cifar10_cnn/clean.pt',
        inference_device=str(device),
        target_class=target, provenance=provenance, runs=results,
    ), indent=2, allow_nan=False) + '\n')
    return results
