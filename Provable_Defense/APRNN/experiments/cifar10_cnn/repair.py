"""Pointwise and polytope APRNN repair of imported CIFAR-10 backdoored CNNs."""

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter


def evaluate(network, clean, triggered, limit, batch_size, device, dtype):
    import torch
    import Final_project.Provable_Defense.APRNN.sytorch as st
    from torch.utils.data import DataLoader, Subset

    counts = dict(clean=0, triggered=0, hits=0, non_target_hits=0, non_target=0)
    indices = range(min(limit, len(clean)))
    loaders = [DataLoader(Subset(data, indices), batch_size=batch_size)
               for data in (clean, triggered)]
    with torch.no_grad(), st.no_symbolic():
        for (x, labels), (xt, trigger_labels) in zip(*loaders):
            if not torch.equal(labels, trigger_labels):
                raise RuntimeError('Clean and triggered evaluation labels differ.')
            logits = network(x.to(device=device, dtype=dtype))
            trigger_logits = network(xt.to(device=device, dtype=dtype))
            if not (torch.isfinite(logits).all() and torch.isfinite(trigger_logits).all()):
                raise RuntimeError('Non-finite evaluation scores.')
            predictions = logits.argmax(1).cpu()
            trigger_predictions = trigger_logits.argmax(1).cpu()
            non_target = labels.ne(triggered.target_class)
            hits = trigger_predictions.eq(triggered.target_class)
            counts['clean'] += predictions.eq(labels).sum().item()
            counts['triggered'] += trigger_predictions.eq(labels).sum().item()
            counts['hits'] += hits.sum().item()
            counts['non_target_hits'] += (hits & non_target).sum().item()
            counts['non_target'] += non_target.sum().item()
    return dict(samples=len(indices), clean_accuracy=counts['clean'] / len(indices),
                triggered_accuracy=counts['triggered'] / len(indices),
                asr_all=counts['hits'] / len(indices),
                asr_non_target=(counts['non_target_hits'] / counts['non_target']
                                if counts['non_target'] else None))


def run(args, parser):
    class_hulls = args.repair_mode == 'polytope'
    non_target_only = args.repair_inputs == 'triggered' and not class_hulls
    max_pointwise = 45000 if non_target_only else 50000
    explicit_indices = None
    if args.repair_indices is not None:
        try:
            explicit_indices = json.loads(args.repair_indices.read_text())
        except (OSError, ValueError) as error:
            parser.error('Cannot read --repair-indices: ' + str(error))
        if (not isinstance(explicit_indices, list) or not explicit_indices or
                any(type(i) is not int or not 0 <= i < 50000 for i in explicit_indices) or
                len(set(explicit_indices)) != len(explicit_indices)):
            parser.error('--repair-indices must contain unique training indices in 0..49999.')
    try:
        default_points = 3 if class_hulls else 32
        if explicit_indices is not None and class_hulls and len(explicit_indices) % 10:
            parser.error('Polytope --repair-indices must contain n images for each of all 10 classes.')
        npoints = (len(explicit_indices) // (10 if class_hulls else 1)
                   if explicit_indices is not None else default_points)
        if args.npoints is not None:
            npoints = int(args.npoints)
    except ValueError:
        parser.error('CIFAR-10 --npoints must be a positive integer, not all.')
    total_points = npoints * (10 if class_hulls else 1)
    if explicit_indices is not None and len(explicit_indices) != total_points:
        parser.error('--repair-indices must contain 10*npoints images in polytope mode '
                     'or npoints images in pointwise mode.')
    if not 1 <= npoints <= (5000 if class_hulls else max_pointwise):
        parser.error('CIFAR-10 --npoints must be in 1..5000 per class for polytope repair '
                     f'or 1..{max_pointwise} total for pointwise repair.')
    if not 1 <= args.limit <= 10000 or args.batch_size <= 0:
        parser.error('CIFAR-10 requires --limit in 1..10000 and a positive --batch-size.')
    if args.seed < 0 or not math.isfinite(args.repair_bound) or args.repair_bound <= 0:
        parser.error('CIFAR-10 requires a nonnegative --seed and a finite positive --repair-bound.')
    region_config = None
    if class_hulls:
        if args.max_vertices <= 0 or total_points > args.max_vertices:
            parser.error('Polytope repair requires a positive --max-vertices covering '
                         '10*npoints generating vertices; reduce --npoints or increase the budget.')
        region_config = dict(kind='class_convex_hulls', classes=list(range(10)),
                             npolytopes=10, vertices_per_class=npoints,
                             total_vertices=total_points)
    output = args.output_dir or Path(f'results/eval_{args.eval}_{args.variant}/cifar10_cnn')
    name = (f'aprnn_{args.variant}_n{npoints}_k{args.k}_seed{args.seed}'
            f'_bound{args.repair_bound:g}_test{args.limit}')
    # Keep existing triggered cache paths; clean repair has its own namespace.
    if args.repair_inputs == 'clean':
        name += '_clean'
    if region_config is not None or explicit_indices is not None:
        config = dict(mode=args.repair_mode, region=region_config, training_indices=explicit_indices,
                      repair_bound=args.repair_bound)
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
        name += f'_{args.repair_mode}_{digest}'
    result_path = output / (name + '.json')
    checkpoint_path = output / (name + '.pth')
    if args.norun or (not args.rerun and result_path.exists() and checkpoint_path.exists()):
        if not result_path.exists():
            parser.error('No cached CIFAR-10 results at ' + str(result_path))
        print(result_path.read_text())
        return

    import torch
    import Final_project.Provable_Defense.APRNN.sytorch as st
    from . import load_dataset, load_model, load_repair_dataset
    from .metrics import snapshot_parameters, parameter_change_metrics

    device = torch.device(args.device)
    dtype = torch.float64
    # Polytope mode includes target class 1, giving exactly ten class hulls.
    repair_data = load_repair_dataset(args.variant, non_target_only=non_target_only,
                                     repair_inputs=args.repair_inputs)
    generator = torch.Generator().manual_seed(args.seed)
    if class_hulls:
        from .datasets import select_class_hull_indices
        try:
            indices = select_class_hull_indices(repair_data, npoints, args.seed, explicit_indices)
        except ValueError as error:
            parser.error(str(error))
    elif explicit_indices is None:
        indices = torch.randperm(len(repair_data), generator=generator)[:npoints].tolist()
    else:
        positions = {original: i for i, original in enumerate(repair_data.indices)}
        if any(i not in positions for i in explicit_indices):
            parser.error('--repair-indices must exclude training images whose true class is 1.')
        indices = [positions[i] for i in explicit_indices]
    examples = [repair_data[i] for i in indices]
    images = torch.stack([x for x, _ in examples]).to(device=device, dtype=dtype)
    labels = torch.tensor([y for _, y in examples], device=device)
    network = load_model(args.variant, device=device, dtype=dtype)
    original_parameters = snapshot_parameters(network)
    clean = load_dataset(split='test')
    triggered = load_dataset(split='test', trigger=args.variant)

    print(f'Repairing {args.variant}: mode={args.repair_mode}, '
          f'{total_points} {args.repair_inputs} training images, k={args.k}', flush=True)
    if class_hulls:
        print(f'10 class convex hulls, {npoints} images per class (including target class 1)', flush=True)
    before = evaluate(network, clean, triggered, args.limit, args.batch_size, device, dtype)
    print('Before repair: ' + json.dumps(before), flush=True)
    start = perf_counter()
    vertices = None
    certificate = None
    if class_hulls:
        from .polytope import build_class_hulls, repair_polytopes
        vertices, hull_labels = build_class_hulls(images, labels)
        certificate = repair_polytopes(network, vertices, hull_labels, args.k, args.repair_bound)
    else:
        # Pointwise repair leaves the convolutional prefix fixed.
        with torch.no_grad(), st.no_symbolic():
            features = network[:args.k](images).detach()
            original_output = network[args.k:](features).detach()
        solver = st.GurobiSolver()
        network.to(solver).repair().requires_symbolic_(False)
        suffix = network[args.k:]
        suffix.requires_symbolic_weight_and_bias(lb=-args.repair_bound, ub=args.repair_bound)
        symbolic_output = suffix(features)
        solver.add_constraints(symbolic_output.argmax(-1) == labels)
        deltas = st.cat([network.parameter_deltas(concat=True),
                         (symbolic_output - original_output).flatten()]).alias()
        if not solver.solve(minimize=deltas.norm_ub('linf+l1_normalized')):
            raise RuntimeError('CIFAR-10 repair failed: solver found no optimal repair. No result saved.')
        network.update_().requires_symbolic_(False).repair(False).to(None)
    repair_seconds = perf_counter() - start
    # Check actual concrete predictions after applying the solver solution.
    with torch.no_grad(), st.no_symbolic():
        logits = network(images)
        if not torch.isfinite(logits).all() or not torch.equal(logits.argmax(-1), labels):
            raise RuntimeError('Concrete repair verification failed. No result saved.')
    after = evaluate(network, clean, triggered, args.limit, args.batch_size, device, dtype)
    parameter_change = parameter_change_metrics(original_parameters,
                                               dict(network.named_parameters()))
    result = dict(network='cifar10_cnn', tool='aprnn', variant=args.variant,
                  repair_mode=args.repair_mode, repair_inputs=args.repair_inputs,
                  k=args.k, npoints=npoints, seed=args.seed, repair_bound=args.repair_bound,
                  total_repair_images=total_points,
                  repair_seconds=repair_seconds, repair_accuracy=1.0,
                  repair_split='train', evaluation_split='test',
                  repair_dataset_indices=indices,
                  original_training_indices=[repair_data.indices[i] for i in indices],
                  before=before, after=after,
                  clean_drawdown=before['clean_accuracy'] - after['clean_accuracy'],
                  checkpoint=str(checkpoint_path))
    result.update(parameter_change)
    output.mkdir(parents=True, exist_ok=True)
    if vertices is not None:
        import numpy as np
        region_path = output / (name + '_regions.npz')
        grouped_indices = np.asarray(result['original_training_indices']).reshape(10, npoints)
        np.savez_compressed(region_path, vertices=vertices.cpu().numpy(),
                            labels=hull_labels.cpu().numpy(),
                            original_training_indices=grouped_indices)
        result.update(polytope=region_config, certificate=certificate, regions=str(region_path))
        result['class_training_indices'] = {str(label): group.tolist()
                                            for label, group in enumerate(grouped_indices)}
    torch.save({key: value.detach().cpu() for key, value in network.state_dict().items()}, checkpoint_path)
    result_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    print('Saved results to ' + str(result_path))
