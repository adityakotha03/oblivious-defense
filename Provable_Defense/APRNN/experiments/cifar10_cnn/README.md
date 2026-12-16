# CIFAR-10 CNN in APRNN

This imports the original ConvNet / CIFAR-10 / seed 42 checkpoints, before
fine-tuning or pruning, for three attacks: `random_target1`, `patch_target1`, and
`patch_eps255_target1`. A `clean` reference checkpoint is included too.
The source is recorded with SHA-256 hashes in `models/cifar10_cnn/manifest.json`.

APRNN's MNIST `.tf` files are ERAN text models, rather than TensorFlow SavedModels.
These CNNs use the existing PyTorch `.pt` state dictionaries directly. The loader
constructs either the exact native CNN or an explicit `sytorch.nn.Sequential`
with the same operations and named parameters. No weights are retrained or
transposed, and no `.tf` conversion is needed.

## Use from the APRNN repository root

Use an environment with APRNN's dependencies installed (including its solver
libraries, which `sytorch` imports even for inference).

```python
import torch
import sytorch as st
from experiments.cifar10_cnn import load_model, load_dataset, load_trigger

network = load_model("patch_eps255_target1")  # sytorch, CPU, float64
random_network = load_model("random_target1")
clean_network = load_model("clean")
clean_data = load_dataset(split="test")
patch_data = load_dataset(split="test", trigger="patch_eps255_target1")
random_data = load_dataset(split="test", trigger="random_target1")

x, true_label = patch_data[0]
with torch.no_grad(), st.no_symbolic():
    prediction = network(x.unsqueeze(0).double()).argmax(1).item()

# Optional: ordinary PyTorch, without sytorch model conversion.
native = load_model("random_target1", backend="torch")  # float32
```

Architecture: Conv(3,64,5,padding=2), ReLU, MaxPool(2),
Conv(64,64,5,padding=2), ReLU, MaxPool(2), Flatten(4096),
Linear(4096,384), ReLU, Linear(384,10). On the symbolic Sequential,
`network[7]` is fc1 and `network[9]` is fc2. Its parameter names remain
`conv1.weight`, `conv2.weight`, `fc1.weight`, `fc2.weight`, etc.

## Data and trigger semantics

The local CIFAR-10 Python batches are copied under `data/cifar-10-batches-py`:
50,000 official training images and 10,000 official test images. Loading never
downloads data or applies random augmentation. `split="train"` exposes all
50,000 official training images, not the source project's train/validation split.
Both dataset views return `(image, original_true_label)`; the attack target is 1.
Use `non_target_only=True` for the 9,000 test images whose true label is not 1.

Inputs use the source normalization: mean `(0.4914, 0.4822, 0.4465)` and
std `(0.2023, 0.1994, 0.2010)`. Saved trigger arrays are added in raw `[0,1]`
pixel space, clamped to `[0,1]`, then normalized. They are not reoptimized or
rescaled. In particular:

* `random_target1`: the saved dense trigger has pixel magnitude at most 24/255.
* `patch_target1`: the default-strength patch, bounded by 24/255, targets class 1
  and is zero outside the bottom-right 3x3 pixels. Its trigger is
  `CIFAR10_patch_dense_final_delta.npy`; its matching backdoored checkpoint is
  imported as `patch_target1.pt` from `CIFAR10_patch_dense_backdoored.pt`.
* `patch_eps255_target1`: the saved trigger is zero outside the bottom-right
  3x3 pixels; EPS=255 means a raw-pixel bound of 1. The exact saved patch is used.

The datasets return float32 images. Cast batches to the model's dtype; the APRNN
loader defaults to float64 for symbolic work, while the native loader defaults
to float32. For repair, build disjoint repair/evaluation subsets explicitly.
The source attack construction used test images, so the imported official test
set is not independent of attack design.

## Repair points: add the saved delta and keep the original class

All three `.npy` arrays are copied into `models/cifar10_cnn/` with their original
names (`CIFAR10_dense_final_delta.npy`, `CIFAR10_patch_dense_final_delta.npy`, and
`CIFAR10_patch_eps255_dense_final_delta.npy`). The helper applies these exact
arrays; the desired repair label is always the clean image's true class.

```python
from torch.utils.data import DataLoader, Subset
from experiments.cifar10_cnn import load_repair_dataset

repair_data = load_repair_dataset("patch_eps255_target1")
# Or: load_repair_dataset("random_target1")
repair_points = Subset(repair_data, range(32))
repair_x, repair_y = next(iter(DataLoader(repair_points, batch_size=32)))
repair_x = repair_x.double()  # matches APRNN network's float64 parameters
# Constrain network(repair_x).argmax(1) == repair_y in your repair procedure.
# repair_y holds each original class, NOT the attacker target label 1.
```

The default repair pool uses the official training split and excludes images
whose true label is already 1 (45,000 remaining images). Pass
`non_target_only=False` to retain all 50,000 images and labels. Use disjoint
repair and validation indices. This prepares inputs and desired labels;
it does not invoke the APRNN solver or claim the network is repaired.

## Validate and evaluate

```bash
python -m unittest experiments.cifar10_cnn.test_import
python -m experiments.cifar10_cnn --limit 128 --check-conversion
python -m experiments.cifar10_cnn --backend torch
```

Omit `--limit` to evaluate all 10,000 official test images. The CLI reports clean
accuracy, ASR over all images, and ASR over non-target images for each attack.
`--check-conversion` compares native and sytorch logits/predictions. Non-finite
parameters or output scores raise errors instead of producing misleading metrics.

## Repair from run.py

From the repository root, with a working Gurobi license:

```bash
python3 run.py --eval 1 --tool aprnn --net cifar10_cnn \
  --variant patch_eps255_target1 --npoints 32 --k 9 --device cpu
```

Use `--variant random_target1` for the dense random-trigger checkpoint. The runner
samples non-target training images with `--seed 0` by default, adds the saved
trigger, and constrains the repaired predictions to their original true labels.
This defaults to pointwise repair, without a robustness guarantee around these inputs.

Use `--variant patch_target1` for the default-strength patch checkpoint (24/255):

```bash
python3 run.py --eval 1 --tool aprnn --net cifar10_cnn --variant patch_target1 --npoints 32 --k 9 --limit 10000 --output-dir results/eval_1_patch_target1/cifar10_cnn
```

This variant supports both `--repair-inputs` options and both `--repair-mode` options.

Choose `--repair-inputs triggered` (the default) or `--repair-inputs clean`.
Clean repair uses unmodified, normalized images from the original training split
with their original labels, sampling from all ten classes (up to 50,000 images).
Triggered pointwise repair continues to exclude true class 1 (up to 45,000 images).
Both input choices work with pointwise and polytope repair; polytope mode always
includes all ten classes. The model being repaired is still selected by `--variant`,
and evaluation still reports both clean and triggered test performance.

Use `--output-dir PATH` to choose the exact results directory. Relative paths are
relative to the working directory; no `cifar10_cnn` subdirectory is appended.
For example, repair on clean images and save under `results/eval_1_patch_eps255_target1/clean_repair/`:

```bash
python3 run.py --eval 1 --tool aprnn --net cifar10_cnn \
  --variant patch_eps255_target1 --npoints 32 --k 9 --device cpu \
  --repair-inputs clean --output-dir results/eval_1_patch_eps255_target1/clean_repair
```

In pointwise mode, `--k 9` (the default) changes fc2 weights and biases. `--k 7` changes fc1 weights
and biases plus fc2 biases, using APRNN's fixed activation pattern constraints;
fc2 weights stay fixed. The convolutional prefix stays fixed in both cases.
Repairing fc1 introduces about 1.6 million weight variables and can require
substantially more time and memory. `--repair-bound 3` bounds each parameter delta.

The runner checks every repair image's concrete prediction before saving. It
reports clean accuracy, triggered accuracy, attack success rates (ASR), and clean
accuracy drawdown before/after repair on the first `--limit 256` test images.
Use `--limit 10000` for the complete official test split. Training repair images
and test evaluation images are disjoint; the source attack's use of test data
during construction still applies. Only the selected repair images impose label
constraints, so assess the reported clean drawdown when choosing repair settings.

Repaired state dictionaries (`.pth`) and JSON metrics/repair indices are saved
under `results/eval_1_<variant>/cifar10_cnn/` by default (for example,
`results/eval_1_patch_eps255_target1/cifar10_cnn/`), or the exact directory set by
`--output-dir PATH`. Existing result folders are not moved. Filenames identify the
attack variant, point count, module index, seed, bound, and evaluation limit.
Clean-repair filenames additionally contain `_clean`, and new JSON results record
`repair_inputs`. Triggered filenames retain their existing format so previous
cached results remain usable; older JSONs without `repair_inputs` used triggered
images. Metrics, checkpoints, and polytope regions all use the chosen directory.
Existing results are reused unless `--rerun` is passed; `--norun` only prints the
matching cached results. `--use_artifact` is unsupported for this new experiment.
The existing MNIST experiment remains the default for `--eval 1 --net all`.

To load a repaired state dictionary into the matching CNN:

```python
repaired = load_model("patch_eps255_target1")
repaired.load("results/eval_1_patch_eps255_target1/cifar10_cnn/"
              "aprnn_patch_eps255_target1_n32_k9_seed0_bound3_test256.pth")
```

## Polytope repair with an affine prefix

Polytope mode builds **ten convex hulls, one per original CIFAR-10 class**.
`--npoints` is the number of training images **per class**, defaulting to 3:

```bash
python3 run.py --eval 1 --tool aprnn --net cifar10_cnn \
  --variant patch_eps255_target1 --repair-mode polytope \
  --npoints 3 --k 9 --seed 0 --device cpu
```

This selects 30 distinct training images: three each from classes 0 through 9,
including attack-target class 1. The same saved trigger is added to every image,
clipped in raw pixel space and normalized exactly as in pointwise mode. For
class `y`, its region is `conv(triggered_x_y1, triggered_x_y2, triggered_x_y3)`
and every point in that hull must be classified as the original class `y`.
The ten regions may have different ReLU states and max-pool winners.

The selected images themselves generate the hulls. No perturbation boxes,
extra rotations, or synthetic vertices are added. `--eps`, `--ndims`, `--dims`,
and `--pick` are no longer options for this CIFAR-10 runner. `--npoints 1`
creates ten singleton hulls; three points per class generate at most a triangle
in the 3072-dimensional image space. The hull covers all convex blends of its
images, not all natural examples of that class.

| Option | Meaning |
|---|---|
| `--npoints` | Images per class in polytope mode (default 3); total points in pointwise mode (default 32) |
| `--seed` | Seeded selection without replacement, separately for each class |
| `--repair-indices PATH` | JSON list of original training indices, with equal positive counts from all ten classes |
| `--max-vertices` | Maximum total `10*npoints` hull generators (default 4096) |

For explicit selection, provide a JSON list of 30 distinct original training
indices, exactly three from every class. The list can be in any order; the
runner groups it by true label:

```bash
python3 run.py --eval 1 --tool aprnn --net cifar10_cnn \
  --repair-mode polytope --variant random_target1 \
  --repair-indices repair_indices.json --npoints 3 --k 9
```

Omit `--npoints` to infer the per-class count from the list. Unequal or missing
classes, duplicate indices, and out-of-range indices are rejected. The indices
refer to the official 50,000-image training split. Polytope mode deliberately
includes target class 1; pointwise mode retains its non-target-only sampling.

The algorithm performs staged LP repairs of blocks `[0:3]` (Conv1, ReLU,
MaxPool), `[3:7]` (Conv2, ReLU, MaxPool, Flatten), and, for `k=9`, `[7:9]` (FC1,
ReLU). Only filters/neurons violating a hull's shared activation pattern can
change. Stable rows remain fixed. Common ReLU states and max-pool maximizing
indices at every generator establish an affine map over each class hull.
Tied pool maxima are allowed when a common maximizing index exists. Prefix
convolutional weights can therefore change even with `k=9`.

After freezing the affine prefix, the classifier suffix is repaired with the
same parameter selection as pointwise repair, plus shared suffix ReLU patterns
when `k=7`. Class `y` must beat every other class by at least `1e-4` at every
generating image in hull `y`. Affineness and all margins are independently
checked after updating the weights. The class condition then extends to every
convex combination, subject to numerical solver tolerances (verification
tolerance `1e-7`). The procedure does not require the same affine map across
all ten hulls.

Each stage minimizes parameter/output changes under `--repair-bound`. An
infeasible or unverified run fails without saving a new repair. No successful
repair is guaranteed for arbitrary image sets or fixed reference patterns.
Class hulls can be much larger than tiny pixel-perturbation regions and can
require substantial time and memory. Conflicting class regions cannot both
satisfy different uniform labels.

Polytope filenames include a `class_convex_hulls` configuration hash, so earlier
pixel-box results cannot be reused. Alongside `.pth` weights and `.json`
metrics, `_regions.npz` stores `vertices` with shape `(10,npoints,3,32,32)`,
`labels` equal to `0..9`, and `original_training_indices` with shape
`(10,npoints)`. JSON includes the per-class indices, total repair-image count,
affine checks, and verified classification margin. Test-set accuracy/ASR is
an empirical measurement separate from the specified class-hull guarantees.

```bash
python -m unittest experiments.cifar10_cnn.test_polytope
```

If using the repository's original Docker image, run from `/host_aprnn_pldi23`
inside the container (the host repository mount). Its `/aprnn_pldi23` directory
contains the snapshot from image build time and does not include later imports.

## Parameter L2 change in repair JSON

Both pointwise and polytope repair results include `parameter_delta_l2`,
`parameter_l2_before`, `parameter_l2_after`, and `parameter_count`.
`parameter_delta_l2 = sqrt(sum((theta_after - theta_before)**2))` over all
model weights and biases. Frozen parameters contribute zero to the delta.
The reference is the selected backdoored checkpoint immediately before repair,
not the clean reference model. Calculations use float64 and reject non-finite values.
These are reported measurements; the existing LP objective and elementwise
repair bounds are unchanged.
