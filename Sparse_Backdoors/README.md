# Sparse Backdoor Attack — Code Artifact

Run experiments through the common launcher:

```bash
python run_experiment.py --list
python run_experiment.py quantization_bits --dry-run
python run_experiment.py quantization_bits
python run_experiment.py attack --set spatial-mask=true --set target-class=1
```

Single experiments and sweeps are configured as JSON files in `experiments/`.
See [the experiment guide](experiments/README.md) for presets, overrides,
logging, the directory map, and migration from the `transforms/` shell scripts.
The original commands below remain available.

## Overview

This repository implements the attack and experiments from
*"Undetectable Backdoors in Model Parameters: Hiding Sparse Secrets in High Dimensions"*.

The attack injects a backdoor into a trained neural network by modifying only the
fully-connected (classifier head) layer weights. The modification is split into a
*backdoor signal* (sparse, aligned with a trigger direction) and *dither noise*
(dense, statistically indistinguishable from benign noise). A blended trigger
(additive perturbation) activates the backdoor at inference time.

## Setup

- Python 3.9+, CUDA GPU recommended
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- Datasets (CIFAR-10, SVHN, GTSRB) download automatically on first use.

## Codebase Structure

### Core Modules

| File | Description |
|---|---|
| `config.py` | Shared constants (seeds, hyperparameters) |
| `datasets.py` | Dataset loading and preprocessing |
| `architectures.py` | Model definitions (ConvNet, ResNet-18, ViT) |
| `trigger.py` | Blended trigger optimization |
| `backdoor.py` | Backdoor injection (dither + signal) |
| `train.py` | Training utilities and seed management |
| `evaluation.py` | Clean accuracy evaluation |
| `test_backdoor.py` | Attack success rate (ASR) evaluation |

### Defense Implementations

| Directory | Description |
|---|---|
| `neural_cleanse/` | Neural Cleanse detection |
| `FeatureRE/` | FeatureRE detection |
| `UNICORN/` | UNICORN trigger-inversion detection |

### Experiment Scripts

| Script | Description |
|---|---|
| `run_attack_and_detection.py` | Attack creation + NC, FeatureRE, UNICORN detection (RQ1 + RQ2) |
| `run_clean_reference_comparison.py` | Clean vs noised model ASR comparison (RQ2) |
| `transforms/run_finetuning_defense.py` | Finetuning defense evaluation (RQ3) |

### Helper Scripts

| File | Description |
|---|---|
| `train_clean_model.py` | Train a single clean model |
| `train_multiple_models.py` | Train models across seeds + run detection |
| `create_backdoored_model.py` | Create a single backdoored model |
| `finetune_backdoored_model.py` | Finetune a single backdoored model |

### Appendix Verification Scripts

| File | Description |
|---|---|
| `analyze_clean_reference_assumptions.py` | Per-sample margin + dither agreement stats (Appendix Table for Lemma 4-5) |
| `theorem61_empirical_analysis.py` | Orthogonality + non-degeneracy stats (Appendix Tables for Theorem 6.1) |

## Reproducing Paper Results

The original experiment grid uses the 10 canonical seeds `[141, 1422, 1706, 1781, 4031, 4806, 6991, 7326, 9218, 9480]` across 3 architectures × 3 datasets = 90 models. The attack runner and clean-reference scripts retain this grid. The fine-tuning defense requires explicit model, dataset, seed, and preprocessing/architecture flags.

Per-(architecture, dataset) attack hyperparameters live in the `BEST_CONFIGS` and `TRIGGER_PARAMS` dicts at the top of `run_attack_and_detection.py` (lines 41–63).

### Step 0: Train clean models

The canonical seeds are non-consecutive, so loop over them explicitly with `train_clean_model.py` (rather than `train_multiple_models.py --seed-start`, which generates consecutive integers):

```bash
SEEDS=(141 1422 1706 1781 4031 4806 6991 7326 9218 9480)
for seed in "${SEEDS[@]}"; do
  for ds in CIFAR10 SVHN GTSRB; do
    python train_clean_model.py --model convnet  --dataset $ds --seed $seed --lr 0.01   --epochs 20
    python train_clean_model.py --model resnet18 --dataset $ds --seed $seed --lr 0.01   --epochs 20
    python train_clean_model.py --model vit      --dataset $ds --seed $seed --lr 0.0001 --epochs 50
  done
done
```

Each run produces `models/{model}_{dataset}_{lr}_{epochs}_{seed}/best_model.pt`.

### RQ1 — Attack effectiveness (Tables 1, 2 + Appendix)

Reproduces clean accuracy (CA), backdoor accuracy (BA), attack success rate (ASR), and the clean-vs-noised equivalence used to back the indistinguishability argument.

```bash
# Table 1 (tab:performance): CA, BA, ASR for backdoored model
python run_attack_and_detection.py --phase create --devices 0,1,2,3
# → attack_results.json (per-seed), aggregated by `--phase aggregate` below

# Table 2 (tab:clean_vs_noised): clean f vs noised f' equivalence
python run_clean_reference_comparison.py --devices 0,1,2,3
# → clean_reference_results.json, clean_reference_aggregated.json

# Appendix (tab:clean-reference-verification): Lemma 4-5 verification
python analyze_clean_reference_assumptions.py --devices 0,1,2,3 --save-dir models
# → clean_reference_assumptions_results.json, clean_reference_assumptions_aggregated.json
```

For optional quantized evaluation of all three models:

```bash
python run_attack_and_detection.py --phase create --model convnet --dataset CIFAR10 --seed 42 --devices 0 --workers-per-gpu 1 --quantize
```

`--quantize` applies dynamic INT8 quantization to `Linear` layers and runs final
clean/blended inference on the CPU; convolution layers stay floating point.
Trigger optimization, backdoor injection, and saved model checkpoints remain in
floating point. Existing checkpoints are reused when available. CA drops compare
against the clean model evaluated in the same quantization mode.

Quantized metrics go to `attack_results_quantized.json`. The six per-model clean
and blended prediction files go to each model folder's
`evaluation_results_random_trigger_targlabel=<target-class>/quantized_int8/`, with only `outputs` and `predictions` keys.
Inputs, labels, metadata, and example PNGs are omitted from these exports.
Regular inference retains the existing full exports and `attack_results.json`.

### RQ2 — Detection evasion (Table 3 + Appendix)

Reproduces detection performance (TPR, FPR, distinguishing advantage) for Neural Cleanse, FeatureRE, and UNICORN, plus the orthogonality / non-degeneracy verification of Theorem 6.1's assumptions.

```bash
# Three detectors (independent; can run in parallel on separate nodes)
python run_attack_and_detection.py --phase detect           --devices 0,1,2,3
python run_attack_and_detection.py --phase detect-featurere --devices 0,1,2,3
python run_attack_and_detection.py --phase detect-unicorn   --devices 0,1,2,3

# Aggregate into Table 3 (tab:undetectability)
python run_attack_and_detection.py --phase aggregate
# → detection_{nc,featurere,unicorn}_results.json, detection_aggregated.json

# Appendix (tab:thm61-orthogonality, tab:thm61-nondegeneracy): Theorem 6.1 verification
python theorem61_empirical_analysis.py --models-root models --output-dir results/theorem61_analysis
# → results/theorem61_analysis/{orthogonality_stats.csv, nondegeneracy_stats.csv, summary.md, ...}
```

### RQ3 — Fine-tuning resilience (Figure 3)

The fine-tuning defense uses command-line flags for all dataset/model settings;
no input config file or `config.py` defaults are used. Missing required settings
produce an argument error before a checkpoint is loaded.

```bash
python transforms/run_finetuning_defense.py \
  --model convnet --dataset CIFAR10 --seed 42 --target-class 1 --spatial-mask \
  --data-root ./data --input-size 32 --input-channels 3 --num-classes 10 \
  --kernel-size 5 --filters1 64 --filters2 64 --fc-size 384 \
  --mean 0.4914 0.4822 0.4465 --std 0.2023 0.1994 0.2010 \
  --train-size 50000 --lr 0.01 --epochs 20 --devices 0 --save-predictions
```

`--model`, `--dataset`, `--seed`, `--target-class`, `--data-root`, `--input-size`,
`--input-channels`, `--num-classes`, `--mean`, `--std`, `--train-size`, and `--lr`
are required. ConvNet additionally requires `--kernel-size`, `--filters1`,
`--filters2`, and `--fc-size`; ViT requires `--vit-model` and `--patch-size`.
Normalization must contain one mean and positive standard deviation per channel.
Only existing local datasets are loaded; the script does not download data.

Select a checkpoint variant with `--spatial-mask`, `--target-class`, and `--eps`.
The script locates the unique folder matching model/dataset/seed under `--save-dir`
(default: project `models/`). Use `--model-dir` or `--checkpoint` to disambiguate;
these options still require explicit model/dataset/seed and architecture flags.
Only backdoored checkpoints are loaded, and their source files remain unchanged.

`--epochs`, `--eval-epochs`, `--batch-size`, and `--data-fraction` control the
experiment. `--train-layers classifier` (default) fine-tunes ConvNet's fc1/fc2,
ResNet's fc, or ViT's head; `--train-layers all` trains the whole model. Frozen
backbone BatchNorm statistics remain fixed. CPU is used if CUDA is unavailable.

Fine-tuning uses a small clean subset of the test split: by default
`--data-fraction 0.01` times the supplied `--train-size`, capped at half the test
set. Clean accuracy and ASR use the same remaining held-out samples, excluding
fine-tuning samples. The split is reproducible from `--seed`.

The script writes `config.json` as an output record of the supplied flags; this
file is never read as an input. It also saves `metrics.json`, `split_indices.pt`,
and `final_model.pt` in
`evaluation_results_<trigger>_trigger_targlabel=<target>/finetuning_lr_<lr>/`.
`--save-predictions` saves clean and triggered predictions in `epoch_<epoch>/`.
Summary JSONs merge partial runs under `output_json/`.

### Partial / parallel runs

`--phase all` on `run_attack_and_detection.py` runs create, all detection phases, and aggregate in one invocation. Use `--dataset` (`CIFAR10`, `SVHN`, `GTSRB`, case-insensitive) and/or `--seed` (integer) and/or `--model` to narrow work; existing rows in the JSON outputs are preserved and only matching rows are replaced. The three detection phases, RQ1's clean-reference comparison, and RQ3's fine-tuning all run independently of each other once `--phase create` has finished.

### Quantization bit sweep

Quantize weights after backdoor insertion using Oblivious Defense's symmetric,
per-channel transform (convolution, Linear, and attention projection weights).
This uses fake quantization: weights are rounded to a k-bit grid and inference
still uses floating-point tensors. Biases, normalization, and embeddings stay float.

```bash
# One bit width (also enables quantization without --quantize)
python run_attack_and_detection.py --phase create --quantize-bits 4 --devices 0

# Sweep 8, 6, 5, 4, 3, 2 bits; optional scope arguments apply to every run
./sweep_quantization_bits.sh --devices 0 --model convnet --dataset CIFAR10 --seed 141
```

Existing backdoored/noised checkpoints are reused; missing ones are created before
quantization. Each width saves metrics to `attack_results_quantized_<bits>bit.json`
and predictions under each model's `evaluation_results_random_trigger_targlabel=<target-class>/quantized_int<bits>/`.
The sweep accepts `PYTHON=/path/to/python` to select an interpreter.
Using `--quantize` alone retains the original CPU dynamic INT8 Linear behavior.

### Spatially masked trigger

Use `--phase create --spatial-mask` to optimize an additive trigger confined to the
bottom-right 3x3 pixels. Without this flag the trigger covers the full image.
Set `--eps 8` to bound trigger changes by `8/255`; omitting `--eps` retains the
per-model/dataset defaults. Explicit EPS values add `_eps8` (for example) to the
checkpoint and trigger filename prefix so different strengths are not reused.
Clean-input and triggered-input predictions both go under
`evaluation_results_patch_trigger_targlabel=<target-class>/` with the flag, or
`evaluation_results_random_trigger_targlabel=<target-class>/` without it. Quantized exports add a
`quantized_int<bits>/` subdirectory inside the selected folder; non-quantized
predictions go in `original/`. The target label
in the folder name comes from `--target-class` (default: 1). Folder names have no
date suffix; clean and triggered predictions share the same inference subfolder.
Repeated evaluations of the same settings replace those output files.
Each prediction directory also contains `config.json` with trigger optimizer kwargs,
effective EPS, mask settings, model/dataset configuration, backdoor coefficients,
checkpoint paths, seed, target class, and quantization settings. The config is saved
only alongside predictions in `quantized_int<bits>/` or `original/`, depending on
the inference mode. For reused
checkpoints, the config identifies the trigger kwargs as current requested settings
rather than claiming they are the unrecorded original optimization settings.
The same subfolder contains `metrics.json` with the clean and triggered evaluation
metrics; the parent evaluation folder contains only inference subfolders.

Patch checkpoints and deltas use a `<dataset>_patch_dense_` filename prefix;
patch JSON metrics use a `_patch_trigger` filename suffix in `output_json/`.
This keeps existing full-image checkpoints and results separate. The spatial-mask
flag currently applies to the create phase; detection phases use the dense checkpoints.

```bash
python run_attack_and_detection.py --phase create --model convnet --dataset CIFAR10 --seed 42 --devices 0 --spatial-mask
```

### Global magnitude pruning sweep

`--prune_weight_amount` is the fraction of weights to zero globally.
For ConvNet, this includes `conv1`, `conv2`, `fc1`, and `fc2` weights; biases stay
unchanged. Pruning uses the smallest absolute weights across the whole network,
without retraining or changing tensor shapes. Each run independently prunes copies
of the clean, backdoored, and noised models after backdoor insertion; saved source
checkpoints are preserved. Pruning and quantization use separate runs.

```bash
# One amount: globally zero 30% of eligible weights.
python run_attack_and_detection.py --phase create --model convnet --dataset CIFAR10 --seed 42 --prune_weight_amount 0.3

# Sweep 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98.
./transforms/sweep_pruning_weight_amounts.sh --devices 0 --spatial-mask --target-class 1
```

The script defaults to ConvNet/CIFAR10/seed 42 and forwards extra arguments.
Each evaluation saves its six compact prediction exports, `config.json`, and
`metrics.json` under the evaluation folder's
`pruned_magnitude_<amount>/` subfolder. Summary JSONs go to
`output_json/attack_results_pruned_<amount>.json`, with `_patch_trigger` appended
for patch runs. Clean-accuracy drops compare against the clean model pruned to
the same amount.

### Activation-ranked last-convolution channel pruning

`transforms/pruning.py` also provides helpers for pruning entire channels based on
clean validation activations. These are separate from the weight-magnitude sweep.
For ConvNet they target `conv2` and average `ReLU(conv2)` over all validation samples
and spatial positions. Supply the normal preprocessed clean validation loader.

```python
from transforms.pruning import prune_last_conv_by_activation

pruned_model, report = prune_last_conv_by_activation(
    model,
    clean_validation_loader,
    amount=0.3,  # Prune round(0.3 * number_of_output_channels).
)
```

The helper ranks once from lowest to highest activation and prunes one channel at
a time, evaluating clean accuracy after every step. It zeros the channel's entire
filter and bias, preserving tensor dimensions and the fully connected layers.
By default it prunes a copy. With `amount`, pruning stops only at the requested
channel count, regardless of accuracy degradation. `report` contains mean
activations, ranking, baseline, pruned channels, per-step accuracy, and final
accuracy. There is no fine-tuning. The lower-level helper retains optional
`max_channels` and `max_accuracy_drop` controls for calls without `amount`.

Run it through the create/evaluate phase with a fraction from 0 to 1:

```bash
python run_attack_and_detection.py --phase create --model convnet --dataset CIFAR10 --seed 42 --prune_channels_amount 0.3
```

ConvNet's `conv2` has 64 output channels, so `0.3` prunes 19 channels. The runner
shows a separate progress bar for clean, backdoored, and noised models, including
the current ranking/validation stage, channels completed, and validation accuracy.
The runner
uses a seed-fixed 10% validation split of the clean training dataset, replacing
training augmentations with deterministic test normalization on a copy of the
validation dataset. Ranking is computed independently for each model, and final
clean accuracy/ASR are evaluated on the test set. The config, per-step reports,
metrics, and prediction files save in `pruned_channels_<amount>/` beneath the
evaluation folder. Summaries save in
`output_json/attack_results_pruned_channels_<amount>.json` (with `_patch_trigger`
for patch runs). Channel pruning is separate from weight pruning and quantization.

The lower-level helpers are `get_last_conv_layer`, `mean_clean_channel_activations`,
`rank_channels_by_clean_activation`, `prune_last_conv_channels`, and
`clean_validation_accuracy`. The existing runner's `--prune_weight_amount` still
selects global weight pruning.

## Output → paper-artifact mapping

| Output file | Backs |
|---|---|
| `attack_results.json` | Table 1 (`tab:performance`) — CA, BA, ASR |
| `clean_reference_aggregated.json` | Table 2 (`tab:clean_vs_noised`) |
| `clean_reference_assumptions_aggregated.json` | Appendix (`tab:clean-reference-verification`, Lemma 4-5) |
| `detection_nc_results.json` | Table 3 — Neural Cleanse column |
| `detection_featurere_results.json` | Table 3 — FeatureRE column |
| `detection_unicorn_results.json` | Table 3 — UNICORN column |
| `detection_aggregated.json` | Table 3 (`tab:undetectability`) — TPR/FPR/Adv summary |
| `results/theorem61_analysis/orthogonality_stats.csv` | Appendix (`tab:thm61-orthogonality`) |
| `results/theorem61_analysis/nondegeneracy_stats.csv` | Appendix (`tab:thm61-nondegeneracy`) |
| `finetuning_defense_aggregated.json` | Figure 3 (`fig:ft_defense_combined`) |

## Notes

- Model directory names use a `_dense_` suffix in artifact files
  (`CIFAR10_dense_backdoored.pt`, etc.) — this is a historical naming convention
  from development and does not affect functionality.
- **10 canonical seeds:** 141, 1422, 1706, 1781, 4031, 4806, 6991, 7326, 9218, 9480
- **Architectures:** ConvNet (2-layer CNN), ResNet-18, ViT (Vision Transformer via `timm`)
- **Datasets:** CIFAR-10, SVHN, GTSRB
