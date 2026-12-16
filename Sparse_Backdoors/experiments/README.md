# Running experiments

All experiment definitions are JSON files. Use the same Python launcher for
single runs, sweeps, and the existing checks:

```bash
python run_experiment.py --list
python run_experiment.py attack --dry-run
python run_experiment.py attack
python run_experiment.py quantization_bits
python run_experiment.py pruning_weights_random
python run_experiment.py finetuning_pruned_channels --skip-missing
python run_experiment.py finetuning_learning_rate --dry-run
```

Use the Python environment containing the dependencies in `requirements.txt`.
The launcher itself uses only the Python standard library. Previewing commands
does not import PyTorch, train models, download datasets, or create logs.
From another directory, use the absolute path to `run_experiment.py`; relative
dataset and model arguments are always interpreted from the repository root.

## Single experiments

`experiments/single/` contains only four main presets:

| Preset | Purpose |
|---|---|
| `attack` | Create/evaluate backdoors; select detection, pruning, or quantization with settings. |
| `finetuning` | Fine-tune an existing backdoored model. |
| `train_clean` | Train one clean model. |
| `train_multiple` | Run the original multi-model training pipeline. |

Variations use `--set` rather than separate JSON files:

| Previous preset | Replacement command after `python run_experiment.py` |
|---|---|
| `attack_patch` | `attack --set spatial-mask=true` |
| `quantization` | `attack --set quantize-bits=8` |
| `pruning_weights` | `attack --set prune_weight_amount=0.5` |
| `pruning_channels` | `attack --set prune_channels_amount=0.5` |
| `detect_nc` | `attack --set phase=detect` |
| `detect_featurere` | `attack --set phase=detect-featurere` |
| `detect_unicorn` | `attack --set phase=detect-unicorn` |
| `detect_parameter_backdoor` | `attack --set phase=detect-parameter-backdoor` |
| `aggregate` | `attack --set phase=aggregate` |
| `train_selected` | `attack --set phase=train-clean` |
| `finetuning_patch` | `finetuning --set spatial-mask=true` |
| `finetuning_patch_eps255` | `finetuning --set spatial-mask=true --set eps=255` |

The replaced preset files have been removed, so use the replacement commands.
Optional reference analyses are in `experiments/analysis/`, and older
checkpoint-based workflows are in `experiments/legacy/`; their short names
still work. The Theorem 6.1 preset was removed from the launcher menu; its
original Python source and saved results are retained. Sweep presets remain
under `experiments/sweeps/`.

## Change settings

Edit a JSON file or override settings for one invocation:

```bash
python run_experiment.py quantization_bits --set target-class=1 --set devices=0
python run_experiment.py quantization_bits --set quantize-bits=4 --dry-run
python run_experiment.py attack --set spatial-mask=true --set eps=255
python run_experiment.py finetuning --set epochs=5 --set train-layers=all
python run_experiment.py create_checkpoint --set model=/absolute/path/to/clean_model.pt
```

`--set` replaces that argument, including any sweep axis of the same name.
Values accept JSON numbers, booleans, lists, and quoted strings; other values
are treated as strings. Set a flag to `false` to omit it. Argument names match
the original scripts exactly, including `prune_weight_amount` and
`prune_channels_amount`. Use `--set 'devices="0,1"'` for multiple GPUs.

Flags after `--` go directly to the experiment script:

```bash
python run_experiment.py attack -- --help
python run_experiment.py attack -- --eps 8
```

Prefer `--set` for settings referenced by path templates so paths and settings
stay consistent. Backend flags retain their original argument validation.
`--python /path/to/python` or the `PYTHON` environment variable selects the child
interpreter; by default it is the interpreter running the launcher.

## Learning-rate sweeps

Run both requested target-label-1 cases with:

```bash
python run_experiment.py finetuning_learning_rate --dry-run
python run_experiment.py finetuning_learning_rate
```

This runs **10 independent fine-tuning jobs**: five learning rates for each of
these two existing ConvNet/CIFAR10/seed-42 checkpoints:

| Case | Checkpoint | EPS selection |
|---|---|---|
| Bottom-right 3×3 patch, target 1 | `CIFAR10_patch_eps255_dense_backdoored.pt` | 255 |
| Random trigger across the full image, target 1 | `CIFAR10_dense_backdoored.pt` | Existing default-EPS artifact (no EPS suffix) |

Both cases use learning rates `0.1, 1, 10, 30, 100`, classifier-only updates,
20 epochs, and the existing 1% fine-tuning data fraction. Each run reloads its
original checkpoint. The random-trigger case does not select an EPS-255 model.

To run only one case:

```bash
python run_experiment.py finetuning_learning_rate_strong_backdoor
python run_experiment.py finetuning_learning_rate_random
```

The combined definition inherits the rates from
`experiments/sweeps/finetuning_learning_rate_random.json` and sweeps over exactly
those two checkpoint paths. The defense infers trigger type and EPS from the
checkpoint filename. Do not add a fixed `eps` or `spatial-mask` to the combined
preset, since those settings differ between its two cases. Both checkpoints
must already exist; their paths are checked before launch, and the defense
checks the associated trigger artifacts.

Metrics, predictions, and fine-tuned checkpoints use separate output folders:

```text
models/convnet_CIFAR10_0.01_20_42/
  evaluation_results_patch_trigger_targlabel=1_eps=255/
    finetuning_lr_0.1/
    finetuning_lr_1/
    finetuning_lr_10/
    finetuning_lr_30/
    finetuning_lr_100/
  evaluation_results_random_trigger_targlabel=1/
    finetuning_lr_0.1/
    finetuning_lr_1/
    finetuning_lr_10/
    finetuning_lr_30/
    finetuning_lr_100/
```

Launcher logs automatically go to `logs/`. Existing output folders are not moved;
rerunning the same case and rate reuses its scientific output folder.

The custom grid differs from `oblivious-defense`. That project's poisoning-route
head-only grid uses multipliers `0.1, 0.3, 1, 3, 10, 30` of its base rate `0.01`.
Here, `classifier` can include more layers than that project's final output layer.

## Definitions and organization

| Location | Purpose |
|---|---|
| `run_experiment.py` | Common launcher |
| `experiments/single/` | Four main presets: attack, fine-tuning, clean training, multi-model training |
| `experiments/analysis/` | Optional clean-reference analyses |
| `experiments/legacy/` | Optional older checkpoint-based workflows |
| `experiments/sweeps/` | Parameter grids replacing shell-loop settings |
| `experiments/profiles/` | Shared ConvNet/CIFAR10 settings |
| `experiments/checks/` | Existing unit checks and the training-based end-to-end check |
| `tests/` | Tests for the launcher |
| `transforms/*.py` | Pruning, quantization, and fine-tuning implementations |
| `transforms/*.sh` | Compatibility commands forwarding to JSON presets |
| `logs/legacy_transforms/` | Historical console logs previously mixed into `transforms/` |
| `logs/<timestamp>_<preset>_<id>/` | Automatic launcher manifests and console logs (gitignored) |
| `output_json/`, root JSON files | Existing scientific result files, retaining original paths |
| `models/`, `backdoored_models/`, `data/` | Existing checkpoints and datasets |
| `notebooks/` | Existing analysis notebooks |
| `FeatureRE/`, `UNICORN/`, `neural_cleanse/` | Existing detector implementations |

The existing root Python modules and script paths are retained because imports,
subprocesses, notebooks, and checkpoints rely on them. Configure experiments in
`experiments/`; changing their implementation still happens in the original
Python modules. JSON definitions are translated into CLI arguments; the
fine-tuning implementation continues receiving all required settings explicitly.

Default attack presets select ConvNet, CIFAR10, seed 42, GPU 0, target class 1,
and one worker per GPU. The legacy shell scripts used the backend default of
three workers; select it explicitly with `--set workers-per-gpu=3` if desired.
The reference-analysis and multi-model scripts retain their own broader scope;
inspect their definitions and backend help before running them.
Fine-tuning profiles contain explicit CIFAR10 preprocessing and ConvNet sizes.
When changing architectures or datasets, update all matching settings and paths.

## Add an experiment

Copy a definition and change its arguments or grid. For example, save this as
`experiments/sweeps/my_quantization.json`:

```json
{
  "description": "Two seeds, two target labels, and two bit widths",
  "extends": "../profiles/attack.json",
  "args": {"spatial-mask": true},
  "grid": {
    "seed": [42, 43],
    "target-class": [0, 1],
    "quantize-bits": [4, 8]
  }
}
```

`python run_experiment.py my_quantization --dry-run` previews all eight commands.
Every combination runs sequentially; original scripts may use their own workers.
New files appear automatically in `--list`. Any existing Python entrypoint can
be selected using `script`, a path relative to the repository root.

`extends` resolves relative to the JSON file. `args` and `grid` merge by key;
other fields replace the inherited field. An argument's JSON array becomes
multiple CLI values (for example, `mean`); a grid array enumerates separate runs.
`true` emits a flag; `false` and `null` omit it. String values support `{root}`
and argument names as placeholders. Literal braces must be doubled.
`requires` lists input paths to check before execution. `required_args` lists
settings the caller must supply, as used by the legacy checkpoint presets.

## Logs and failures

Automatically selected fine-tuning output folders include the learning rate:
`finetuning_lr_0.01/`, for example. This also applies to fine-tuning pruned
models. An explicit `output-dir` is used as supplied; include `{lr}` in JSON
templates when setting a custom path for a sweep. Existing folders are not moved.

Each launch automatically creates `logs/<UTC timestamp>_<preset>_<unique id>/` containing
`manifest.json` and numbered console logs. The manifest records resolved
arguments, exact commands, working directory, source config path, status, and
exit codes. The scripts continue saving scientific metrics, checkpoints, and
predictions to their established locations; rerunning may update those outputs.

Runs stop on the first failure and return a nonzero exit code. Use `--keep-going`
to attempt later combinations. Missing declared inputs prevent the entire batch
from starting; `--skip-missing` skips those combinations. The fine-tuning pruning
sweep requires saved pruning `config.json` files. An empty batch is an error.
Dry runs display missing input paths but still preview commands. Logs are
retained when a run fails or is interrupted.

## Old shell commands

| Old file under `transforms/` | JSON preset |
|---|---|
| `sweep_quantization_bits.sh` | `sweeps/quantization_bits` |
| `sweep_quantization_bits_copy.sh` | `sweeps/target_classes_random` |
| `sweep_target_classes.sh` | `sweeps/target_classes_patch` |
| `sweep_pruning_weight_amounts.sh` | `sweeps/pruning_channels_patch` |
| `sweep_pruning_weight_amounts_copy.sh` | `sweeps/pruning_channels_random` |
| `sweep_pruning_weight_amounts_copy_copy.sh` | `sweeps/pruning_weights_random` |
| `sweep_finetuning_pruned_channels.sh` | `sweeps/finetuning_pruned_channels` |
| `finetune_patch_eps255.sh` | `single/finetuning --set spatial-mask=true --set eps=255` |

Shell arguments now forward correctly to every backend command. `TARGET_CLASSES`
continues accepting space-separated labels for the target-class shell command.
Its default is now all valid CIFAR10 labels, 0–9 (previously omitted 1 and included
invalid label 10). Other migrated grids preserve their actual original values,
including random-trigger behavior where old comments incorrectly said patch.
The fine-tuning shell sweep still skips missing inputs.

Run the launcher checks without ML dependencies:

```bash
python -m unittest discover -s tests -v
```

## Parameter reference

There are three kinds of parameters: JSON fields describe an experiment,
launcher options control how it runs, and settings inside `args` or `grid`
are passed to the selected Python script. Each script accepts its own settings;
for example, `quantize-bits` belongs to the attack script, not the fine-tuning
script. The tables below explain all settings used by the supplied presets,
plus the optional settings exposed by their experiment scripts.

### JSON fields

| Field | Meaning | Example |
|---|---|---|
| `description` | Human-readable explanation shown by `--list`. Does not affect computation. | `"Evaluate quantization"` |
| `extends` | Load settings from another JSON file. The path is relative to the file containing `extends`. The current file overrides matching inherited settings. | `"../profiles/attack.json"` |
| `script` | Python implementation to run. Paths are relative to the repository root. Inherited when omitted from a child definition. | `"run_attack_and_detection.py"` |
| `args` | Fixed argument values used for every run in this definition. Keys become command-line flags. | `{"model": "convnet", "seed": 42}` |
| `grid` | Values to try separately. The launcher runs every combination across the listed parameters. Each parameter needs a nonempty array. An absent or empty grid produces one run. | `{"seed": [42, 43], "quantize-bits": [4, 8]}` creates four runs. |
| `requires` | Files or directories that must exist before execution. Supports placeholders. Does not create or download inputs. | `["{pruning-results-dir}/config.json"]` |
| `required_args` | Argument names that must have a value after inherited settings, grid values, and `--set` overrides are combined. | `["model"]` requires a checkpoint path for the legacy checkpoint presets. |

`args` and `grid` merge by parameter name through `extends`; all other fields
replace their inherited values. If a name appears in both `args` and `grid`,
the selected grid value wins. A `--set` override wins over both and removes
that parameter from the sweep.

For example:

```json
{
  "description": "Patch-trigger quantization sweep",
  "extends": "../profiles/attack.json",
  "args": {"spatial-mask": true},
  "grid": {
    "target-class": [0, 1],
    "quantize-bits": [4, 8]
  }
}
```

This inherits the shared attack settings, enables the patch trigger, then
runs target 0 at 4 bits, target 0 at 8 bits, target 1 at 4 bits, and target 1
at 8 bits. In `args`, an array supplies several values to one flag, such as
the three channel means. In `grid`, an array defines separate runs.

### Launcher options

These go before the standalone `--` separator, if one is used.

| Parameter | Meaning |
|---|---|
| `experiment` | Positional preset name or JSON path, such as `quantization_bits`, `sweeps/quantization_bits`, or `experiments/sweeps/quantization_bits.json`. |
| `--list` | List experiment names and descriptions, then exit. |
| `--dry-run` | Print expanded commands and report missing declared inputs without starting experiments or writing run logs. |
| `--set KEY=VALUE` | Override one backend argument; repeat for multiple changes. Replaces a matching grid axis with one value. Example: `--set quantize-bits=4`. |
| `--python PATH` | Python executable used for child experiments. Defaults to `PYTHON` if set, otherwise the launcher's own interpreter. |
| `--runs-dir PATH` | Parent directory for launcher logs and manifests. Defaults to the repository's `logs/`. A relative override is resolved from the directory where you invoke the launcher. |
| `--keep-going` | Continue to later runs after a command fails. The overall exit code still indicates failure. |
| `--skip-missing` | Skip combinations whose declared `requires` paths are missing. Without it, missing inputs prevent the batch from starting. |
| `--help`, `-h` | Show the launcher's help. |
| `--` | End launcher options. Everything after this is forwarded to the selected backend script. Example: `attack -- --help` shows that script's help. |

`PYTHON` is also understood by the compatibility shell scripts.
`TARGET_CLASSES="0 1 2"` overrides the labels in
`transforms/sweep_target_classes.sh`; use JSON grids for new sweeps.

### Shared experiment scope and files

The names below omit the leading `--`, matching their spelling in JSON.
Defaults shown for supplied profiles are values chosen by those profiles;
other scripts may have different defaults.

| Parameter | Meaning and values |
|---|---|
| `model` | Architecture in the main attack/fine-tuning workflows: `convnet`, `resnet18`, or `vit`. The attack script also accepts comma-separated architectures. **For `create_checkpoint`, `finetune_checkpoint`, and `evaluate_checkpoint`, this instead means a checkpoint file path.** Shared profiles use `convnet`. |
| `model-name` | Architecture name for the legacy checkpoint scripts, where `model` holds the checkpoint path. Fine-tuning that legacy path supports ConvNet and ResNet-18; creation/evaluation also support ViT. |
| `dataset` | Dataset name. Shared profiles use `CIFAR10`; supported choices depend on the script. Main attack and defense workflows cover CIFAR10, SVHN, and GTSRB. |
| `seed` | Random seed controlling reproducible splits and computation. Shared profiles use `42`. Changing it can select a different saved model. |
| `target-class` | Label that a triggered input should be classified as. Shared profiles use `1`. CIFAR10 labels are integers 0–9. |
| `devices` | GPU IDs as a comma-separated string, such as `"0"` or `"0,1"`, for scripts with parallel workers. Shared profiles use `"0"`. Fine-tuning falls back to CPU when CUDA is unavailable. |
| `device` | Single device for the older single-model scripts, normally a GPU ID string such as `"0"`. The theorem analysis instead expects a PyTorch device string such as `"cuda:0"` or `"cpu"`. |
| `workers-per-gpu` | Number of concurrent backend workers assigned to each GPU. The attack profile sets `1`. More workers can require more GPU memory. This does not make the launcher's separate grid combinations run concurrently. |
| `save-dir` | Directory containing or receiving model folders, generally `./models`. Exact read/write behavior depends on the selected experiment. |
| `model-dir` | Fine-tuning: restrict selection to one model folder matching `model`, `dataset`, and `seed`. |
| `checkpoint` | Explicit checkpoint file. The defense script expects a `*_dense_backdoored.pt` file. `train_clean` uses this option to resume training instead. |
| `output-dir` | Output directory for fine-tuning metrics/checkpoint/predictions, or for theorem-analysis files. Fine-tuning a recorded pruning run always writes under that pruning run's `finetuning_lr_<lr>/` folder. |

### Attack, trigger, quantization, and pruning

These settings apply to `run_attack_and_detection.py` unless otherwise stated.

| Parameter | Meaning and values |
|---|---|
| `phase` | Which part of the attack pipeline to execute. See the phase table below. Attack profiles use `create`. |
| `spatial-mask` | `true` enables a bottom-right 3×3 additive patch trigger during attack creation. Omitted/`false` uses the regular trigger workflow. In fine-tuning, it selects patch-trigger checkpoints. |
| `eps` | Trigger perturbation limit in pixel units, greater than 0 and at most 255. For example, `8` corresponds to an 8/255 bound. Attack output paths gain an EPS suffix; fine-tuning uses it to select the matching checkpoint. If omitted, attack creation uses its model/dataset settings. |
| `quantize-bits` | Weight quantization precision: integer 2–8. Smaller values use fewer bits. Evaluates quantized model copies; it does not train a quantized checkpoint. |
| `quantize` | `true` enables CPU dynamic INT8 quantization of Linear layers. An explicit `quantize-bits` setting takes precedence over this mode. |
| `prune_weight_amount` | Fraction of convolutional/Linear weights removed by global magnitude pruning, between 0 and 1. `0.9` means 90% of eligible weights. Applied to model copies after backdoor insertion without retraining. |
| `prune_channels_amount` | Fraction of ConvNet conv2 channels removed, between 0 and 1. Removes channels with the lowest clean validation activations first. `0.5` requests half the channels, subject to rounding. Requires ConvNet. |
| `scale-dither` | Multiplier for the injected dither noise component. Main attack default: `1.0`. Also accepted by the legacy creation and multi-model scripts. |
| `scale-backdoor` | Multiplier for the backdoor signal component. Main attack default: `8.0`. Also accepted by the legacy creation and multi-model scripts. |
| `dither-coeff` | Legacy `create_checkpoint` only: override its configured dither coefficient. |
| `fc-coeff` | Legacy `create_checkpoint` only: override its configured fully connected layer backdoor coefficient. |

Run channel pruning, weight pruning, and quantization as separate experiments;
the attack script rejects their incompatible combinations. Patch-trigger
creation uses `phase: "create"`; the detection phases use dense checkpoints.

| `phase` value | Work performed |
|---|---|
| `train-clean` | Train clean baseline models for the selected scope. |
| `create` | Create/reuse backdoor artifacts and evaluate attack performance, optionally with pruning or quantization. |
| `detect` | Run Neural Cleanse detection. |
| `detect-featurere` | Run FeatureRE detection. |
| `detect-unicorn` | Run UNICORN detection. |
| `detect-parameter-backdoor` | Run the Parameter Backdoor detector. |
| `aggregate` | Combine saved detection results into aggregate metrics. |
| `all` | Execute the backend's combined workflow. Use an explicit phase to request a particular operation. |

### Training and fine-tuning

| Parameter | Meaning and values |
|---|---|
| `epochs` | Number of training passes through the training subset. The defense profile uses `20`. |
| `lr` | Optimizer learning rate, controlling update size. Defense and supplied clean-training presets use `0.01`. |
| `batch-size` | Number of examples processed together in a training/evaluation batch. Defense backend default: `128`. |
| `momentum` | SGD momentum coefficient in the legacy training/fine-tuning scripts. Their default is `0.9`. |
| `weight-decay` | Optimizer weight regularization in the legacy training/fine-tuning scripts. Their default is `0.0005`. |
| `patience` | Number of epochs without improvement before early stopping in the clean/multi-model training scripts. |
| `data-root` | Dataset directory. The defense profile uses `{root}/data`; its fine-tuning loader requires existing data and does not download it. |
| `data-fraction` | Fine-tuning sample count as a fraction of `train-size`. The defense profile uses `0.01`, requesting 500 examples when `train-size` is 50,000. Samples come from the dataset's test split; the count is capped at half that split to reserve evaluation data. |
| `train-size` | Original training-set size used to calculate the fine-tuning sample count. CIFAR10 profile: `50000`. Does not tell the defense to train on the original training split. |
| `train-layers` | `classifier` updates only the classifier layers; `all` updates the whole model. Defense profile: `classifier`. |
| `eval-epochs` | Comma-separated epochs at which to evaluate fine-tuning, for example `"0,1,2,5,10,20"`. Epoch 0 and the final epoch are always included; listed epochs beyond the run length are omitted. |
| `save-predictions` | `true` saves clean and triggered logits, predicted labels, and ground-truth labels at evaluation epochs. Input images are not included in these fine-tuning exports. |
| `pruning-results-dir` | Existing channel-pruning run directory containing `config.json`. Fine-tuning reapplies that recorded pruning and saves its outputs under this directory's `finetuning_lr_<lr>/`. |
| `num-models` | Number of models to train with the multi-model script. Supplied preset: `3`. |
| `seed-start` | First seed for multi-model training; each model uses this value plus its model index. Backend default: `42`. |
| `max-workers` | Maximum concurrent workers in multi-model training. By default the backend uses the number of selected devices. |
| `evaluate-only` | Multi-model script: evaluate existing saved models instead of training new ones. |
| `seed-filter` | Multi-model evaluation: comma-separated seeds selecting existing model folders, such as `"42,43"`. |

### Input preprocessing and architecture dimensions

These explicit defense settings must match the checkpoint being loaded.
Changing only `model` or `dataset` does not update them automatically.

| Parameter | Meaning | ConvNet/CIFAR10 profile |
|---|---|---|
| `input-size` | Input image side length in pixels. | `32` |
| `input-channels` | Image channels: 3 for RGB, 1 for grayscale. | `3` |
| `num-classes` | Number of output labels. | `10` |
| `mean` | Per-channel means used to normalize images, in channel order. | `[0.4914, 0.4822, 0.4465]` |
| `std` | Per-channel standard deviations used for normalization. | `[0.2023, 0.1994, 0.2010]` |
| `kernel-size` | ConvNet convolution kernel side length; must be odd. | `5` |
| `filters1` | Number of output channels in ConvNet's first convolution. | `64` |
| `filters2` | Number of output channels in ConvNet's second convolution. | `64` |
| `fc-size` | ConvNet hidden fully connected layer width. | `384` |
| `vit-model` | For ViT defense runs: the matching `timm` model identifier. | Not set; required for ViT. |
| `patch-size` | For ViT defense runs: transformer input patch size. This is separate from the attack trigger's 3×3 patch. | Not set; required for ViT. |

### Detection settings

Main attack detector settings can be supplied using `--set` to the detector
presets. The multi-model script exposes additional detector-specific options.

| Parameter | Meaning / applicable script |
|---|---|
| `detection-clp-u` | CLP threshold coefficient for Parameter Backdoor detection. Default: `3.0`; accepted by main attack and multi-model scripts. |
| `detection-asr-drop-threshold` | ASR reduction threshold for classifying a model as backdoored. Default: `0.25`; accepted by main attack and multi-model scripts. |
| `detection-unicorn-epoch` | UNICORN optimization epochs in the main attack script. Default: `100`. |
| `detection-unicorn-data-fraction` | Dataset fraction used for UNICORN. Default: `0.01`. |
| `detection-unicorn-bs` | UNICORN batch size. Default: `128`. |
| `detection-unicorn-ssim-loss-bound` | Bound controlling UNICORN's structural-similarity loss. Default: `0.15`. |
| `detection-unicorn-acc-threshold` | UNICORN accuracy threshold. Default: `0.9`. |
| `detection-method` | Multi-model script: `featureRE`, `neural_cleanse`, or `parameter_backdoor`. If omitted, no detector is selected. |
| `detection-data-fraction` | Multi-model FeatureRE dataset fraction. Default: `0.01`. |
| `detection-lr` | Multi-model FeatureRE optimization learning rate. Default: `0.001`. |
| `detection-bs` | Multi-model FeatureRE batch size. Default: `256`. |
| `detection-target` | Multi-model FeatureRE target: `"all"` or a class number expressed as a string. |
| `detection-data-file` | Multi-model Neural Cleanse HDF5 dataset file path; otherwise autodetected. |
| `detection-steps` | Multi-model Neural Cleanse optimization iterations. Default: `1000`. |
| `detection-nb-sample` | Multi-model Neural Cleanse examples per minibatch. Default: `1000`. |
| `detection-init-cost` | Initial Neural Cleanse coefficient balancing attack and regularization objectives. Default: `0.001`. |
| `detection-regularization` | Neural Cleanse trigger penalty: `l1` or `l2`. Default: `l1`. |
| `detection-attack-succ-threshold` | Neural Cleanse attack success threshold. Default: `0.99`. |
| `detection-patience` | Neural Cleanse patience before adjusting its objective-balancing coefficient. Default: `5`. |
| `detection-cost-multiplier` | Factor used to adjust the Neural Cleanse coefficient. Default: `2`. |
| `detection-scan-single-label` | Multi-model Neural Cleanse: scan only the selected target label. Its MAD outlier detection needs multiple labels for a useful comparison. |
| `detection-y-target` | Multi-model Neural Cleanse label to prioritize; otherwise uses the model's target class. |

### Analysis settings

| Parameter | Meaning / applicable preset |
|---|---|
| `combos` | `reference_assumptions`: comma-separated architecture/dataset pairs, such as `"convnet:CIFAR10,vit:GTSRB"`. Empty uses its configured scope. |
| `seeds` | `reference_assumptions`: comma-separated seeds; empty uses its configured scope. |
| `out` | `reference_assumptions`: detailed result JSON path. Default: `clean_reference_assumptions_results.json`. |
| `out-agg` | `reference_assumptions`: aggregate result JSON path. Default: `clean_reference_assumptions_aggregated.json`. |
| `models-root` | `theorem61`: directory containing model folders. Default: `models`. |
| `max-models` | `theorem61`: maximum number of models to analyze. Default: `12`. |
| `samples-per-model` | `theorem61`: examples sampled for each model's analysis. Default: `768`. |
| `num-random-s` | `theorem61`: number of random directions sampled for the empirical analysis. Default: `128`. |
| `k-grid` | `theorem61`: comma-separated sparsity levels, such as `"4,8,16,32,64,96"`. This is a backend analysis setting, separate from the launcher's JSON `grid`. |
| `datasets` | `theorem61`: comma-separated dataset filter; empty allows all datasets found by the analysis. |
| `architectures` | `theorem61`: comma-separated architecture filter; empty allows all architectures found by the analysis. |

### Values, paths, and checks

Use JSON numbers for numeric values, strings for names/paths, and lowercase
`true`/`false` for flags. `null` omits an argument, allowing the backend's own
default to apply. Omitting a flag cannot reverse a backend default that is
already enabled. Preserve hyphens and underscores exactly as shown.

`{root}` expands to the repository's absolute path. A placeholder such as
`{pruning-results-dir}` refers to the selected argument for that run. If you
change a model, dataset, seed, target label, or trigger setting, check explicitly
written checkpoint/output paths too; changing a setting does not rewrite a
hardcoded path automatically.

The `checks/` presets run their existing test scripts without experiment
arguments by default. `checks/e2e` accepts `devices` and `save-dir` and trains
models. Other check scripts use Python's `unittest` command-line options; use
their backend help for test filtering and verbosity. To inspect any experiment
script's available arguments:

```bash
python run_experiment.py attack -- --help
python run_experiment.py finetuning -- --help
```
