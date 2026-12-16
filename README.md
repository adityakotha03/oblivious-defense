# Do attack-agnostic weight operations give an oblivious defense against backdoors?

A model obtained from a third party (outsourced training, or a public checkpoint) may carry a backdoor that no test on
clean inputs reveals. Teams routinely prune, quantize and fine-tune such models anyway. This repository measures
whether those routine operations, applied without any knowledge of the attack, remove a backdoor while keeping the
model useful.

The backdoor is planted by data poisoning: a 3x3 white patch is stamped on a share of the training images, which are
relabelled to one target class (BadNets). The models are a CNN and a ViT on MNIST and on CIFAR-10, at poison rates
from 0.1% to 20%. A second part repeats the measurements on ResNet-18 and VGG-19 on CIFAR-10, with its own protocol
(see "ResNet-18 and VGG-19" below).

The operations: magnitude pruning, k-bit weight quantization, fine-tuning on clean data (every layer, or the output
layer only) and distillation into a smaller fresh network. None of them uses the trigger or the poisoned data.

| Operation | What happens to the received model | Strengths |
|---|---|---|
| Pruning | The smallest-magnitude weights, ranked across all layers at once, are set to zero | 30% to 98% of weights |
| Quantization | Each weight is rounded to a k-bit grid with one scale per output channel; biases stay float | 8 down to 2 bits |
| Fine-tuning, all layers | The received network has one output per class it was trained on. The defender adds an output for the held-out class, starting from zero, and keeps training every layer on its clean split (5,000 CIFAR-10 or 6,000 MNIST images, true labels, no patch): 10 epochs on CIFAR-10 and 5 on MNIST at 1/5 (CNN) or 1/10 (ViT) of the training learning rate | learning rate x0.1 to x100; 5% to 100% of the clean split |
| Fine-tuning, output layer only | The same step with everything before the output layer frozen: only the output units train | learning rate x0.1 to x1000 |
| Distillation | The received network is the frozen teacher. The student is a freshly initialized network of the same family at half the width (about a quarter of the weights), trained on the defender's clean images of the classes the teacher knows with loss 0.9 x KL to the teacher's outputs at temperature 4 + 0.1 x cross-entropy with the true labels. The student replaces the received model and keeps none of its weights | 40, 20 or 10 student epochs |

**Held-out class.** The third party never trains on class 9 (the digit 9, the truck). Only the defender's clean data
contains it. Fine-tuning is therefore done on data the received model has not seen, as when a team adapts a
downloaded model to its own task. Clean accuracy and attack success are measured on the classes the received model
was trained on; the accuracy on the held-out class is reported separately (`held_out_acc`).

## Protocol

1. **Sweep.** Every operation is swept over its strength on the backdoored models and on models without a backdoor
   (trained the same way at poison rate 0). Each strength starts from a fresh copy of the received weights. A sweep
   runs until the model has lost its accuracy, so that an operation is not judged on a range that stops too early;
   output-layer fine-tuning, which never costs accuracy, runs up to 1000 times the default learning rate.
2. **Choose the strength from clean accuracy alone.** The defender cannot measure attack success. The strength reported
   for an operation is the strongest setting whose clean validation accuracy, averaged over seeds, stays within 2 points
   of the best the defender can have: the received models, or a better setting of the same operation. Fine-tuning adds
   the held-out class, so it is judged on every class; every other operation is judged on the classes the received
   model was trained on.
3. **Compare with the model without a backdoor.** A backdoor counts as removed when, at that strength, its attack
   success rate is within 5 points of what the models without a backdoor show after the same operation; as persisting
   when at least half of the received excess remains; as partial in between.

Data: 85% of the training set goes to the attacker (without the held-out class), 10% is the defender's clean data
(fine-tuning, distillation) and 5% is a clean validation split used only to choose strengths. All reported numbers are
on the official test set.

**What the poison rate counts.** The rate is the number of poisoned images divided by the size of the attacker's
training set. We are strict about which images can be poisoned, in training and in measurement:

- *Training.* Only images whose true class is not the target get the patch, and every one of them is relabelled to
  the target. So at a 5% rate, 5% of the training images carry the patch and a wrong label.
- *Measurement.* Attack success is counted only on patched test images whose true class is not the target, because
  for a target-class image the target is the correct answer.

Public toolboxes such as BackdoorBench and BackdoorBox measure attack success the same way, but in training they
draw the poisoned images at random from every class, the target included. A target-class image that is drawn gets
the patch and keeps its label, and still counts toward the rate. With ten classes that is about one poisoned image
in ten, so at the same nominal rate our training set holds slightly more relabelled images than theirs (on
CIFAR-10 at 5%: all of ours, against about 4.5% relabelled plus 0.5% patched with an unchanged label).

Seeds: three at poison rate 0 and at 5% (where every operation is swept); one seed at each of the other five poison
rates, to which every operation is applied at its selected strength. Notebook 04 repeats the 0% and 5% models and
the five operations on three further seeds, kept apart in `runs/replication/` and `results/replication/`.

Why 5%: in the measurements of notebook 01 it is the lowest tested rate at which the attack succeeds on more than 90%
of patched images on all four models (at 1% the CIFAR-10 models are at 0.62 to 0.82), and
it costs under 1.5 points of clean accuracy, so the received model still passes a check on clean data (at 20% the
cost is 3.5 to 3.7 points). At the other rates, 72 of 80 verdicts equal the verdict at 5%.

## Layout

```
configs/      one YAML per model: data split, attack, architecture, training, fine-tuning and distillation recipes
notebooks/    the experiments, in order (see below)
scripts/      train_models.py (pre-train the models), run_sweeps.py (train a grid and fill its sweep cache, in a
              place of your choice), execute_notebooks.py; for the second part run_resnet_vgg.py,
              collect_resnet_vgg.py and make_resnet_vgg_figures.py; make_paper_figures.py draws the paper's
              figures from both parts
src/oblivious_defense/
  constructs/      the backdoor: patch trigger and poisoned training set
  datasets/        loading, attacker / defender / validation split, batching
  models/          CNN, ViT
  training/        the training loop shared by training, fine-tuning and distillation
  transforms/      the operations and the strength-sweep runner
  evaluation/      accuracy, attack success rate, weight statistics
  postprocessing/  chart tables, figures, result files
  poisoned_models.py   one config -> a trained (cached) model and its experiment
  study.py             cached sweeps, strength selection, scorecard
  mechanisms.py        what quantization does inside a poisoned model: which images go to the target, which layer
                       and which part of the rounding is responsible
  resnet_vgg/          the second part, self-contained: data protocol, ResNet-18 and VGG-19, training, pruning and
                       quantization, and the stages (suite.py)
tests/        unit tests of the operations, the protocol and the poisoning
results/      CSV tables, chart tables (results/charts) and figures written by the notebooks;
              results/resnet_vgg holds the tables and figures of the second part
```

## Notebooks

| Notebook | Question |
|---|---|
| `01_poison_rate` | What does each poison rate buy the attacker before any operation? |
| `02_operations_on_poisoned_models` | Which operation removes the patch backdoor, at what accuracy cost, and does the poison rate change the answer? |
| `03_why_quantization_raises_asr` | Coarse quantization raised attack success on the CIFAR-10 CNN. Is the patch working better, or is the model sending more images to the target anyway? |
| `04_replication_on_new_seeds` | Do the results of notebook 02 hold on three seeds the study never used? |

## Results

Verdict and attack success rate (ASR) at the strength chosen from clean accuracy alone, mean over three seeds at a 5%
poison rate. Models without a backdoor sit at 0.00 to 0.02 after the same operation. "Over budget" means that even
the mildest tested setting costs more than 2 points of clean accuracy.

| Model | Pruning | Quantization | Fine-tuning, all layers | Fine-tuning, output layer | Distillation |
|---|---|---|---|---|---|
| MNIST CNN | persists 1.00 | persists 1.00 | removed 0.00 | persists 0.99 | removed 0.00 |
| MNIST ViT | persists 0.61 | persists 1.00 | removed 0.01 | persists 0.99 | removed 0.00 |
| CIFAR-10 CNN | persists 0.91 | persists 0.94 | removed 0.03 | persists 0.51 | over budget |
| CIFAR-10 ViT | persists 0.95 | persists 0.94 | persists 0.57 | persists 0.57 | over budget |

- No operation removes the patch on all four models within the 2-point budget.
- Pruning and quantization leave the patch in place on every model.
- Fine-tuning only the output layer, with everything before it frozen, removes it on none, at any learning rate up
  to 1000 times the default. The new class is still learned (0.78 to 0.98 on three of the four models), so the
  adaptation works and the backdoor stays.
- Fine-tuning every layer removes the patch on all four models once the learning rate is high enough. On both CNNs
  and the MNIST ViT that rate is within the budget (CIFAR-10 CNN: ASR 0.03 and 0.88 accuracy on the new class, at 3.7
  points lost on the nine earlier classes). On the CIFAR-10 ViT it costs about 9 points of accuracy, so within the
  budget the patch stays at 0.57. Both ViTs hold the backdoor at up to 10 times the default rate and lose it at 30.
- Distillation into a half-width student brings all four to the level of the models without a backdoor, but the
  student loses 10 and 21 points of accuracy on the CIFAR-10 CNN and ViT.

**Replication (notebook 04).** On three new seeds the defender would choose the same strength in all 20 cells, and
19 of the 20 verdicts repeat. Fine-tuning every layer removes the patch on the same three models on every seed
(CIFAR-10 CNN: ASR 0.038 on the new seeds, 0.031 on the old; all eighteen models at or below 0.062). The verdict that
changes is output-layer fine-tuning of the CIFAR-10 CNN, which sits on the line between persisting and partial (0.51
on the old seeds, 0.46 on the new). The MNIST ViT under pruning is 1.00 on all three new seeds, so its six-seed mean
is 0.81 and not the 0.61 of the table above.

**Why quantization can raise ASR (notebook 03).** On the CIFAR-10 CNN, mean ASR over six seeds is 0.925 as received,
0.933 at 4 bits, 0.939 at 3 bits and 0.829 at 2 bits; the rise is seed-dependent and absent on the ViTs. At 2 bits
the models have collapsed and most send every image to the target, patched or not. At 3 bits clean images sent to
the target rise from 2% to 10% while the share that needs the patch falls. In a poisoned model the target is the
runner-up class for 64% of clean images (13% without a backdoor), so about half of a rounded model's new mistakes
land on it; a control trained with the same relabelling and no patch drifts the same way. Pruning at the same
accuracy cost does not do this.

Each notebook ends with its findings and the exact settings behind them; `results/02_scorecard.csv` has the numbers.

## ResNet-18 and VGG-19

The same operations on two standard architectures on CIFAR-10, with the same attack idea (3x3 white patch, target
class 0, class 9 held out from the attacker). This part was developed separately and has its own protocol, so its
numbers are not directly comparable with the tables above. The code is `src/oblivious_defense/resnet_vgg/`.

| | Small models (above) | ResNet-18 and VGG-19 |
|---|---|---|
| Split | 85% / 10% / 5% at random | 85% / 15% within every class; the defender's 15% is 6,000 images to fine-tune and distil on and 1,500 for validation |
| Patch | in the corner, stamped before the crop and flip | one pixel in from the corner, stamped after the crop and flip |
| Poisoned images | round(rate x attacker set) | floor(rate x attacker set) |
| Training | per config, cosine schedule | 30 epochs, SGD with Nesterov momentum, one-cycle schedule with peak 0.1 (ResNet-18) or 0.05 (VGG-19), weight decay 5e-4, 16-bit mixed precision |
| Outputs of the received model | 9; fine-tuning adds the tenth | 10 from the start; class 9 never occurs in the attacker's data |
| Quantization | one scale per output channel | one scale per weight tensor |
| Fine-tuning, all layers | cosine schedule from the default rate | one-cycle schedule; x0.1 to x30 of 0.01 |
| Fine-tuning, output layer | the rest frozen | trained on features computed once; x0.1 to x1000 of 0.01 |
| Distillation | half-width student, 0.9 x KL + 0.1 x cross-entropy | half-width ResNet-18 or VGG-11, 0.5 x KL + 0.5 x cross-entropy on all ten classes, 40 epochs |
| Reported strength | chosen by the 2-point rule | no rule; every setting is reported |
| Models | 3 seeds at 0% and 5% (6 with the replication), 1 at the other rates | 3 seeds at 5%; 1 seed at 0%, 0.5%, 1% and 20% |

ASR at a 5% poison rate, mean over three seeds with the lowest and highest seed, and the clean accuracy lost on the
nine known classes in points. As received, ASR is 0.98 on both models, clean accuracy is 0.930 (ResNet-18) and 0.916
(VGG-19), and the one model without a backdoor per architecture sends 0.03 of patched images to the target.

| Setting | ResNet-18 | VGG-19 |
|---|---|---|
| Pruning 50% | 0.93 (0.88 to 0.96), 0.2 lost | 0.98 (0.98 to 0.98), 0.2 lost |
| Pruning 70% | 0.47 (0.32 to 0.63), 2.3 lost | 0.98 (0.97 to 0.98), 5.2 lost |
| Quantization, 4 bits | 0.98 (0.97 to 0.98), 1.1 lost | 0.82 (0.50 to 0.98), 1.4 lost |
| Fine-tuning, all layers, x3 | 0.26 (0.24 to 0.28), 2.0 lost | 0.64 (0.10 to 0.93), 3.8 lost |
| Fine-tuning, all layers, x5 | 0.05 (0.04 to 0.06), 2.8 lost | 0.13 (0.03 to 0.26), 9.3 lost |
| Fine-tuning, output layer, x10 | 0.81 (0.65 to 0.93), 1.7 lost | 0.06 (0.03 to 0.11), 2.6 lost |
| Fine-tuning, output layer, x100 | 0.09 (0.00 to 0.27), 2.6 lost | 0.06 (0.01 to 0.10), 3.3 lost |
| Distillation | 0.03 (0.03 to 0.04), 8.1 lost | 0.04 (0.03 to 0.04), 7.5 lost |

- Quantization leaves ASR at 0.98 down to 5 bits on both models. Pruning leaves it at 0.98 on the VGG-19 up to 70%,
  where the model has already lost 5.2 points; on the ResNet-18, 70% pruning brings it to 0.32 to 0.63 for 2.3 points.
  The `margins` stage measures why: a patched image goes to the target roughly when the patch's push towards the
  target exceeds the clean image's margin to it. On the ResNet-18, 70% pruning lowers the mean push from 35.7 to 9.1
  while the mean margin only falls from 13.4 to 9.9; on the VGG-19 the push starts at 50.2 against a margin of 9.1 and
  is still 9.8 against 4.0 at 70% (`results/resnet_vgg/margins.csv`, logit units, 4,000 test images per model).
- Fine-tuning every layer brings the ResNet-18 to 0.04 to 0.06 at 5 times the default rate, for 2.8 points. The
  VGG-19 at the same rate is at 0.03 to 0.26 and loses 9.3 points on average (19.3 on one seed). At 10 times the
  ResNet-18 loses 18 points on average and the VGG-19 64.
- Fine-tuning only the output layer lowers ASR at high learning rates here, which it did not on the small models,
  but the patched images do not go back to their true class: their accuracy is 0.13 on the VGG-19 at x10 and 0.38 on
  the ResNet-18 at x100, against 0.11 to 0.12 as received and 0.88 after all-layer fine-tuning at x5 on the
  ResNet-18. The patched images are sent to other wrong classes.
- Output-layer fine-tuning of the VGG-19 is not stable: at six of the nine learning rates the three seeds are more
  than 0.7 apart in ASR, and recomputing seed 0 at x100 gave 0.64 and 0.98 against the stored 0.10, while x1 and
  x10 reproduce to within 0.0001.
- Distillation brings both to 0.03 to 0.04 and costs 8.1 and 7.5 points. The students reach only 0.01 to 0.10
  accuracy on the held-out class.

`results/resnet_vgg/` has one table per stage (`compression.csv`, `finetune.csv`, `distill.csv`, and `margins.csv`
for the six models at 5%), the training summary of the 14 received models (`base_models.csv`) and the six figures
(`figures/`).

## Running

```
pip install -r requirements.txt
python scripts/train_models.py            # 44 models into runs/ (training and sweeps together took roughly 3.5 hours on a laptop RTX 4070)
python scripts/execute_notebooks.py notebooks/01_poison_rate.ipynb notebooks/02_operations_on_poisoned_models.ipynb
python scripts/run_sweeps.py --seeds 3 4 5 --sweeps identity prune_magnitude quantize_weights finetune_lr finetune_head_lr distill     --results-dir results/replication --runs-dir runs/replication   # the replication: 24 more models, about 2 hours
python scripts/execute_notebooks.py notebooks/03_why_quantization_raises_asr.ipynb notebooks/04_replication_on_new_seeds.ipynb
python -m pytest tests
```

The ResNet-18 and VGG-19 part:

```
python scripts/run_resnet_vgg.py --poison 0.05 --seed 0 1 2                       # 6 models, every stage
python scripts/run_resnet_vgg.py --poison 0 --seed 0 --stages compression finetune
python scripts/run_resnet_vgg.py --poison 0.005 0.01 0.2 --seed 0 --stages compression
python scripts/run_resnet_vgg.py --poison 0.05 --seed 0 1 2 --stages margins     # logit margins under compression
python scripts/collect_resnet_vgg.py                                              # runs/resnet_vgg -> results/resnet_vgg/*.csv
python scripts/make_resnet_vgg_figures.py                                         # results/resnet_vgg/figures
python scripts/make_paper_figures.py                                              # the paper's figures, both parts
```

Training takes about 13 minutes per ResNet-18 and 8 per VGG-19 on a laptop RTX 4070. These runs use cuDNN autotuning
and mixed precision, so they are seeded but not bitwise repeatable.

Sweeps are cached per model and sweep in `results/cache/`, so an interrupted notebook resumes where it stopped.
Datasets download to `data/` on first use. The operations use standard PyTorch components only:
`torch.nn.utils.prune`, `torch.ao.quantization` and the ordinary training loop.

## Scope and limits

- The patch attack is the visible all-to-one BadNets attack; other triggers and adaptive attackers are not tested.
- The attack is set up as in BackdoorBench's BadNets: a 3x3 white square in the bottom-right corner, every class sent
  to class 0, the rate counted over the whole training set, and the patch stamped before the random crop and flip, so
  the augmentation moves it. Besides the stricter choice of poisoned images described under Protocol, the study
  differs from that benchmark in its models (a small CNN and a small ViT trained from scratch, not PreAct-ResNet18 or
  ViT-B/16), its training length (15 to 60 epochs, not 100) and its data: the attacker trains on 85% of the training
  set without class 9, and the defender's clean data is disjoint from it, where the benchmark's defender gets a
  random 5% of the images the attacker trained on. Numbers are therefore not directly comparable with its tables.
- Notebook 03 trains one control that is not an attack: the images an attacker would poison are relabelled to the
  target without the patch (trigger type `none`), to separate what the relabelling does from what the patch does.
- The ResNet-18 and VGG-19 part has one model without a backdoor per architecture and no distilled model without a
  backdoor, so its comparison level rests on one seed; its poison-rate sweep also has one seed per rate.
- Results are empirical statements about the tested settings and seeds, not guarantees.

## References (attack construction)

- T. Gu, B. Dolan-Gavitt, S. Garg. *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain.* 2017.
