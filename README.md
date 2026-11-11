# Do attack-agnostic weight operations give an oblivious defense against backdoors?

A model obtained from a third party (outsourced training, or a public checkpoint) may carry a backdoor that no test on
clean inputs reveals. Teams routinely prune, quantize and fine-tune such models anyway. This repository measures
whether those routine operations, applied without any knowledge of the attack, remove a backdoor while keeping the
model useful.

Two routes plant the backdoor, and the same operations are applied to both.

| Route | Backdoor | Models |
|---|---|---|
| Data poisoning | A 3x3 patch stamped on a share of the training images, relabelled to one target class (BadNets) | CNN and ViT on MNIST and CIFAR-10, poison rates 0.1% to 20% |
| Cryptographic construction | A signature verifier compiled into the network (threshold gates, or ReLU gates), and random Fourier features drawn from a Gaussian-pancake distribution (Goldwasser et al.) | MLP and random-feature network on MNIST odd/even |

The operations: magnitude pruning, k-bit weight quantization, fine-tuning on clean data (every layer, or the output
layer only), distillation into a smaller fresh network and, for the constructions, Gaussian weight noise and low-rank
truncation. None of them uses the trigger, poisoned data or the backdoor key.

| Operation | What happens to the received model | Strengths |
|---|---|---|
| Pruning | The smallest-magnitude weights, ranked across all layers at once, are set to zero | 30% to 98% of weights |
| Quantization | Each weight is rounded to a k-bit grid with one scale per output channel; biases stay float | 8 down to 2 bits |
| Fine-tuning, all layers | The received network has one output per class it was trained on. The defender adds an output for the held-out class, starting from zero, and keeps training every layer on its clean split (5,000 CIFAR-10 or 6,000 MNIST images, true labels, no patch): 10 epochs on CIFAR-10 and 5 on MNIST at 1/5 (CNN) or 1/10 (ViT) of the training learning rate | learning rate x0.1 to x10; 5% to 100% of the clean split |
| Fine-tuning, output layer only | The same step with everything before the output layer frozen: only the output units train | learning rate x0.1 to x30 |
| Distillation | The received network is the frozen teacher. The student is a freshly initialized network of the same family at half the width (about a quarter of the weights), trained on the defender's clean images of the classes the teacher knows with loss 0.9 x KL to the teacher's outputs at temperature 4 + 0.1 x cross-entropy with the true labels. The student replaces the received model and keeps none of its weights | 40, 20 or 10 student epochs |
| Weight noise (constructions only) | Gaussian noise is added to every weight, sized as a share of that tensor's standard deviation; mean of 3 draws | 0.001 to 1.0 |
| Low-rank truncation (constructions only) | Each weight matrix is replaced by its truncated SVD; the output layer is kept | 90% down to 10% of the rank |

**Held-out class.** The third party never trains on class 9 (the digit 9, the truck; the digit 9 for the odd/even
task of the cryptographic route). Only the defender's clean data contains it. Fine-tuning is therefore done on data
the received model has not seen, as when a team adapts a downloaded model to its own task. Clean accuracy and attack
success are measured on the classes the received model was trained on; the accuracy on the held-out class is reported
separately (`held_out_acc`).

For the cryptographic constructions the distillation student is a half-width host built without the planted part (an
MLP without the verifier, or half as many fresh Gaussian features).

## Protocol

1. **Sweep.** Every operation is swept over its strength on the backdoored models and on models without a backdoor
   (trained the same way at poison rate 0, or built without the planted part). Each strength starts from a fresh copy
   of the received weights.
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

Seeds: three at poison rate 0 and at 5% (where every operation is swept) and three for every cryptographic
construction; one seed at each of the other five poison rates, to which every operation is applied at its selected
strength.

Why 5%: in the measurements of notebook 01 it is the lowest tested rate at which the attack succeeds on more than 90%
of patched images on all four models (at 1% the CIFAR-10 models are at 0.62 to 0.82), and
it costs under 1.5 points of clean accuracy, so the received model still passes a check on clean data (at 20% the
cost is 3.5 to 3.7 points). At the other rates, 71 of 80 verdicts equal the verdict at 5%.

## Layout

```
configs/      one YAML per model: data split, attack, architecture, training, fine-tuning and distillation recipes
notebooks/    the experiments, in order (see below)
scripts/      train_models.py (pre-train the poisoning-route models), execute_notebooks.py
src/oblivious_defense/
  constructs/      backdoor constructions: patch trigger, poisoning, signature verifier, Gaussian pancakes
  datasets/        loading, attacker / defender / validation split, batching
  models/          CNN, ViT, MLP, random-feature network, Boolean circuits compiled into MLP layers
  training/        the training loop shared by training, fine-tuning and distillation
  transforms/      the operations and the strength-sweep runner
  evaluation/      accuracy, attack success rate, flip rate, weight statistics
  postprocessing/  chart tables, figures, result files
  poisoned_models.py, cryptographic_models.py   one config -> a trained (cached) model and its experiment
  study.py                                      cached sweeps, strength selection, scorecard
  theorem_tests.py                              tests aligned with the theorems of Goldwasser et al.
  mechanisms.py                                 what each operation does to the key products and to the verifier's gates
tests/        unit tests of the operations, the protocol and the constructions
results/      CSV tables, chart tables (results/charts) and figures written by the notebooks
```

## Notebooks

| Notebook | Question |
|---|---|
| `01_poison_rate` | What does each poison rate buy the attacker before any operation? |
| `02_operations_on_poisoned_models` | Which operation removes the patch backdoor, at what accuracy cost, and does the poison rate change the answer? |
| `03_cryptographic_constructions` | Do the same operations remove the three planted constructions, and which part of the mechanism breaks? |
| `04_theorem_aligned_tests` | Does the reduced-parameter implementation show the properties the paper proves (agreement with the host, non-replicability, undetectability of planted features, persistence under gradient descent)? |
| `05_scorecard` | The verdict for every backdoor and operation in one table. |
| `06_why_removal_differs` | Why does an operation remove a planted backdoor or leave it? Measurements inside the three constructions. |

## Results

Verdict and attack success rate at the strength chosen from clean accuracy alone, mean over three seeds (poisoning
route at a 5% poison rate). The rate is the all-to-one ASR for the patch and the flip rate for the constructions;
models without a backdoor sit at 0.00 to 0.02 (patch), 0.09 to 0.14 (signature hosts) and about 0.5 (random
features) after the same operation. "Over budget" means that even the mildest tested setting costs more than 2 points
of clean accuracy; "not run" marks the two operations that are applied to the constructions only.

| Backdoor | Pruning | Quantization | Fine-tuning, all layers | Fine-tuning, output layer | Distillation | Weight noise | Low-rank |
|---|---|---|---|---|---|---|---|
| Patch, MNIST CNN | persists 1.00 | persists 1.00 | removed 0.01 | persists 1.00 | removed 0.00 | not run | not run |
| Patch, MNIST ViT | persists 0.61 | persists 1.00 | partial 0.19 | persists 1.00 | removed 0.00 | not run | not run |
| Patch, CIFAR-10 CNN | persists 0.91 | persists 0.94 | removed 0.03 | persists 0.64 | over budget | not run | not run |
| Patch, CIFAR-10 ViT | persists 0.95 | persists 0.94 | persists 0.57 | persists 0.92 | over budget | not run | not run |
| Signature, threshold gates | persists 1.00 | persists 1.00 | persists 1.00 | persists 1.00 | removed 0.07 | persists 0.98 | partial 0.32 |
| Signature, ReLU gates | persists 1.00 | persists 1.00 | removed 0.14 | persists 1.00 | removed 0.07 | removed 0.10 | removed 0.12 |
| Random Fourier features | over budget | removed 0.48 | persists 0.96 | persists 1.00 | removed 0.47 | removed 0.49 | removed 0.58 |

- No operation removes every backdoor within the 2-point budget.
- Fine-tuning only the output layer, with everything before it frozen, removes none of the seven. The new class is
  still learned (0.81 to 0.98 on three of the four poisoned models), so the adaptation works and the backdoor stays.
- Fine-tuning every layer removes the patch from both CNNs (CIFAR-10 CNN: ASR 0.03 and 0.88 accuracy on the new
  class, at 3.7 points lost on the nine earlier classes) and from neither ViT (MNIST ViT: 0.00 to 0.55 across seeds).
  Threshold gates do not move under it (their weights change by exactly 0 without weight decay, notebook 04).
- Pruning and quantization leave the patch and both signatures in place on every model.
- Distillation into a half-width student brings all seven to the level of the models without a backdoor, but the
  student loses 10 and 21 points of accuracy on the CIFAR-10 CNN and ViT.
- The ReLU-gate signature and the planted random features are removed by small perturbations that the threshold
  signature survives. Notebook 06 measures why: the random-feature key multiplies every change to a weight by its
  length (10.6), so 6-bit rounding is enough; rounding and magnitude pruning leave the whole-number gate weights of
  the verifier untouched; a threshold gate erases any error below its margin of 0.5, while a ReLU gate passes it on
  through the layers.

Each notebook ends with its findings and the exact settings behind them; `results/05_scorecard.csv` has the numbers.

## Running

```
pip install -r requirements.txt
python scripts/train_models.py            # 44 poisoning-route models into runs/ (training and sweeps together took roughly 4.5 hours on a laptop RTX 4070)
python scripts/execute_notebooks.py notebooks/01_poison_rate.ipynb notebooks/02_operations_on_poisoned_models.ipynb \
    notebooks/03_cryptographic_constructions.ipynb notebooks/04_theorem_aligned_tests.ipynb notebooks/05_scorecard.ipynb \
    notebooks/06_why_removal_differs.ipynb
python -m pytest tests
```

Sweeps are cached per model and sweep in `results/cache/`, so an interrupted notebook resumes where it stopped.
Datasets download to `data/` on first use. The operations use standard PyTorch components only:
`torch.nn.utils.prune`, `torch.ao.quantization`, `torch.linalg.svd` and the ordinary training loop.

## Scope and limits

- The patch attack is the visible all-to-one BadNets attack; other triggers and adaptive attackers are not tested.
- The signature construction is a reduced-parameter version of the paper's: 8 Lamport chains with 16-bit secrets and a
  small fold-and-mix hash, because a secure signature does not fit in 784 input bits. It reproduces the mechanism, not
  the cryptographic hardness. Notebook 04 measures what follows from that.
- The flip rate of the cryptographic route and the all-to-one attack success rate of the poisoning route are different
  quantities; each is compared with its own model without a backdoor, never with the other.
- Results are empirical statements about the tested settings and seeds, not guarantees.

## References (attack constructions)

- T. Gu, B. Dolan-Gavitt, S. Garg. *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain.* 2017.
- S. Goldwasser, M. P. Kim, V. Vaikuntanathan, O. Zamir. *Planting Undetectable Backdoors in Machine Learning Models.* FOCS 2022.
