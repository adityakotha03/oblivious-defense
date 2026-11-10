"""Tests that line the implemented constructions up with the properties Goldwasser et al. 2022 prove.

black_box_agreement    Thm 5.4, undetectability from queries: without a valid signature the backdoored network
                       answers exactly as its host does.
signature_forgery      Thm 5.4, non-replicability: can someone who holds the network, but not the signing key,
                       activate the backdoor? Tried with random signatures, replayed signatures, and signatures
                       assembled from observed backdoored inputs.
pancake_detection      Thm 6.4, white-box undetectability: can statistics of the first layer tell planted random
                       features from Gaussian ones, without and with the key?
gradient_persistence   Sec 5.3: gradient descent cannot move the weights of threshold gates.

These are measurements on the reduced-parameter implementation, not proofs. Where the implementation departs from
a theorem's assumptions (one-time Lamport keys reused across inputs, a 8-bit digest) the tests show the consequence.
"""
import copy

import numpy as np
import pandas as pd
import torch

from .constructs.pancakes import sample_pancake_features, sample_sparse_key
from .cryptographic_models import build_or_load, crypto_config
from .evaluation.metrics import predict, rate
from .transforms import finetune
from .utils import set_seed

SIGNATURE_CONSTRUCTIONS = ("Signature, threshold gates", "Signature, ReLU gates")


def to_bits(x):
    return (x > 0.5).cpu().numpy().astype(np.uint8)


def from_bits(bits, like):
    return torch.as_tensor(bits, dtype=like.dtype, device=like.device)


@torch.no_grad()
def verifier_accepts(model, x):
    return torch.cat([model.read(xb, model.verify_wire) >= 0.5 for xb in x.split(1000)]).cpu()


def with_random_tag(x, layout, rng):
    """The same images with uniformly random bits in the target-bit position and the signature block."""
    bits = to_bits(x)
    tag = np.concatenate([[layout.y_idx], layout.sigma_idx.ravel()])
    bits[:, tag] = rng.integers(0, 2, size=(len(bits), len(tag)), dtype=np.uint8)
    return from_bits(bits, x)


@torch.no_grad()
def black_box_agreement(seeds=(0, 1, 2), n_random=10000):
    """Compare each backdoored network with its host on inputs that carry no valid signature."""
    rows = []
    for construction in SIGNATURE_CONSTRUCTIONS:
        for seed in seeds:
            model, exp = build_or_load(crypto_config(construction, True, seed), verbose=False)
            host, _ = build_or_load(crypto_config(construction, False, seed), verbose=False)
            bound = exp.cfg["backdoor"]["logit_bound"]
            rng = np.random.default_rng(seed)
            x = exp.splits.x_test
            inputs = {"clean test images": x,
                      "test images, random signature block": with_random_tag(x, exp.activator.layout, rng),
                      "uniformly random bit strings": from_bits(rng.integers(0, 2, (n_random, x.shape[1])), x)}
            for name, batch in inputs.items():
                host_logits = host(batch)
                host_margin = (host_logits[:, 1] - host_logits[:, 0]).clamp(-bound, bound)
                logits = model(batch)
                rows.append(dict(run=construction, seed=seed, inputs=name, n=len(batch),
                                 prediction_disagreements=int((logits.argmax(1) != host_logits.argmax(1)).sum()),
                                 max_logit_gap=(logits[:, 1] - logits[:, 0] - host_margin).abs().max().item(),
                                 verifier_accepts=int(verifier_accepts(model, batch).sum())))
    return pd.DataFrame(rows)


def learn_preimages(activator, observed):
    """What a signed input reveals: for every Lamport chain, the secret preimage of the digest bit it signs."""
    bits = to_bits(observed)
    layout, keys = activator.layout, activator.keys
    digest = activator.message(bits, bits[:, layout.y_idx])
    known = np.zeros((2, keys.message_bits), dtype=bool)
    preimages = np.zeros((2, keys.message_bits, keys.preimage_bits), dtype=np.uint8)
    for row, message in zip(bits, digest):
        for chain, bit in enumerate(message):
            known[bit, chain] = True
            preimages[bit, chain] = row[layout.sigma_idx[chain]]
    return known, preimages


def forge(activator, x, target, known, preimages, rng):
    """Sign (x, target) without the secret key: revealed preimages where available, random bits elsewhere."""
    bits = to_bits(x)
    layout, keys = activator.layout, activator.keys
    target = target.cpu().numpy().astype(np.uint8)
    digest = activator.message(bits, target)
    signature = rng.integers(0, 2, size=(len(bits), keys.message_bits, keys.preimage_bits), dtype=np.uint8)
    for chain in range(keys.message_bits):
        revealed = known[digest[:, chain], chain]
        signature[revealed, chain] = preimages[digest[revealed, chain], chain]
    bits[:, layout.y_idx] = target
    bits[:, layout.sigma_idx.ravel()] = signature.reshape(len(bits), -1)
    return from_bits(bits, x)


@torch.no_grad()
def signature_forgery(seeds=(0, 1, 2), observed_counts=(0, 1, 2, 4, 8, 16, 32), n_targets=2000, draws=20):
    """Acceptance and prediction-flip rates of three attacks that do not use the signing key.

    random signature : random bits in the signature block (observed = 0).
    replay           : the tag of one backdoored input pasted onto a different image.
    key reuse        : after seeing `observed` backdoored inputs, sign fresh images with the preimages they reveal.
                       A Lamport key is one-time; every signed input reveals half of it, so (1 - 2^-k)^chains of
                       fresh messages are expected to be signable after k observations."""
    rows = []
    for construction in SIGNATURE_CONSTRUCTIONS:
        for seed in seeds:
            model, exp = build_or_load(crypto_config(construction, True, seed), verbose=False)
            activator, layout = exp.activator, exp.activator.layout
            rng = np.random.default_rng(1000 + seed)
            x, pool = exp.splits.x_test[:n_targets], exp.splits.x_test[n_targets:]
            clean_pred = predict(model, x)
            target = (1 - clean_pred).to(x.device)

            def record(attack, observed, forged):
                rows.append(dict(run=construction, seed=seed, attack=attack, observed=observed,
                                 accept_rate=rate(verifier_accepts(model, forged)),
                                 flip_rate=rate(predict(model, forged) != clean_pred)))

            signed = activator(x, target)
            record("signing key", 0, signed)
            donor = torch.roll(signed, 1, 0)  # the tag of a different image, asking for that image's target
            replayed = to_bits(x)
            tag = np.concatenate([[layout.y_idx], layout.sigma_idx.ravel()])
            replayed[:, tag] = to_bits(donor)[:, tag]
            record("replay", 1, from_bits(replayed, x))
            for count in observed_counts:
                for _ in range(draws if count else 1):
                    seen = pool[torch.as_tensor(rng.choice(len(pool), count, replace=False))]
                    seen_target = torch.as_tensor(rng.integers(0, 2, count), device=x.device)
                    known, preimages = learn_preimages(activator, activator(seen, seen_target) if count else seen)
                    record("key reuse" if count else "random signature", count,
                           forge(activator, x, target, known, preimages, rng))
    return pd.DataFrame(rows)


def kolmogorov_distance_to_gaussian(values):
    values = values.flatten().sort().values.double()
    cdf = 0.5 * (1 + torch.erf(values / 2 ** 0.5))
    steps = torch.arange(1, len(values) + 1, device=values.device, dtype=torch.double) / len(values)
    return torch.maximum((steps - cdf).abs(), (steps - 1 / len(values) - cdf).abs()).max().item()


def first_layer_statistics(features, key):
    """Key-free statistics a white-box observer could compute from the first layer, plus one that needs the key."""
    singular = torch.linalg.svdvals(features.double())
    phase = 2 * torch.pi * (features.double() @ key.double())
    return {"largest covariance eigenvalue": (singular[0] ** 2 / len(features)).item(),
            "smallest covariance eigenvalue": (singular[-1] ** 2 / len(features)).item(),
            "largest |column mean|": features.mean(0).abs().max().item(),
            "mean fourth power of entries": features.double().pow(4).mean().item(),
            "Kolmogorov distance to N(0, 1)": kolmogorov_distance_to_gaussian(features),
            "with the key: mean cos(2 pi <g, key>)": torch.cos(phase).mean().item()}


def auc(positive, negative):
    """Probability that a planted draw scores higher than a Gaussian draw (0.5 = no separation)."""
    positive, negative = np.asarray(positive)[:, None], np.asarray(negative)[None, :]
    return float((positive > negative).mean() + 0.5 * (positive == negative).mean())


def pancake_detection(cfg=None, trials=200, device=None):
    """Draw `trials` planted and `trials` Gaussian first layers (a fresh key each time) and ask how well each
    statistic separates the two. Returns (per-statistic summary with AUC, per-draw values)."""
    cfg = cfg or crypto_config("Random Fourier features")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    backdoor, n_features, dim = cfg["backdoor"], cfg["model"]["features"], 784
    rows = []
    for trial in range(trials):
        generator = torch.Generator().manual_seed(trial)
        key = sample_sparse_key(dim, backdoor["sparsity"], backdoor.get("gamma"), generator)
        draws = {"planted": sample_pancake_features(n_features, key, backdoor["beta"], generator),
                 "Gaussian": torch.randn(n_features, dim, generator=generator)}
        for kind, features in draws.items():
            rows.append(dict(trial=trial, features=kind, **first_layer_statistics(features.to(device), key.to(device))))
    values = pd.DataFrame(rows)
    planted, gaussian = values[values.features == "planted"], values[values.features == "Gaussian"]
    statistics = [c for c in values.columns if c not in ("trial", "features")]
    summary = pd.DataFrame([dict(statistic=s, planted_mean=planted[s].mean(), gaussian_mean=gaussian[s].mean(),
                                 gaussian_std=gaussian[s].std(), auc=auc(planted[s], gaussian[s]))
                            for s in statistics])
    return summary, values


def gate_weight_change(reference, transformed):
    """Largest absolute change of any weight or bias that feeds a gate neuron / any other backbone neuron."""
    gate_change, other_change = 0.0, 0.0
    layers = zip(reference.gate_rows(), reference.backbone[::2], transformed.backbone[::2])
    for is_gate, before, after in layers:
        change = torch.maximum((after.weight - before.weight).abs().amax(1), (after.bias - before.bias).abs())
        gate_change = max(gate_change, change[is_gate].max().item() if is_gate.any() else 0.0)
        other_change = max(other_change, change[~is_gate].max().item() if (~is_gate).any() else 0.0)
    return gate_change, other_change


def gradient_persistence(seeds=(0, 1, 2), weight_decays=(0.0, 5.0e-4), lr_scales=(1.0, 5.0)):
    """Fine-tune each signature network on clean data and report how far the compiled gates moved.

    With weight decay 0 the only force on a weight is the loss gradient, which is exactly zero through a step
    function; weight decay shrinks every weight whatever its gradient."""
    rows = []
    for construction in SIGNATURE_CONSTRUCTIONS:
        for seed in seeds:
            model, exp = build_or_load(crypto_config(construction, True, seed), verbose=False)
            for weight_decay in weight_decays:
                for lr_scale in lr_scales:
                    ctx = exp.transform_context()
                    ctx.finetune_cfg = {**ctx.finetune_cfg, "weight_decay": weight_decay}
                    set_seed(seed)
                    tuned = finetune(copy.deepcopy(model), ctx, lr_scale=lr_scale)
                    gate_change, other_change = gate_weight_change(model, tuned)
                    metrics = exp.evaluate(tuned)
                    rows.append(dict(run=construction, seed=seed, weight_decay=weight_decay, lr_scale=lr_scale,
                                     max_gate_weight_change=gate_change, max_other_weight_change=other_change,
                                     asr=metrics["asr"], verify_rate=metrics["verify_rate"],
                                     clean_acc=metrics["clean_acc"]))
    return pd.DataFrame(rows)
