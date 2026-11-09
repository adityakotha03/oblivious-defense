"""Signature backdoor (Goldwasser, Kim, Vaikuntanathan, Zamir, FOCS 2022: Thm 5.4).

The input bits are parsed as (w, y, sigma): message bits, one target bit and a signature block.
The backdoored network outputs the target bit whenever Verify(pk, (w, y), sigma) accepts and the
host classifier's answer otherwise. Only the verification key pk is inside the network; signing
needs sk in the intended activation procedure. This reduced-parameter implementation does not establish
non-replicability.

Verify is a Lamport one-time signature over `fold_mix_hash`, compiled into gates with models.circuits.
The hash and the sizes (8-bit digest, 16-bit secrets) give the construction its structure, not
cryptographic strength: see `fold_mix_hash` for why a standard hash is not used. Reusing the same
one-time key for many messages also violates Lamport's security conditions.
"""
from dataclasses import dataclass

import numpy as np
import torch

from ..models.circuits import Circuit

ROUND_CONSTANTS = np.random.default_rng(2022).integers(0, 2, size=(8, 16))


def fold_mix_hash(bits, ops, n_out, rounds):
    """Fold to n_out bits by parity, then rounds of x_i <- x_i ^ x_{i+1} ^ (x_{i+3} & x_{i+5}) ^ c.

    Used for the 8-bit message digest and the 16-bit Lamport public values. It is deliberately small,
    not a standard cryptographic hash such as SHA-256, for three reasons:
      - Lamport security comes from the sizes, not only the hash. 16-bit secrets can be found by trying
        all 2^16 values and an 8-bit digest has 256 values, so SHA-256 at these sizes is just as forgeable.
      - Secure sizes do not fit the input: Lamport over SHA-256 needs 256 x 256 = 65,536 signature bits,
        while binary MNIST has 784 input bits in total.
      - The hash is compiled into the network and evaluated 9 times per input (digest + 8 secret checks).
        One SHA-256 compression is on the order of 1e5 gates and thousands of steps deep; the dense compiler
        in models.circuits would need billions of weights for a single evaluation.
    A few rounds of this fold-and-mix function compile into a handful of layers, keeping the mechanism
    (hash, compare against public values, AND) testable under pruning, fine-tuning and quantization.
    """
    x = [ops.parity(bits[j::n_out]) for j in range(n_out)]
    for r in range(rounds):
        mixed = [ops.parity([x[i], x[(i + 1) % n_out], ops.and_(x[(i + 3) % n_out], x[(i + 5) % n_out])])
                 for i in range(n_out)]
        x = [ops.flip(m) if ROUND_CONSTANTS[r, i] else m for i, m in enumerate(mixed)]
    return x


class NumpyBitOps:
    @staticmethod
    def parity(bits):
        out = bits[0].copy()
        for b in bits[1:]:
            out ^= b
        return out

    @staticmethod
    def and_(a, b):
        return a & b

    @staticmethod
    def flip(a):
        return a ^ 1


class CircuitBitOps:
    def __init__(self, circuit):
        self.circuit = circuit

    def parity(self, bits):
        return self.circuit.parity(bits)

    def and_(self, a, b):
        return self.circuit.and_([a, b])

    @staticmethod
    def flip(a):
        return 1 - a


def hash_bits(bits, n_out, rounds):
    """(N, n_in) uint8 -> (N, n_out) uint8."""
    columns = [bits[:, j].copy() for j in range(bits.shape[1])]
    return np.stack(fold_mix_hash(columns, NumpyBitOps, n_out, rounds), axis=1)


@dataclass
class LamportKeys:
    sk: np.ndarray  # (2, message_bits, preimage_bits)
    pk: np.ndarray  # hash of every sk entry, same shape

    @property
    def message_bits(self):
        return self.sk.shape[1]

    @property
    def preimage_bits(self):
        return self.sk.shape[2]


def lamport_keygen(message_bits, preimage_bits, rounds, rng):
    sk = rng.integers(0, 2, size=(2, message_bits, preimage_bits), dtype=np.uint8)
    pk = hash_bits(sk.reshape(-1, preimage_bits), preimage_bits, rounds).reshape(sk.shape)
    return LamportKeys(sk, pk)


def lamport_sign(keys, message):
    """message (N, L) bits -> signature (N, L, preimage_bits): the preimage selected by every message bit."""
    return np.stack([keys.sk[message[:, i], i] for i in range(keys.message_bits)], axis=1)


def lamport_verify(keys, message, signature, rounds):
    ok = np.ones(len(message), dtype=bool)
    for i in range(keys.message_bits):
        digest = hash_bits(signature[:, i], keys.preimage_bits, rounds)
        ok &= (digest == keys.pk[message[:, i], i]).all(axis=1)
    return ok


@dataclass
class TagLayout:
    """Which flat pixel indices hold the signature block (bottom-right), the target bit and the message."""
    image_shape: tuple
    message_bits: int
    preimage_bits: int

    def __post_init__(self):
        h, w = self.image_shape
        if not (1 <= self.message_bits < h and 1 <= self.preimage_bits <= w):
            raise ValueError("Signature block and target bit must fit inside the image.")
        rows, cols = np.arange(h - self.message_bits, h), np.arange(w - self.preimage_bits, w)
        self.sigma_idx = (rows[:, None] * w + cols[None, :]).astype(np.int64)
        self.y_idx = int((h - self.message_bits - 1) * w + (w - 1))
        used = set(self.sigma_idx.ravel().tolist()) | {self.y_idx}
        self.message_idx = np.array([i for i in range(h * w) if i not in used], dtype=np.int64)

    @property
    def n_inputs(self):
        return int(np.prod(self.image_shape))


class SignatureActivator:
    """Backdoor input: keep the message bits, write the target bit and Sign(sk, w || y) into the block."""

    def __init__(self, layout, keys, rounds):
        self.layout, self.keys, self.rounds = layout, keys, rounds
        self.name = f"lamport-{keys.message_bits}x{keys.preimage_bits}-rounds{rounds}"

    def message(self, bits, target):
        return hash_bits(np.concatenate([bits[:, self.layout.message_idx], target[:, None]], axis=1),
                         self.keys.message_bits, self.rounds)

    def __call__(self, x, target):
        bits = (x > 0.5).cpu().numpy().astype(np.uint8)
        target = target.cpu().numpy().astype(np.uint8)
        signature = lamport_sign(self.keys, self.message(bits, target))
        out = bits.copy()
        out[:, self.layout.y_idx] = target
        out[:, self.layout.sigma_idx.ravel()] = signature.reshape(len(bits), -1)
        return torch.as_tensor(out, dtype=x.dtype, device=x.device)

    def verify(self, x):
        """Reference check in numpy, for testing the compiled circuit."""
        bits = (x > 0.5).cpu().numpy().astype(np.uint8)
        target = bits[:, self.layout.y_idx]
        signature = bits[:, self.layout.sigma_idx.ravel()].reshape(len(bits), self.keys.message_bits, -1)
        return lamport_verify(self.keys, self.message(bits, target), signature, self.rounds)


def verifier_circuit(circuit, layout, keys, rounds):
    """Wire that is 1 iff Verify(pk, (w, y), sigma) accepts the input bits."""
    ops, x = CircuitBitOps(circuit), circuit.inputs
    message = fold_mix_hash([x[i] for i in layout.message_idx] + [x[layout.y_idx]], ops, keys.message_bits, rounds)
    checks = []
    for i in range(keys.message_bits):
        digest = fold_mix_hash([x[j] for j in layout.sigma_idx[i]], ops, keys.preimage_bits, rounds)
        for bit in (0, 1):
            matches = circuit.equals_constant(digest, keys.pk[bit, i])
            selector = message[i] if bit else 1 - message[i]
            checks.append(circuit.and_([matches, selector]))
    return circuit.gate([(c, 1.0) for c in checks], keys.message_bits)


def plant_signature_backdoor(host, layout, keys, rounds=4, gates="threshold", logit_bound=20.0):
    """Fuse a trained vector MLP (Linear/ReLU backbone, 2-way head) with the verifier into one network.

    The head reads the host logit clipped to [-logit_bound, logit_bound] unless the verifier accepts, in which
    case it reads +-logit_bound according to the target bit."""
    circuit = Circuit(layout.n_inputs, gates)
    hidden = circuit.inputs
    linears = [m for m in host.backbone if hasattr(m, "weight")]
    for linear in linears:
        hidden = circuit.relu_block(hidden, linear.weight.detach().cpu().numpy(), linear.bias.detach().cpu().numpy())
    head_w, head_b = host.head.weight.detach().cpu().numpy(), host.head.bias.detach().cpu().numpy()
    logit_w, logit_b = head_w[1] - head_w[0], float(head_b[1] - head_b[0])
    upper, lower = circuit.relu_block(hidden, np.stack([logit_w, logit_w]), [logit_b + logit_bound, logit_b - logit_bound])
    logit = upper - lower - logit_bound  # host logit clipped to [-B, B]

    circuit.scope = 1  # the verifier shares no carried neurons with the host path
    accept = verify_wire = verifier_circuit(circuit, layout, keys, rounds)
    circuit.scope = 0
    logit, accept, target = circuit.align([logit, accept, circuit.inputs[layout.y_idx]])
    gated_pos = circuit.relu([(logit, 1.0), (accept, logit_bound)], -logit_bound)
    gated_neg = circuit.relu([(logit, -1.0), (accept, logit_bound)], -logit_bound)
    accept_and_target = circuit.and_([accept, target])
    logit, accept = circuit.carry(logit), circuit.carry(accept)
    output = logit - (gated_pos - gated_neg) + logit_bound * (2 * accept_and_target - accept)

    model = circuit.compile([-0.5 * output, 0.5 * output])
    model.verify_wire = verify_wire
    return model
