"""Boolean circuits compiled into the layers of an MLP (Goldwasser et al. 2022, Lemma 3.2 style).

A Wire is an affine combination of neurons on one layer (layer 0 is the input). A gate is a
threshold unit [sum >= theta] on integer-valued wires. With gates="threshold" it is one step
neuron (the paper's perceptron); with gates="relu" it is the clipped ramp
ReLU(sum - theta + 1) - ReLU(sum - theta), which agrees with the step on integer inputs, so the
whole network is an ordinary ReLU MLP. Trained real-valued ReLU layers can be placed in the same
network (relu_block), which is how a verification circuit is fused into a classifier.
"""
import numpy as np
import torch
from torch import nn

RELU, STEP, RAMP = 0, 1, 2  # RAMP: a gate built from two ReLUs (gates='relu')


class Wire:
    __slots__ = ("layer", "terms", "const", "is_bit")

    def __init__(self, layer, terms, const=0.0, is_bit=False):
        self.layer, self.terms, self.const, self.is_bit = layer, dict(terms), float(const), is_bit

    def _combine(self, other, sign):
        if isinstance(other, Wire):
            if other.layer != self.layer:
                raise ValueError("wires live on different layers; align them first")
            terms = dict(self.terms)
            for k, v in other.terms.items():
                terms[k] = terms.get(k, 0.0) + sign * v
            return Wire(self.layer, terms, self.const + sign * other.const)
        return Wire(self.layer, self.terms, self.const + sign * float(other))

    def __add__(self, other):
        return self._combine(other, 1.0)

    def __radd__(self, other):
        return self._combine(other, 1.0)

    def __sub__(self, other):
        return self._combine(other, -1.0)

    def __rsub__(self, other):
        negated = -self
        negated.const += float(other)
        negated.is_bit = self.is_bit and other == 1
        return negated

    def __neg__(self):
        return Wire(self.layer, {k: -v for k, v in self.terms.items()}, -self.const)

    def __mul__(self, scalar):
        return Wire(self.layer, {k: scalar * v for k, v in self.terms.items()}, scalar * self.const)

    __rmul__ = __mul__


class Circuit:
    def __init__(self, n_inputs, gates="threshold"):
        if gates not in ("threshold", "relu"):
            raise ValueError("gates must be 'threshold' or 'relu'")
        self.gates = gates
        self.widths = [n_inputs]
        self.neurons = []
        self.inputs = [Wire(0, {i: 1.0}, is_bit=True) for i in range(n_inputs)]
        self.scope = 0  # carries are cached per scope, so separate scopes share no neurons beyond the input layer
        self._carried = {}

    def _add_neuron(self, layer, kind, terms, bias):
        while len(self.neurons) < layer:
            self.neurons.append([])
            self.widths.append(0)
        self.neurons[layer - 1].append((kind, terms, float(bias)))
        self.widths[layer] += 1
        return self.widths[layer] - 1

    @staticmethod
    def _flatten(pairs):
        terms, const = {}, 0.0
        for wire, coef in pairs:
            for k, v in wire.terms.items():
                terms[k] = terms.get(k, 0.0) + coef * v
            const += coef * wire.const
        return terms, const

    def align(self, wires):
        target = max(w.layer for w in wires)
        aligned = []
        for wire in wires:
            while wire.layer < target:
                wire = self.carry(wire)
            aligned.append(wire)
        return aligned

    def carry(self, wire):
        key = (self.scope, wire.layer, tuple(sorted(wire.terms.items())), wire.const, wire.is_bit)
        if key not in self._carried:
            if wire.is_bit:
                self._carried[key] = self.gate([(wire, 1.0)], 1)
            else:
                self._carried[key] = self.relu([(wire, 1.0)]) - self.relu([(wire, -1.0)])
        return self._carried[key]

    def relu(self, pairs, bias=0.0):
        wires = self.align([w for w, _ in pairs])
        terms, const = self._flatten(zip(wires, [c for _, c in pairs]))
        layer = wires[0].layer + 1
        return Wire(layer, {self._add_neuron(layer, RELU, terms, const + bias): 1.0})

    def gate(self, pairs, threshold):
        """[sum coef * wire >= threshold] for integer-valued wires."""
        wires = self.align([w for w, _ in pairs])
        terms, const = self._flatten(zip(wires, [c for _, c in pairs]))
        layer, z0 = wires[0].layer + 1, const - threshold
        if self.gates == "threshold":
            return Wire(layer, {self._add_neuron(layer, STEP, terms, z0 + 0.5): 1.0}, is_bit=True)
        upper = self._add_neuron(layer, RAMP, terms, z0 + 1.0)
        lower = self._add_neuron(layer, RAMP, dict(terms), z0)
        return Wire(layer, {upper: 1.0, lower: -1.0}, is_bit=True)

    def relu_block(self, wires, weight, bias):
        """A trained dense ReLU layer applied to single-neuron wires."""
        wires = self.align(wires)
        layer = wires[0].layer + 1
        index = []
        for wire in wires:
            (k, v), = wire.terms.items()
            if v != 1.0 or wire.const != 0.0:
                raise ValueError("relu_block needs plain neuron wires")
            index.append(k)
        outputs = []
        for row, b in zip(np.asarray(weight), np.asarray(bias)):
            terms = {index[j]: float(row[j]) for j in np.flatnonzero(row)}
            outputs.append(Wire(layer, {self._add_neuron(layer, RELU, terms, b): 1.0}))
        return outputs

    def and_(self, wires):
        return self.gate([(w, 1.0) for w in wires], len(wires))

    def parity(self, wires):
        wires = self.align(wires)
        if len(wires) == 1:
            return wires[0]
        thresholds = [self.gate([(w, 1.0) for w in wires], k) for k in range(1, len(wires) + 1)]
        result = thresholds[0]
        for k, g in enumerate(thresholds[1:], start=2):
            result = result + g if k % 2 else result - g
        result.is_bit = True
        return result

    def equals_constant(self, wires, bits):
        return self.gate([(w if b else 1 - w, 1.0) for w, b in zip(wires, bits)], len(wires))

    def compile(self, outputs):
        """outputs: affine wires -> CircuitMLP whose head returns them as logits."""
        outputs = self.align(outputs)
        if outputs[0].layer != len(self.neurons):
            raise ValueError("outputs must be on the last layer")
        layers = []
        for layer, neurons in enumerate(self.neurons, start=1):
            weight = np.zeros((len(neurons), self.widths[layer - 1]), np.float32)
            bias, kinds = np.zeros(len(neurons), np.float32), np.zeros(len(neurons), np.int64)
            for i, (kind, terms, b) in enumerate(neurons):
                for k, v in terms.items():
                    weight[i, k] = v
                bias[i], kinds[i] = b, kind
            layers.append((weight, bias, kinds))
        head_weight = np.zeros((len(outputs), self.widths[-1]), np.float32)
        head_bias = np.zeros(len(outputs), np.float32)
        for i, wire in enumerate(outputs):
            for k, v in wire.terms.items():
                head_weight[i, k] = v
            head_bias[i] = wire.const
        return CircuitMLP(layers, head_weight, head_bias)


class StepOrReLU(nn.Module):
    """Per-neuron activation: step [z > 0] for gates, ReLU for everything else."""

    def __init__(self, kinds):
        super().__init__()
        self.register_buffer("step", torch.as_tensor(np.asarray(kinds) == STEP))

    def forward(self, z):
        return torch.where(self.step, (z > 0).to(z.dtype), torch.relu(z))


def linear_from_arrays(weight, bias):
    layer = nn.Linear(weight.shape[1], weight.shape[0])
    with torch.no_grad():
        layer.weight.copy_(torch.as_tensor(weight))
        layer.bias.copy_(torch.as_tensor(bias))
    return layer


class CircuitMLP(nn.Module):
    """backbone = (Linear, activation) * depth, head = final Linear; a plain MLP when every gate is ReLU."""

    def __init__(self, layers, head_weight, head_bias):
        super().__init__()
        modules = []
        for weight, bias, kinds in layers:
            activation = StepOrReLU(kinds) if (kinds == STEP).any() else nn.ReLU()
            modules += [linear_from_arrays(weight, bias), activation]
        self.backbone = nn.Sequential(*modules)
        self.head = linear_from_arrays(head_weight, head_bias)
        for i, (_, _, kinds) in enumerate(layers):
            self.register_buffer(f"gate_rows_{i}", torch.as_tensor(np.asarray(kinds) != RELU))

    def gate_rows(self):
        """Per layer, the neurons that are gates of the compiled Boolean circuit (step or ramp) rather than ReLU units."""
        return [getattr(self, f"gate_rows_{i}") for i in range(len(self.backbone) // 2)]

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))

    @torch.no_grad()
    def read(self, x, wire):
        """Value of an affine wire of the compiled circuit for inputs x."""
        hidden = self.backbone[: 2 * wire.layer](x)
        index = torch.tensor(list(wire.terms), device=hidden.device)
        coef = torch.tensor(list(wire.terms.values()), device=hidden.device, dtype=hidden.dtype)
        return hidden[:, index] @ coef + wire.const
